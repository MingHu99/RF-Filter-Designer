"""Persistent isolated Ansys AEDT COM Worker (runs under Ansys CPython 3.10).

Communicates with the backend Auto-ASM engine via JSON lines on stdin/stdout.
Guarantees strict isolation: creates and operates ONLY on its own dedicated .aedt
project file, never touches user-open projects, and shuts down cleanly on exit.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
import traceback


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def _reconfigure_stdio_utf8() -> None:
    """Force UTF-8 JSON-lines stdio before any stdin/stdout IO."""
    for stream in (sys.stdout, sys.stdin):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _list_aedt_pids() -> set[int] | None:
    """Return currently running ansysedt.exe / hfss.exe PIDs, or None if the OS scan cannot be trusted."""
    if os.name != "nt":
        return None
    pids: set[int] = set()
    for img in ("ansysedt.exe", "hfss.exe"):
        try:
            out = subprocess.check_output(
                ["tasklist", "/FI", f"IMAGENAME eq {img}", "/FO", "CSV", "/NH"],
                text=True,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            return None
        for row in csv.reader(out.splitlines()):
            if not row:
                continue
            if row[0].strip().lower() == img:
                if len(row) < 2:
                    return None
                try:
                    pids.add(int(row[1].strip()))
                except ValueError:
                    return None
    return pids


def _unlink_if_exists(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as exc:
            raise RuntimeError(f"Failed to remove stale output file {path}: {exc}") from exc


def _get_hfss_error_messages(oDesktop, oProject, oDesign) -> list[str]:
    """Return error-level (severity=2) messages for the given project/design."""
    if oDesktop is None:
        return []
    try:
        pname = oProject.GetName() if oProject is not None else ""
        dname = oDesign.GetName() if oDesign is not None else ""
        # Level 2 = Errors only (avoids routine info messages like 'Adaptive Passes converged')
        raw = list(oDesktop.GetMessages(pname, dname, 2) or [])
        return [str(m) for m in raw]
    except Exception:
        return []


def _edit_sweep_type(
    oDesign,
    setup_name: str,
    new_type: str,
    sweep_cfg: dict | None,
) -> bool:
    """Switch Sweep1 between 'Fast' and 'Interpolating' using full AnalysisSetup.EditFrequencySweep."""
    if not sweep_cfg:
        return False
    try:
        f_start = float(sweep_cfg["f_start_ghz"])
        f_stop = float(sweep_cfg["f_stop_ghz"])
        step = float(sweep_cfg["step_ghz"])
        oAnalysis = oDesign.GetModule("AnalysisSetup")
        args: list[object] = [
            "NAME:Sweep1",
            "IsEnabled:=", True,
            "RangeType:=", "LinearStep",
            "RangeStart:=", f"{f_start:.4f}GHz",
            "RangeEnd:=", f"{f_stop:.4f}GHz",
            "RangeStep:=", f"{step:.4f}GHz",
            "Type:=", new_type,
            "SaveFields:=", False,
            "SaveRadFields:=", False,
            "ExtrapToDC:=", False,
        ]
        if new_type == "Interpolating":
            args.extend([
                "InterpTolerance:=", 0.5,
                "InterpMaxSolns:=", 250,
                "InterpMinSolns:=", 0,
                "InterpMinSubranges:=", 1,
            ])
        oAnalysis.EditFrequencySweep(setup_name, "Sweep1", args)
        sweep_cfg["sweep_type"] = new_type
        return True
    except Exception:
        return False


def _prune_non_nominal_variations(oDesign, setup_name: str = "Setup1") -> int:
    """Delete solved non-nominal optimization variations so HFSS S/Group-Delay plots keep ONLY final Nominal."""
    try:
        oSol = oDesign.GetModule("Solutions")
        nom = str(oDesign.GetNominalVariation() or "")
        avail = list(oSol.GetAvailableVariations(f"{setup_name} : LastAdaptive") or [])
        stale = [str(v) for v in avail if str(v) and str(v) != nom]
        if stale:
            oDesign.DeleteFullVariation(stale, False)
        return len(stale)
    except Exception:
        return 0


def _run_analyze(
    oDesign,
    setup_name: str = "Setup1",
    *,
    oDesktop=None,
    oProject=None,
    sweep_cfg: dict | None = None,
) -> None:
    def _exec_once() -> None:
        res = oDesign.Analyze(setup_name)
        if res is False or (isinstance(res, int) and not isinstance(res, bool) and res != 0):
            raise RuntimeError(f"HFSS Analyze('{setup_name}') failed with status={res!r}")

    pre_errs = _get_hfss_error_messages(oDesktop, oProject, oDesign)
    pre_n = len(pre_errs)
    first_exc: Exception | None = None
    try:
        _exec_once()
    except Exception as exc:
        first_exc = exc

    post_errs = _get_hfss_error_messages(oDesktop, oProject, oDesign)
    new_errs = post_errs[pre_n:] if len(post_errs) >= pre_n else post_errs[-8:]
    if first_exc is None and not new_errs:
        return

    diag = " | ".join(new_errs[-8:])
    low = diag.lower()
    # Trigger 1-shot sweep fallback ONLY when new error-level messages explicitly indicate a sweep failure
    is_sweep_err = any(
        tok in low
        for tok in ("sweep simulation failed", "interpolating sweep", "fast sweep", "sweep1")
    )
    if is_sweep_err and sweep_cfg is not None:
        cur_type = str(sweep_cfg.get("sweep_type", "Fast"))
        fallback_type = "Interpolating" if cur_type == "Fast" else "Fast"
        if _edit_sweep_type(oDesign, setup_name, fallback_type, sweep_cfg):
            pre2 = len(_get_hfss_error_messages(oDesktop, oProject, oDesign))
            second_exc: Exception | None = None
            try:
                _exec_once()
            except Exception as exc2:
                second_exc = exc2
            post2 = _get_hfss_error_messages(oDesktop, oProject, oDesign)
            new_errs2 = post2[pre2:] if len(post2) >= pre2 else post2[-6:]
            if second_exc is None and not new_errs2:
                return
            diag2 = " | ".join(new_errs2[-6:])
            raise RuntimeError(
                f"HFSS Analyze('{setup_name}') failed ({first_exc or 'severity-2 error'}; HFSS: {diag}); "
                f"fallback {fallback_type} sweep also failed ({second_exc or 'severity-2 error'}; HFSS: {diag2})"
            ) from (second_exc or first_exc)
    if first_exc is not None:
        if diag:
            raise RuntimeError(f"HFSS Analyze('{setup_name}') failed: {first_exc} | HFSS: {diag}") from first_exc
        raise first_exc
    raise RuntimeError(f"HFSS Analyze('{setup_name}') reported severity-2 errors | HFSS: {diag}")


def _combine_even_odd_s1p_to_s2p(even_path: str, odd_path: str, out_path: str) -> int:
    unit_scale = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0}

    def _parse(p: str):
        z0, fmt, f_mult, toks = 50.0, "ma", 1.0, []
        with open(p, "r", encoding="utf-8", errors="ignore") as fp:
            for raw in fp:
                line = raw.split("!", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("#"):
                    parts = line[1:].strip().lower().split()
                    for idx, tok in enumerate(parts):
                        if tok in unit_scale:
                            f_mult = unit_scale[tok]
                        elif tok in ("ri", "ma", "db"):
                            fmt = tok
                        elif tok == "r" and idx + 1 < len(parts):
                            try:
                                z0 = float(parts[idx + 1])
                            except Exception:
                                z0 = 50.0
                    continue
                for tok in line.split():
                    toks.append(float(tok))
        pts = []
        for i in range(0, len(toks) - 2, 3):
            fg = toks[i] * f_mult
            a, b = toks[i + 1], toks[i + 2]
            if fmt == "ri":
                g = complex(a, b)
            elif fmt == "ma":
                r = math.radians(b)
                g = complex(a * math.cos(r), a * math.sin(r))
            else:
                m = 10.0 ** (a / 20.0)
                r = math.radians(b)
                g = complex(m * math.cos(r), m * math.sin(r))
            pts.append((fg, g))
        return z0, pts

    z0, ep = _parse(even_path)
    z0_o, op = _parse(odd_path)
    if not ep or len(ep) != len(op):
        raise RuntimeError(f"Even/Odd S1P point mismatch: {len(ep)} vs {len(op)}")
    need_renorm = abs(z0_o - z0) > 1e-3 and (z0_o + z0) > 1e-12
    r_z0 = (z0_o - z0) / (z0_o + z0) if need_renorm else 0.0
    lines = [
        "! Auto-ASM Persistent-COM Even/Odd Combined S2P",
        f"# GHz S RI R {z0:g}",
    ]
    for (fe, ge), (fo, go) in zip(ep, op):
        if abs(fe - fo) > 1e-4:
            raise RuntimeError(f"Even/Odd S1P frequency mismatch: {fe:.6f} GHz vs {fo:.6f} GHz")
        if need_renorm:
            go = (go + r_z0) / (1.0 + r_z0 * go)
        s11 = 0.5 * (ge + go)
        s21 = 0.5 * (ge - go)
        lines.append(
            f"{fe:.8f} {s11.real:.8e} {s11.imag:.8e} "
            f"{s21.real:.8e} {s21.imag:.8e} "
            f"{s21.real:.8e} {s21.imag:.8e} "
            f"{s11.real:.8e} {s11.imag:.8e}"
        )
    with open(out_path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    return len(ep)


def _set_design_vars(oDesign, variables: dict[str, str]) -> list[str]:
    if not variables:
        return []
    try:
        raw_vars = oDesign.GetVariables()
    except Exception as exc:
        raise RuntimeError(f"Failed to query HFSS design variables: {exc}") from exc
    existing = {str(x) for x in (raw_vars or [])}
    missing = [str(k) for k in variables.keys() if str(k) not in existing]
    if missing:
        raise RuntimeError(
            f"HFSS design missing required variable(s): {', '.join(missing)}"
        )
    applied = []
    for k, v in variables.items():
        oDesign.ChangeProperty(
            [
                "NAME:AllTabs",
                [
                    "NAME:LocalVariableTab",
                    ["NAME:PropServers", "LocalVariables"],
                    ["NAME:ChangedProps", ["NAME:" + str(k), "Value:=", str(v)]],
                ],
            ]
        )
        applied.append(str(k))
    return applied


def _tighten_setup(
    oDesign,
    max_delta_s: float | None,
    max_passes: int | None,
    *,
    derivative_vars: list[str] | None = None,
    clear_derivatives: bool = False,
) -> bool:
    """Update Setup1 adaptive pass/DeltaS limits and optionally enable/clear HFSS native adjoint Derivatives."""
    deriv_ok = False
    wants_deriv_edit = bool(derivative_vars) or bool(clear_derivatives)
    if max_delta_s is None and max_passes is None and not wants_deriv_edit:
        return False
    try:
        oAnalysis = oDesign.GetModule("AnalysisSetup")
        props: list[object] = ["NAME:Setup1"]
        if max_passes is not None:
            props.extend(["MaximumPasses:=", int(max_passes)])
        if max_delta_s is not None:
            props.extend(["MaxDeltaS:=", float(max_delta_s)])
        if derivative_vars:
            props.extend(["Derivatives:=", [str(v) for v in derivative_vars]])
        elif clear_derivatives:
            props.extend(["Derivatives:=", []])
        oAnalysis.EditSetup("Setup1", props)
        deriv_ok = bool(derivative_vars)
    except Exception:
        # Fallback: retry without Derivatives in case older HFSS version rejects the property
        if max_delta_s is not None or max_passes is not None:
            try:
                oAnalysis = oDesign.GetModule("AnalysisSetup")
                props_fb: list[object] = ["NAME:Setup1"]
                if max_passes is not None:
                    props_fb.extend(["MaximumPasses:=", int(max_passes)])
                if max_delta_s is not None:
                    props_fb.extend(["MaxDeltaS:=", float(max_delta_s)])
                oAnalysis.EditSetup("Setup1", props_fb)
            except Exception:
                pass
    return deriv_ok


def _discover_port_names(oDesign, *, is_one_port: bool) -> list[tuple[str, ...]]:
    """Return prioritized candidate port-name tuples (e.g. ('Port1','Port2'), ('1','2'))."""
    discovered: list[str] = []
    try:
        oBound = oDesign.GetModule("BoundarySetup")
        raw = list(oBound.GetExcitations() or [])
        if len(raw) >= 2 and any(
            tok in str(raw[1]).lower() for tok in ("port", "terminal", "wave", "lumped")
        ):
            discovered = [str(raw[i]) for i in range(0, len(raw), 2)]
        else:
            discovered = [str(x) for x in raw]
    except Exception:
        discovered = []

    candidates: list[tuple[str, ...]] = []
    if is_one_port:
        if discovered:
            candidates.append((discovered[0],))
        candidates.extend([("Port1",), ("1",)])
    else:
        if len(discovered) >= 2:
            candidates.append((discovered[0], discovered[1]))
        candidates.extend([("Port1", "Port2"), ("1", "2")])

    dedup: list[tuple[str, ...]] = []
    for c in candidates:
        if c not in dedup:
            dedup.append(c)
    return dedup


def _extract_si_freqs_mhz(sd0) -> list[float] | None:
    """Extract sweep frequencies in MHz from ISolutionData (handles AEDT COM SIValue=True Hz default)."""
    raw_freqs: list[object] = []
    try:
        raw_freqs = list(sd0.GetSweepValues("Freq", True) or [])
    except TypeError:
        raw_freqs = list(sd0.GetSweepValues("Freq") or [])
    if len(raw_freqs) < 5:
        return None
    f_vals = [float(f) for f in raw_freqs]
    max_f = max(abs(x) for x in f_vals)
    # In AEDT COM, SIValue=True returns Hz (e.g. 2.4e9), while GetSweepUnits returns display units (e.g. "GHz")
    if max_f > 1e6:
        f_mult = 1e-6
    else:
        try:
            f_unit = str(sd0.GetSweepUnits("Freq") or "").strip().lower()
        except Exception:
            f_unit = ""
        if f_unit == "hz":
            f_mult = 1e-6
        elif f_unit == "khz":
            f_mult = 1e-3
        elif f_unit == "mhz":
            f_mult = 1.0
        elif f_unit == "ghz":
            f_mult = 1e3
        else:
            f_mult = 1.0 if max_f > 500.0 else 1e3
    return [f * f_mult for f in f_vals]


def _extract_si_deriv_values_per_mm(sd0, expr: str) -> list[float]:
    """Extract real derivative values in 1/mm from ISolutionData using explicit SI (1/m -> 1/mm)."""
    try:
        raw = list(sd0.GetRealDataValues(expr, True) or [])
        return [float(v) * 1e-3 for v in raw]
    except TypeError:
        raw = list(sd0.GetRealDataValues(expr) or [])
        try:
            u_str = str(sd0.GetDataUnits(expr) or "").strip().lower()
        except Exception:
            u_str = ""
        # 1-arg GetRealDataValues in AEDT COM defaults to SIValue=True (1/m); only skip 1e-3 if unit is explicitly /mm
        u_scale = 1.0 if ("/mm" in u_str or "mm^-1" in u_str) else 1e-3
        return [float(v) * u_scale for v in raw]


def _query_hfss_derivative_traces(
    oDesign,
    var_names: list[str],
    *,
    is_one_port: bool = False,
) -> dict[str, object] | None:
    """Query HFSS ReportSetup for adjoint S-parameter derivatives d(S(i,j), var) in 1/mm.

    Discovers actual WavePort excitation names (e.g. ``Port1``/``Port2`` or ``1``/``2``),
    requests explicit SI values (Hz -> MHz, 1/m -> 1/mm), and falls back to per-variable
    queries if any single variable lacks derivative data.
    """
    if not var_names:
        return None
    try:
        oReport = oDesign.GetModule("ReportSetup")
        oAn = oDesign.GetModule("AnalysisSetup")
        sweeps = list(oAn.GetSweeps("Setup1") or [])
    except Exception:
        return None

    ordered_sweeps = (["Sweep1"] if "Sweep1" in sweeps else []) + [sw for sw in sweeps if sw != "Sweep1"]
    if not ordered_sweeps:
        ordered_sweeps = ["Sweep1"]

    # Try minimal nominal context first (HFSS defaults omitted design vars to Nominal),
    # then explicit parsed GetNominalVariation() tokens as fallback.
    ctxt_candidates: list[list[object]] = [["Freq:=", ["All"]]]
    try:
        nom_var = str(oDesign.GetNominalVariation() or "")
    except Exception:
        nom_var = ""
    if nom_var:
        nom_ctxt: list[object] = ["Freq:=", ["All"]]
        for tok in nom_var.split():
            if "=" in tok:
                k_v, val_v = tok.split("=", 1)
                nom_ctxt.extend([f"{k_v.strip()}:=", [val_v.strip().strip("'\"")]])
        if len(nom_ctxt) > 2:
            ctxt_candidates.append(nom_ctxt)

    port_candidates = _discover_port_names(oDesign, is_one_port=is_one_port)

    for sw in ordered_sweeps:
        sol_name = f"Setup1 : {sw}"
        for ports in port_candidates:
            sp_map = (
                ((f"S({ports[0]},{ports[0]})", "ds11"),)
                if is_one_port
                else (
                    (f"S({ports[0]},{ports[0]})", "ds11"),
                    (f"S({ports[1]},{ports[0]})", "ds21"),
                    (f"S({ports[1]},{ports[1]})", "ds22"),
                )
            )
            batch_exprs: list[str] = []
            for vn in var_names:
                for sp, _ in sp_map:
                    batch_exprs.append(f"re(d({sp},{vn}))")
                    batch_exprs.append(f"im(d({sp},{vn}))")

            for ctxt_vars in ctxt_candidates:
                freqs_mhz: list[float] | None = None
                out_vars: dict[str, dict[str, list[float]]] = {}
                # Fast path: single batch query for all variables
                try:
                    sol_data = oReport.GetSolutionDataPerVariation(
                        "Modal Solution Data",
                        sol_name,
                        ["Domain:=", "Sweep"],
                        ctxt_vars,
                        batch_exprs,
                    )
                    if sol_data:
                        sd0 = sol_data[0]
                        freqs_mhz = _extract_si_freqs_mhz(sd0)
                        if freqs_mhz is not None:
                            n_f = len(freqs_mhz)
                            for vn in var_names:
                                v_entry: dict[str, list[float]] = {}
                                ok_var = True
                                for sp, key_pfx in sp_map:
                                    re_vals = _extract_si_deriv_values_per_mm(sd0, f"re(d({sp},{vn}))")
                                    im_vals = _extract_si_deriv_values_per_mm(sd0, f"im(d({sp},{vn}))")
                                    if len(re_vals) != n_f or len(im_vals) != n_f:
                                        ok_var = False
                                        break
                                    v_entry[f"{key_pfx}_re"] = re_vals
                                    v_entry[f"{key_pfx}_im"] = im_vals
                                if ok_var and v_entry:
                                    out_vars[vn] = v_entry
                except Exception:
                    pass

                # Resilient per-variable fallback for any variable missing from batch query
                missing_vars = [vn for vn in var_names if vn not in out_vars]
                if missing_vars:
                    for vn in missing_vars:
                        v_exprs: list[str] = []
                        for sp, _ in sp_map:
                            v_exprs.append(f"re(d({sp},{vn}))")
                            v_exprs.append(f"im(d({sp},{vn}))")
                        try:
                            sd_v = oReport.GetSolutionDataPerVariation(
                                "Modal Solution Data",
                                sol_name,
                                ["Domain:=", "Sweep"],
                                ctxt_vars,
                                v_exprs,
                            )
                            if not sd_v:
                                continue
                            sd1 = sd_v[0]
                            f_v = _extract_si_freqs_mhz(sd1)
                            if f_v is None:
                                continue
                            if freqs_mhz is None:
                                freqs_mhz = f_v
                            elif len(f_v) != len(freqs_mhz):
                                continue
                            n_f = len(freqs_mhz)
                            v_entry = {}
                            ok_var = True
                            for sp, key_pfx in sp_map:
                                re_vals = _extract_si_deriv_values_per_mm(sd1, f"re(d({sp},{vn}))")
                                im_vals = _extract_si_deriv_values_per_mm(sd1, f"im(d({sp},{vn}))")
                                if len(re_vals) != n_f or len(im_vals) != n_f:
                                    ok_var = False
                                    break
                                v_entry[f"{key_pfx}_re"] = re_vals
                                v_entry[f"{key_pfx}_im"] = im_vals
                            if ok_var and v_entry:
                                out_vars[vn] = v_entry
                        except Exception:
                            continue

                if freqs_mhz is not None and out_vars:
                    return {"freq_mhz": freqs_mhz, "vars": out_vars}
    return None


def _combine_even_odd_derivatives(
    even_d: dict[str, object] | None,
    odd_d: dict[str, object] | None,
) -> dict[str, object] | None:
    """Combine Even/Odd 1-port adjoint derivatives into 2-port dS11, dS21, dS22 by linearity."""
    if not even_d or not odd_d:
        return None
    f_e = even_d.get("freq_mhz") or []
    f_o = odd_d.get("freq_mhz") or []
    if not f_e or len(f_e) != len(f_o):
        return None
    for fe, fo in zip(f_e, f_o):
        if abs(float(fe) - float(fo)) > 0.1:
            return None
    ev_vars = even_d.get("vars") or {}
    od_vars = odd_d.get("vars") or {}
    out_vars: dict[str, dict[str, list[float]]] = {}
    n_f = len(f_e)
    for vn, e_item in ev_vars.items():
        o_item = od_vars.get(vn)
        if not o_item:
            continue
        ere, eim = e_item.get("ds11_re") or [], e_item.get("ds11_im") or []
        ore, oim = o_item.get("ds11_re") or [], o_item.get("ds11_im") or []
        if len(ere) != n_f or len(eim) != n_f or len(ore) != n_f or len(oim) != n_f:
            continue
        ds11_re = [0.5 * (a + b) for a, b in zip(ere, ore)]
        ds11_im = [0.5 * (a + b) for a, b in zip(eim, oim)]
        ds21_re = [0.5 * (a - b) for a, b in zip(ere, ore)]
        ds21_im = [0.5 * (a - b) for a, b in zip(eim, oim)]
        out_vars[vn] = {
            "ds11_re": ds11_re,
            "ds11_im": ds11_im,
            "ds21_re": ds21_re,
            "ds21_im": ds21_im,
            "ds22_re": ds11_re,
            "ds22_im": ds11_im,
        }
    return {"freq_mhz": f_e, "vars": out_vars} if out_vars else None


def _export_touchstone(
    oDesign,
    out_path: str,
    *,
    z0_ohm: float = 50.0,
    do_renorm: bool = True,
) -> None:
    oSolutions = oDesign.GetModule("Solutions")
    sweeps = []
    try:
        oAn = oDesign.GetModule("AnalysisSetup")
        sweeps = list(oAn.GetSweeps("Setup1") or [])
    except Exception:
        sweeps = []
    ordered_sweeps = (["Sweep1"] if "Sweep1" in sweeps else []) + [sw for sw in sweeps if sw != "Sweep1"]
    if not ordered_sweeps:
        ordered_sweeps = ["Sweep1", "Sweep"]
    nom_var = ""
    try:
        nom_var = str(oDesign.GetNominalVariation() or "")
    except Exception:
        nom_var = ""
    var_candidates = [nom_var, ""] if nom_var else [""]
    last_err = None
    for sw in ordered_sweeps:
        for lbl in (f"Setup1 : {sw}", f"Setup1:{sw}"):
            for vstr in var_candidates:
                _unlink_if_exists(out_path)
                try:
                    oSolutions.ExportNetworkData(
                        vstr,
                        [lbl],
                        3,
                        out_path,
                        ["All"],
                        bool(do_renorm),
                        float(z0_ohm),
                        "S",
                        -1,
                        0,
                        15,
                        True,
                        True,
                        False,
                    )
                    if os.path.isfile(out_path) and os.path.getsize(out_path) > 32:
                        return
                except Exception as exc:
                    last_err = exc
    raise RuntimeError(f"ExportNetworkData failed for {out_path}: {last_err}")


def _verify_desktop_ownership(oDesktop, pre_pids: set[int] | None) -> tuple[bool, int | None]:
    """Verify via oDesktop.GetProcessID() + empty initial project list that this worker owns the desktop.

    Fails closed (returns (False, None)) whenever pre_pids is None (PID scan failed or unsupported OS).
    """
    if pre_pids is None:
        return False, None
    try:
        desktop_pid = int(oDesktop.GetProcessID())
    except Exception:
        return False, None
    if desktop_pid <= 0 or desktop_pid in pre_pids:
        return False, None
    try:
        initial_projects = list(oDesktop.GetProjectList() or [])
    except Exception:
        return False, None
    if len(initial_projects) > 0:
        return False, None
    return True, desktop_pid


def main() -> None:
    _reconfigure_stdio_utf8()
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    oAnsoftApp = None
    oDesktop = None
    oProject = None
    owned_desktop = False
    owned_aedt_pid: int | None = None
    designs: dict[str, object] = {}
    design_sweep_cfgs: dict[str, dict] = {}
    deriv_enabled_designs: set[str] = set()
    project_path = ""
    half_symmetry = False
    even_name = ""
    odd_name = ""
    full_name = ""

    def _extract_sweep_cfg(ns_dict: dict) -> dict | None:
        cfg = ns_dict.get("CFG")
        if not isinstance(cfg, dict):
            return None
        try:
            f_start = float(cfg["f_start_ghz"])
            f_stop = float(cfg["f_stop_ghz"])
            step = float(cfg["step_ghz"])
        except Exception:
            return None
        use_fast = (f_start > 0.0) and ((f_stop / f_start) <= 1.55)
        return {
            "f_start_ghz": f_start,
            "f_stop_ghz": f_stop,
            "step_ghz": step,
            "sweep_type": "Fast" if use_fast else "Interpolating",
            "z0_ohm": float(cfg.get("z0_ohm", 50.0)),
            "do_renorm": bool(cfg.get("do_renorm", True)),
        }

    try:
        # Launch an isolated COM AEDT session and verify exact process ownership via oDesktop.GetProcessID()
        show_gui = ("--show-gui" in sys.argv[1:]) or (
            str(os.environ.get("RF_AEDT_SHOW_GUI", "")).strip().lower() in ("1", "true", "yes")
        )
        pre_pids = _list_aedt_pids()
        reused_gui = False
        oAnsoftApp = None
        if show_gui:
            # Reuse an already-open foreground HFSS/AEDT desktop when available so the user
            # does not have to relaunch HFSS on every optimization run.
            try:
                oAnsoftApp = win32com.client.GetActiveObject("AnsoftHfss.HfssScriptInterface")
                reused_gui = True
            except Exception:
                oAnsoftApp = None
        if oAnsoftApp is None:
            oAnsoftApp = win32com.client.DispatchEx("AnsoftHfss.HfssScriptInterface")
        oDesktop = oAnsoftApp.GetAppDesktop()
        if show_gui:
            try:
                oDesktop.RestoreWindow()
            except Exception:
                pass
        owned_desktop, owned_aedt_pid = (
            (False, None) if reused_gui else _verify_desktop_ownership(oDesktop, pre_pids)
        )
        _emit(
            {
                "ok": True,
                "event": "started",
                "worker_pid": os.getpid(),
                "owned_desktop": owned_desktop,
                "owned_aedt_pid": owned_aedt_pid,
                "show_gui": show_gui,
            }
        )

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception as exc:
                _emit({"ok": False, "error": f"Invalid JSON request: {exc}"})
                continue

            cmd = str(req.get("cmd", ""))
            if cmd == "quit":
                # Single save + CloseProject + QuitApplication runs deterministically in finally:
                _emit({"ok": True, "event": "quitting"})
                break

            try:
                if cmd == "init":
                    project_path = str(req["project_path"])
                    build_script_path = str(req["build_script_path"])
                    half_symmetry = bool(req.get("half_symmetry", False))
                    even_name = str(req.get("even_name", ""))
                    odd_name = str(req.get("odd_name", ""))
                    full_name = str(req.get("full_name", ""))

                    oProject = oDesktop.NewProject()
                    oProject.SaveAs(project_path, True)

                    # Execute native geometry builder script inside this isolated project
                    with open(build_script_path, encoding="utf-8") as _script_f:
                        script_src = _script_f.read()
                    ns = {
                        "__name__": "__aedt_worker_exec__",
                        "oDesktop": oDesktop,
                        "oProject": oProject,
                        "__WORKER_PROJECT__": oProject,
                        "__WORKER_SKIP_SOLVE__": True,
                    }
                    exec(compile(script_src, build_script_path, "exec"), ns)

                    designs.clear()
                    design_sweep_cfgs.clear()
                    deriv_enabled_designs.clear()
                    base_sw = _extract_sweep_cfg(ns)
                    use_even_odd = bool(half_symmetry and odd_name)
                    if use_even_odd:
                        designs["even"] = oProject.SetActiveDesign(even_name)
                        designs["odd"] = oProject.SetActiveDesign(odd_name)
                        if base_sw is not None:
                            design_sweep_cfgs["even"] = dict(base_sw)
                            design_sweep_cfgs["odd"] = dict(base_sw)
                    else:
                        designs["full"] = oProject.SetActiveDesign(full_name)
                        if base_sw is not None:
                            design_sweep_cfgs["full"] = dict(base_sw)

                    oProject.Save()
                    _emit(
                        {
                            "ok": True,
                            "project_path": project_path,
                            "half_symmetry": half_symmetry,
                            "designs": list(designs.keys()),
                        }
                    )

                elif cmd == "rebuild_stage":
                    build_script_path = str(req["build_script_path"])
                    half_symmetry = bool(req.get("half_symmetry", half_symmetry))
                    even_name = str(req.get("even_name", ""))
                    odd_name = str(req.get("odd_name", ""))
                    full_name = str(req.get("full_name", ""))
                    delete_prev = bool(req.get("delete_previous_designs", False))
                    if oProject is None:
                        raise RuntimeError("Cannot rebuild_stage before init.")
                    prev_names: list[str] = []
                    d_obj = None
                    if delete_prev:
                        for d_obj in designs.values():
                            try:
                                dn = str(d_obj.GetName() or "")
                                if dn:
                                    prev_names.append(dn)
                            except Exception:
                                pass
                    # Release every COM design reference held by the worker BEFORE running the
                    # build script or deleting prev_names. In AEDT 2026.1, deleting/replacing the
                    # active solved design while pywin32 wrappers still hold it can fail with
                    # RPC_E_SERVERFAULT ("服务器出现意外情况").
                    designs.clear()
                    design_sweep_cfgs.clear()
                    deriv_enabled_designs.clear()
                    d_obj = None
                    des = None
                    oEven = None
                    oOdd = None
                    oFull = None
                    oVerify = None
                    ns = None
                    gc.collect()
                    with open(build_script_path, encoding="utf-8") as _script_f:
                        script_src = _script_f.read()
                    ns = {
                        "__name__": "__aedt_worker_stage2__",
                        "oDesktop": oDesktop,
                        "oProject": oProject,
                        "__WORKER_PROJECT__": oProject,
                        "__WORKER_SKIP_SOLVE__": True,
                    }
                    exec(compile(script_src, build_script_path, "exec"), ns)
                    base_sw = _extract_sweep_cfg(ns)
                    use_even_odd = bool(half_symmetry and odd_name)
                    new_active_names: set[str] = set()
                    if use_even_odd:
                        designs["even"] = oProject.SetActiveDesign(even_name)
                        designs["odd"] = oProject.SetActiveDesign(odd_name)
                        new_active_names.update({even_name, odd_name})
                        if base_sw is not None:
                            design_sweep_cfgs["even"] = dict(base_sw)
                            design_sweep_cfgs["odd"] = dict(base_sw)
                    else:
                        designs["full"] = oProject.SetActiveDesign(full_name)
                        new_active_names.add(full_name)
                        if base_sw is not None:
                            design_sweep_cfgs["full"] = dict(base_sw)
                    if delete_prev:
                        for old_dn in prev_names:
                            if old_dn and old_dn not in new_active_names:
                                try:
                                    oProject.DeleteDesign(old_dn)
                                except Exception:
                                    pass
                    oProject.Save()
                    _emit(
                        {
                            "ok": True,
                            "project_path": project_path,
                            "half_symmetry": half_symmetry,
                            "designs": list(designs.keys()),
                        }
                    )

                elif cmd == "solve":
                    t0 = time.time()
                    variables = dict(req.get("variables") or {})
                    s2p_out = str(req["s2p_out"])
                    max_delta_s = req.get("max_delta_s")
                    max_passes = req.get("max_passes")
                    enable_derivatives = bool(req.get("enable_derivatives", False))
                    derivative_vars = [str(v) for v in (req.get("derivative_vars") or [])] if enable_derivatives else []
                    derivatives_out = str(req.get("derivatives_out") or "")
                    stem = os.path.splitext(s2p_out)[0]
                    _unlink_if_exists(s2p_out)
                    if derivatives_out:
                        _unlink_if_exists(derivatives_out)

                    deriv_payload: dict[str, object] | None = None
                    deriv_error = ""

                    if "even" in designs and "odd" in designs:
                        oEven = designs["even"]
                        oOdd = designs["odd"]
                        _set_design_vars(oEven, variables)
                        _set_design_vars(oOdd, variables)
                        d_ok_e = _tighten_setup(
                            oEven,
                            max_delta_s,
                            max_passes,
                            derivative_vars=derivative_vars or None,
                            clear_derivatives=(not derivative_vars and "even" in deriv_enabled_designs),
                        )
                        d_ok_o = _tighten_setup(
                            oOdd,
                            max_delta_s,
                            max_passes,
                            derivative_vars=derivative_vars or None,
                            clear_derivatives=(not derivative_vars and "odd" in deriv_enabled_designs),
                        )
                        if d_ok_e:
                            deriv_enabled_designs.add("even")
                        elif not derivative_vars:
                            deriv_enabled_designs.discard("even")
                        if d_ok_o:
                            deriv_enabled_designs.add("odd")
                        elif not derivative_vars:
                            deriv_enabled_designs.discard("odd")
                        even_s1p = f"{stem}_even.s1p"
                        odd_s1p = f"{stem}_odd.s1p"
                        _unlink_if_exists(even_s1p)
                        _unlink_if_exists(odd_s1p)
                        _run_analyze(
                            oEven,
                            "Setup1",
                            oDesktop=oDesktop,
                            oProject=oProject,
                            sweep_cfg=design_sweep_cfgs.get("even"),
                        )
                        _run_analyze(
                            oOdd,
                            "Setup1",
                            oDesktop=oDesktop,
                            oProject=oProject,
                            sweep_cfg=design_sweep_cfgs.get("odd"),
                        )
                        _export_touchstone(
                            oEven,
                            even_s1p,
                            z0_ohm=float((design_sweep_cfgs.get("even") or {}).get("z0_ohm", 50.0)),
                        )
                        _export_touchstone(
                            oOdd,
                            odd_s1p,
                            z0_ohm=float((design_sweep_cfgs.get("odd") or {}).get("z0_ohm", 50.0)),
                        )
                        npts = _combine_even_odd_s1p_to_s2p(even_s1p, odd_s1p, s2p_out)
                        if enable_derivatives and derivative_vars and d_ok_e and d_ok_o:
                            try:
                                d_e = _query_hfss_derivative_traces(oEven, derivative_vars, is_one_port=True)
                                d_o = _query_hfss_derivative_traces(oOdd, derivative_vars, is_one_port=True)
                                deriv_payload = _combine_even_odd_derivatives(d_e, d_o)
                            except Exception as exc_d:
                                deriv_error = str(exc_d)
                    else:
                        oFull = designs["full"]
                        _set_design_vars(oFull, variables)
                        d_ok_f = _tighten_setup(
                            oFull,
                            max_delta_s,
                            max_passes,
                            derivative_vars=derivative_vars or None,
                            clear_derivatives=(not derivative_vars and "full" in deriv_enabled_designs),
                        )
                        if d_ok_f:
                            deriv_enabled_designs.add("full")
                        elif not derivative_vars:
                            deriv_enabled_designs.discard("full")
                        _run_analyze(
                            oFull,
                            "Setup1",
                            oDesktop=oDesktop,
                            oProject=oProject,
                            sweep_cfg=design_sweep_cfgs.get("full"),
                        )
                        _export_touchstone(
                            oFull,
                            s2p_out,
                            z0_ohm=float((design_sweep_cfgs.get("full") or {}).get("z0_ohm", 50.0)),
                            do_renorm=bool((design_sweep_cfgs.get("full") or {}).get("do_renorm", True)),
                        )
                        npts = 0
                        if enable_derivatives and derivative_vars and d_ok_f:
                            try:
                                deriv_payload = _query_hfss_derivative_traces(oFull, derivative_vars, is_one_port=False)
                            except Exception as exc_d:
                                deriv_error = str(exc_d)

                    saved_deriv_path = ""
                    if deriv_payload and derivatives_out:
                        try:
                            with open(derivatives_out, "w", encoding="utf-8") as fp_d:
                                json.dump(deriv_payload, fp_d)
                            saved_deriv_path = derivatives_out
                        except Exception as exc_w:
                            deriv_error = str(exc_w)

                    oProject.Save()
                    _emit(
                        {
                            "ok": True,
                            "elapsed_s": round(time.time() - t0, 2),
                            "s2p_out": s2p_out,
                            "npts": npts,
                            "derivatives_out": saved_deriv_path,
                            "derivatives_error": deriv_error,
                        }
                    )

                elif cmd == "prune_non_nominal":
                    pruned = 0
                    for des in designs.values():
                        pruned += _prune_non_nominal_variations(des, "Setup1")
                    if oProject is not None:
                        oProject.Save()
                    _emit({"ok": True, "pruned": pruned})

                elif cmd == "apply_vars":
                    variables = dict(req.get("variables") or {})
                    applied = []
                    for des in designs.values():
                        applied = _set_design_vars(des, variables)
                    if oProject is not None:
                        oProject.Save()
                    _emit({"ok": True, "applied": applied})

                elif cmd == "verify_full":
                    t0 = time.time()
                    full_script_path = str(req["full_script_path"])
                    v_design_name = str(req["full_design_name"])
                    s2p_out = str(req["s2p_out"])
                    _unlink_if_exists(s2p_out)
                    with open(full_script_path, encoding="utf-8") as _script_f:
                        script_src = _script_f.read()
                    ns = {
                        "__name__": "__aedt_worker_verify__",
                        "oDesktop": oDesktop,
                        "oProject": oProject,
                        "__WORKER_PROJECT__": oProject,
                        "__WORKER_SKIP_SOLVE__": True,
                    }
                    exec(compile(script_src, full_script_path, "exec"), ns)
                    oVerify = oProject.SetActiveDesign(v_design_name)
                    verify_sw = _extract_sweep_cfg(ns)
                    _run_analyze(
                        oVerify,
                        "Setup1",
                        oDesktop=oDesktop,
                        oProject=oProject,
                        sweep_cfg=verify_sw,
                    )
                    _export_touchstone(
                        oVerify,
                        s2p_out,
                        z0_ohm=float((verify_sw or {}).get("z0_ohm", 50.0)),
                    )
                    oProject.Save()
                    _emit(
                        {
                            "ok": True,
                            "elapsed_s": round(time.time() - t0, 2),
                            "s2p_out": s2p_out,
                            "design_name": v_design_name,
                        }
                    )

                else:
                    _emit({"ok": False, "error": f"Unknown command: {cmd}"})
            except Exception as exc:
                _emit(
                    {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=8),
                    }
                )
    except Exception as exc:
        _emit({"ok": False, "fatal": True, "error": str(exc), "traceback": traceback.format_exc(limit=8)})
    finally:
        try:
            if oProject is not None:
                for des in designs.values():
                    _prune_non_nominal_variations(des, "Setup1")
                oProject.Save()
                # In foreground GUI mode (--show-gui), keep the solved project & HFSS desktop
                # open so the engineer can inspect meshes/fields and reuse the session immediately!
                if (not show_gui) and oDesktop is not None:
                    try:
                        oDesktop.CloseProject(oProject.GetName())
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            # Only quit the AEDT application in headless/background mode when this worker proved
            # exact ownership of the desktop process AND confirmed no other projects are open.
            if (not show_gui) and oDesktop is not None and owned_desktop and owned_aedt_pid is not None:
                try:
                    remaining_projects = list(oDesktop.GetProjectList() or [])
                except Exception:
                    remaining_projects = ["unknown"]
                if len(remaining_projects) == 0:
                    oDesktop.QuitApplication()
            elif show_gui and oDesktop is not None:
                try:
                    oDesktop.RestoreWindow()
                except Exception:
                    pass
        except Exception:
            pass
        try:
            # Deterministically drop ALL COM wrappers before CoUninitialize() so AEDT can be
            # closed cleanly instead of remaining locked by lingering pywin32 references.
            designs.clear()
            design_sweep_cfgs.clear()
            deriv_enabled_designs.clear()
            oProject = None
            oDesktop = None
            oAnsoftApp = None
            oEven = None
            oOdd = None
            oFull = None
            oVerify = None
            d_obj = None
            des = None
            ns = None
            gc.collect()
        except Exception:
            pass
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass


if __name__ == "__main__":
    main()
