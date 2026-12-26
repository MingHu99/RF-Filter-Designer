"""Managed Project Workspace Writeback Synchronizer for HFSS Auto-ASM Jobs (P0-2).

Decouples HFSS optimization job storage (``exports/hfss_jobs/<job_id>/``) from the persistent
per-project workspace (``projects/<project_id>/``) with 100% Coaxial + Planar/SIW parity and
frontend ``useFilterStore`` schema compatibility:
  * Updates ``structure/cavity_config.json`` with converged physical parameters & schema-valid
    ``tuning_timeline`` entry (``source="hfss"``, ``round``, ``ts``, ``screwDepths``).
  * Updates ``data/em_sim.json`` with schema-valid ``em_space_mapping`` (``freq_mhz``,
    ``history``, ``final_design``, ``final_rl_db``, ``final_il_db``, ``s_params``).
  * Updates ``data/bench_cat_cme.json`` with ``final_hfss.s2p`` (preferring ``full_verify_result``
    when available) for immediate Stage ④ CME analysis.
  * Generates full manufacturing artifacts via FastAPI-free ``bridge_em.model_factory``:
      - Coaxial: ``model_3d.step``, ``drawing_2d.dxf``, ``bom.md``, ``final_hfss.s2p``
      - Planar / SIW: ``model_3d.step``, ``drawing_2d.dxf``, ``top_copper.gtl``, ``bottom_copper.gbl``,
        ``board_outline.gko``, ``drill.drl``, ``pcb_bom.md``, ``pcb_manifest.json``, ``final_hfss.s2p``
  * Creates a strictly immutable ``revisions/<rev_tag>/`` archive (never overwrites prior revisions).
"""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.runtime_paths import ensure_bundle_root_on_sys_path

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

from app.services.project_workspace import (
    _get_project_lock,
    _load_managed_project_locked,
    _save_managed_project_locked,
    _snapshot_project_revision_locked,
    load_managed_project,
    sanitize_project_id,
)
from app.services.touchstone import parse_touchstone_s2p_string


def _reconstruct_coax_payload(job_state: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct complete coaxial geometry payload from ``auto_asm_request.json`` + ``best_design``."""
    bd = job_state.get("best_design")
    job_dir = job_state.get("job_dir")
    if not isinstance(bd, dict) or not job_dir:
        return {}
    req_file = Path(str(job_dir)) / "auto_asm_request.json"
    if not req_file.is_file():
        return {}
    raw_req = json.loads(req_file.read_text(encoding="utf-8"))
    if not isinstance(raw_req.get("payload"), dict):
        return {}
    bp = dict(raw_req["payload"])
    for src_k, dst_k in (
        ("rod_lengths_mm", "rod_lengths_mm"),
        ("screw_depths_mm", "tuning_screw_depths_mm"),
        ("iris_widths_mm", "iris_widths_mm"),
        ("iris_screw_depths_mm", "iris_screw_depths_mm"),
        ("tap_heights_mm", "tap_heights_mm"),
        ("tuning_screw_diameters_mm", "tuning_screw_diameters_mm"),
        ("iris_screw_diameters_mm", "iris_screw_diameters_mm"),
    ):
        if bd.get(src_k) is not None:
            bp[dst_k] = bd[src_k]
    if bd.get("post_spacings_mm"):
        bp["post_spacings_mm"] = bd["post_spacings_mm"]
        bp["channel_mode"] = "open_channel"
    if isinstance(bd.get("cross_probe_pens_mm"), dict) and bd["cross_probe_pens_mm"]:
        bp["cross_probe_pens_mm"] = [
            (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
            for k, v in bd["cross_probe_pens_mm"].items()
        ]
    if isinstance(bd.get("cross_widths_mm"), dict) and bd["cross_widths_mm"]:
        bp["cross_iris"] = [
            (int(k.split("-")[0]) - 1, int(k.split("-")[1]) - 1, float(v))
            for k, v in bd["cross_widths_mm"].items()
        ]
    return bp


def _generate_artifacts_from_payload(
    payload: dict[str, Any],
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    target_rl_db: float | None = None,
    topology: str | None = None,
    s2p_text: str | None = None,
    report_md: str | None = None,
    report_html: str | None = None,
) -> dict[str, str]:
    """Generate clean CAD / Gerber / DXF / BOM artifacts via FastAPI-free ``bridge_em.model_factory``."""
    from bridge_em.dxf_export import export_dxf_string
    from bridge_em.model_factory import build_coax_params_from_payload, build_model_from_payload
    from bridge_em.step_export import export_step_string

    artifacts: dict[str, str] = {}
    if s2p_text:
        artifacts["final_hfss.s2p"] = s2p_text
    if report_md:
        artifacts["asm_report.md"] = report_md
    if report_html:
        artifacts["asm_report.html"] = report_html

    if not payload or not payload.get("filter_kind"):
        return artifacts

    model = build_model_from_payload(payload)
    artifacts["model_3d.step"] = export_step_string(model)
    artifacts["drawing_2d.dxf"] = export_dxf_string(model, three_view=True)

    kind = str(payload.get("filter_kind", ""))
    if kind == "coaxial_cavity":
        from bridge_em.bom_export import build_coaxial_machining_bom

        coax_params = build_coax_params_from_payload(payload)
        bom = build_coaxial_machining_bom(
            coax_params,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            target_rl_db=target_rl_db,
            topology=topology,
        )
        if isinstance(bom, dict) and isinstance(bom.get("markdown"), str):
            artifacts["bom.md"] = bom["markdown"]
        if isinstance(bom, dict) and isinstance(bom.get("csv"), str):
            artifacts["cnc_holes.csv"] = bom["csv"]
    elif kind in {"waveguide_iris", "waveguide_circular"}:
        from bridge_em.waveguide_bom import build_waveguide_bom

        bom = build_waveguide_bom(model, payload)
        if isinstance(bom, dict) and isinstance(bom.get("markdown"), str):
            artifacts["bom.md"] = bom["markdown"]
    else:
        from bridge_em import gerber_export

        is_pcb_fn = getattr(gerber_export, "is_planar_pcb_model", None)
        is_pcb = (
            bool(is_pcb_fn(model))
            if callable(is_pcb_fn)
            else (
                kind == "siw_cavity"
                or kind.startswith("microstrip_")
                or (kind == "bandstop_notch" and any(getattr(p, "role", "") == "substrate" for p in model.parts))
            )
        )
        if is_pcb:
            from bridge_em.pcb_bom import build_pcb_fabrication_bom
            from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

            gerber = gerber_export.export_pcb_gerber_bundle(model)
            extra_cpwg_drills: list[tuple[float, float, float]] = []
            if isinstance(gerber, dict):
                files_map = gerber.get("files") if isinstance(gerber.get("files"), dict) else gerber
                for src_key, dst_name in (
                    ("top_copper.gtl", "top_copper.gtl"),
                    ("bottom_ground.gbl", "bottom_copper.gbl"),
                    ("bottom_copper.gbl", "bottom_copper.gbl"),
                    ("top_soldermask.gts", "top_soldermask.gts"),
                    ("bottom_soldermask.gbs", "bottom_soldermask.gbs"),
                    ("top_silkscreen.gto", "top_silkscreen.gto"),
                    ("board_outline.gko", "board_outline.gko"),
                    ("drill_vias.drl", "drill.drl"),
                    ("drill.drl", "drill.drl"),
                    ("manifest.json", "pcb_manifest.json"),
                ):
                    val = files_map.get(src_key)
                    if isinstance(val, str):
                        artifacts[dst_name] = val
                if "pcb_manifest.json" not in artifacts and isinstance(gerber.get("summary"), dict):
                    artifacts["pcb_manifest.json"] = json.dumps(gerber["summary"], ensure_ascii=False, indent=2)
                if isinstance(gerber.get("summary"), dict):
                    extra_cpwg_drills = list(gerber["summary"].get("cpwg_vias_xy_d_mm") or ())
            try:
                artifacts["blueprint_2d.svg"] = export_planar_siw_svg_string(model, dark_mode=False)
            except Exception:
                pass
            bom = build_pcb_fabrication_bom(model, extra_drills=extra_cpwg_drills)
            if isinstance(bom, dict) and isinstance(bom.get("markdown"), str):
                artifacts["pcb_bom.md"] = bom["markdown"]
                artifacts["bom.md"] = bom["markdown"]
            if isinstance(bom, dict) and isinstance(bom.get("csv"), str):
                artifacts["pcb_drill_dimensions.csv"] = bom["csv"]

    return artifacts


_PLANAR_LPF_KINDS = frozenset({"microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"})


def _compute_matrix_sig(mat: Any) -> str:
    rows = mat.get("matrix") if isinstance(mat, dict) else mat
    if not isinstance(rows, list) or not rows:
        return ""
    out_rows: list[str] = []
    for r in rows:
        if isinstance(r, list):
            out_rows.append(
                ",".join(f"{float(v):.4f}" if isinstance(v, (int, float)) and math.isfinite(float(v)) else "NaN" for v in r)
            )
        else:
            out_rows.append("")
    return ";".join(out_rows)


def _parse_s2p_summary(
    s2p_text: str,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    is_lowpass: bool = False,
) -> tuple[dict[str, list[float]], float | None, float | None]:
    """Parse Touchstone S2P into UI-ready ``freq_mhz/s11_db/s21_db`` arrays and in-band RL/IL."""
    ts = parse_touchstone_s2p_string(s2p_text)
    freqs = np.asarray(ts.freq_mhz, dtype=np.float64)
    s11 = np.asarray(ts.s11, dtype=np.complex128)
    s21 = np.asarray(ts.s21, dtype=np.complex128)
    s11_db = [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s11]
    s21_db = [round(float(20.0 * math.log10(max(abs(v), 1e-12))), 3) for v in s21]
    if is_lowpass:
        fc = bandwidth_mhz if bandwidth_mhz > 0 else center_freq_mhz
        f_lo = 0.05 * fc
        f_hi = 0.96 * fc
    else:
        f_lo = center_freq_mhz - 0.5 * bandwidth_mhz
        f_hi = center_freq_mhz + 0.5 * bandwidth_mhz
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mask):
        mask = np.ones_like(freqs, dtype=bool)
    rl_db = round(float(-20.0 * math.log10(np.max(np.maximum(np.abs(s11[mask]), 1e-12)))), 3)
    il_db = round(float(-20.0 * math.log10(np.min(np.maximum(np.abs(s21[mask]), 1e-12)))), 3)
    return (
        {"freq_mhz": [round(float(f), 3) for f in freqs], "s11_db": s11_db, "s21_db": s21_db},
        rl_db,
        il_db,
    )


def _build_frontend_design_obj(
    payload: dict[str, Any],
    *,
    filter_kind: str,
    order: int,
) -> dict[str, Any]:
    """Build a ``SpaceMappingIter['design']`` object accepted by ``EmOptimizationPanel`` & ``cavityTelemetry``."""
    if filter_kind == "coaxial_cavity":
        rods = [float(v) for v in (payload.get("rod_lengths_mm") or [15.0] * order)]
        irises = [float(v) for v in (payload.get("iris_widths_mm") or [6.0] * max(1, order - 1))]
        taps = payload.get("tap_heights_mm") or [6.0, 6.0]
        raw_cross = payload.get("cross_iris") or ()
        cross_pairs_out = [
            [int(a) + 1, int(b) + 1]
            for a, b, _ in raw_cross
        ]
        cross_dims_out = [float(w) for _, _, w in raw_cross]
        design_dict: dict[str, Any] = {
            "resonator_lengths_mm": rods,
            "coupling_dims_mm": irises,
            "port_dims_mm": [float(taps[0]), float(taps[1] if len(taps) > 1 else taps[0])],
            "cavity_width_mm": float(payload.get("cavity_width_mm") or 20.0),
            "cavity_height_mm": float(payload.get("cavity_height_mm") or 26.0),
            "rod_diameter_mm": float(payload.get("rod_diameter_mm") or 6.0),
            "channel_mode": str(payload.get("channel_mode") or "iris_septum"),
            "post_spacings_mm": payload.get("post_spacings_mm"),
            "end_wall_clearances_mm": payload.get("end_wall_clearances_mm"),
            "substrate_er": 1.0,
            "substrate_height_mm": 0.0,
            "strip_width_mm": 0.0,
        }
        if cross_pairs_out:
            design_dict["cross_pairs"] = cross_pairs_out
            design_dict["cross_dims_mm"] = cross_dims_out
        return design_dict
    if filter_kind == "waveguide_iris":
        cavs = [float(v) for v in (payload.get("cavity_lengths_mm") or [])]
        irises = [float(v) for v in (payload.get("iris_widths_mm") or [])]
        return {
            "resonator_lengths_mm": cavs or [15.0] * order,
            "coupling_dims_mm": irises[1:-1] if len(irises) >= order + 1 else irises,
            "port_dims_mm": [irises[0], irises[-1]] if len(irises) >= 2 else [10.0, 10.0],
            "cavity_width_mm": float(payload.get("a_mm") or 22.86),
            "cavity_height_mm": float(payload.get("b_mm") or 10.16),
            "rod_diameter_mm": 0.0,
            "strip_width_mm": 0.0,
        }
    if filter_kind == "siw_cavity":
        cavs = list(payload.get("siw_cavities") or [])
        shape = str(payload.get("siw_cavity_shape") or "rectangular")
        res_lens = [float(c[3] if shape == "rectangular" else c[2]) for c in cavs] or [5.0] * order
        irises = [
            float(a[2])
            for a in (payload.get("siw_iris_apertures") or [])
            if 1 <= int(a[0]) <= order and 1 <= int(a[1]) <= order
        ] or [2.0] * max(1, order - 1)
        fw = float(payload.get("feed_width_mm") or 0.8)
        tw = float(payload.get("taper_width_mm") or fw)
        return {
            "resonator_lengths_mm": res_lens,
            "coupling_dims_mm": irises,
            "port_dims_mm": [fw, tw],
            "cavity_width_mm": float(cavs[0][2]) if cavs else 5.0,
            "cavity_height_mm": float(payload.get("substrate_height_mm") or 0.254),
            "rod_diameter_mm": float(payload.get("via_diameter_mm") or 0.30),
            "substrate_er": float(payload.get("substrate_er") or 2.2),
            "substrate_height_mm": float(payload.get("substrate_height_mm") or 0.254),
            "strip_width_mm": fw,
        }
    res_lens = [float(v) for v in (payload.get("strip_lengths_mm") or [10.0] * order)]
    gaps = [float(v) for v in (payload.get("gaps_mm") or [0.3] * max(1, order - 1))]
    fw = float(payload.get("feed_width_mm") or 1.0)
    tap = float(payload.get("tap_offset_mm") or fw)
    sw = float((payload.get("strip_widths_mm") or [fw])[0])
    return {
        "resonator_lengths_mm": res_lens,
        "coupling_dims_mm": gaps,
        "port_dims_mm": [fw, tap],
        "cavity_width_mm": 0.0,
        "cavity_height_mm": float(payload.get("substrate_height_mm") or 0.508),
        "rod_diameter_mm": 0.0,
        "substrate_er": float(payload.get("substrate_er") or 3.55),
        "substrate_height_mm": float(payload.get("substrate_height_mm") or 0.508),
        "strip_width_mm": sw,
    }


def _interp_or_fallback_trace(
    s2p_path_str: str | None,
    target_freq_mhz: np.ndarray,
    fallback_s11_db: list[float],
    fallback_s21_db: list[float],
) -> tuple[list[float], list[float]]:
    """Read an iteration's S2P file and interpolate cleanly onto ``target_freq_mhz``."""
    if s2p_path_str and Path(s2p_path_str).is_file():
        try:
            ts = parse_touchstone_s2p_string(Path(s2p_path_str).read_text(encoding="utf-8", errors="ignore"))
            f_src = np.asarray(ts.freq_mhz, dtype=np.float64)
            s11_src = 20.0 * np.log10(np.maximum(np.abs(np.asarray(ts.s11, dtype=np.complex128)), 1e-12))
            s21_src = 20.0 * np.log10(np.maximum(np.abs(np.asarray(ts.s21, dtype=np.complex128)), 1e-12))
            if f_src.size >= 2:
                s11_out = np.interp(target_freq_mhz, f_src, s11_src)
                s21_out = np.interp(target_freq_mhz, f_src, s21_src)
                return (
                    [round(float(v), 3) for v in s11_out],
                    [round(float(v), 3) for v in s21_out],
                )
        except Exception:
            pass
    return list(fallback_s11_db), list(fallback_s21_db)


def writeback_hfss_job_to_project(
    *,
    project_id: str,
    job_state: dict[str, Any],
    center_freq_mhz: float | None = None,
    bandwidth_mhz: float | None = None,
    target_matrix: list[list[float]] | None = None,
    topology: str | None = None,
    revision_tag: str | None = None,
    report_md: str | None = None,
    report_html: str | None = None,
) -> dict[str, Any]:
    """Write converged HFSS Auto-ASM results & fabrication deliverables back into ``projects/<project_id>/``."""
    # Strict validation rejects path traversal like "../foo" instead of silently rewriting
    pid = sanitize_project_id(project_id, strict=True)
    now_dt = datetime.now(UTC)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    now_ms = int(time.time() * 1000)
    job_id = str(job_state.get("job_id") or "hfss_job")

    best_payload = job_state.get("best_payload") if isinstance(job_state.get("best_payload"), dict) else {}
    if not best_payload:
        best_payload = _reconstruct_coax_payload(job_state)
    filter_kind = str(job_state.get("filter_kind") or best_payload.get("filter_kind") or "coaxial_cavity")
    order = int(job_state.get("order") or best_payload.get("order") or 4)

    try:
        peek_bundle = load_managed_project(pid)
    except FileNotFoundError:
        peek_bundle = {}
    peek_struct = peek_bundle.get("structure") if isinstance(peek_bundle.get("structure"), dict) else {}
    peek_spec = peek_struct.get("spec") if isinstance(peek_struct.get("spec"), dict) else {}
    pre_f0 = float(center_freq_mhz or peek_spec.get("center_freq_mhz") or 10000.0)
    pre_bw = float(bandwidth_mhz or peek_spec.get("bandwidth_mhz") or 500.0)
    is_lpf_kind = (filter_kind in _PLANAR_LPF_KINDS) or (str(peek_spec.get("filter_type") or "").lower() == "lowpass")

    # Prefer full-model verified S2P when present (coaxial half-symmetry verification)
    s2p_path_str = ""
    full_ver = job_state.get("full_verify_result")
    if isinstance(full_ver, dict) and full_ver.get("s2p_path"):
        s2p_path_str = str(full_ver["s2p_path"])
    if not s2p_path_str or not Path(s2p_path_str).is_file():
        s2p_path_str = str(job_state.get("best_s2p_path") or "")

    s2p_text: str | None = None
    best_s_params: dict[str, list[float]] = (
        dict(job_state["best_s_params"]) if isinstance(job_state.get("best_s_params"), dict) else {}
    )
    best_rl = job_state.get("best_rl_db")
    best_il = job_state.get("best_il_db")
    if s2p_path_str and Path(s2p_path_str).is_file():
        s2p_text = Path(s2p_path_str).read_text(encoding="utf-8", errors="ignore")
        if not best_s_params.get("freq_mhz") or best_il is None:
            try:
                parsed_sp, parsed_rl, parsed_il = _parse_s2p_summary(
                    s2p_text,
                    center_freq_mhz=pre_f0,
                    bandwidth_mhz=pre_bw,
                    is_lowpass=is_lpf_kind,
                )
                if not best_s_params.get("freq_mhz"):
                    best_s_params = parsed_sp
                if best_rl is None:
                    best_rl = parsed_rl
                if best_il is None:
                    best_il = parsed_il
            except Exception:
                pass

    # Pre-generate heavy CAD/Gerber/DXF artifacts BEFORE acquiring the project write lock
    artifacts = _generate_artifacts_from_payload(
        best_payload,
        center_freq_mhz=pre_f0,
        bandwidth_mhz=pre_bw,
        target_rl_db=float(job_state["target_rl_db"]) if job_state.get("target_rl_db") is not None else None,
        topology=topology or peek_spec.get("topology"),
        s2p_text=s2p_text,
        report_md=report_md,
        report_html=report_html,
    )

    with _get_project_lock(pid):
        try:
            bundle = _load_managed_project_locked(pid)
        except FileNotFoundError:
            default_rl = float(job_state.get("target_rl_db") or 20.0)
            bundle = {
                "name": pid,
                "structure": {
                    "spec": {
                        "name": pid,
                        "order": order,
                        "filter_type": "lowpass" if filter_kind in _PLANAR_LPF_KINDS else "bandpass",
                        "prototype": "chebyshev",
                        "return_loss_db": default_rl,
                        "stopband_attenuation_db": 40.0,
                        "center_freq_mhz": float(center_freq_mhz or 10000.0),
                        "bandwidth_mhz": float(bandwidth_mhz or 500.0),
                        "topology": topology or "inline",
                        "transmission_zeros": [],
                    },
                    "cavity_config": {"filterKind": filter_kind},
                    "tuning_timeline": [],
                },
                "data": {},
            }

        struct = dict(bundle.get("structure") or {})
        data = dict(bundle.get("data") or {})
        spec = dict(struct.get("spec") or {})
        f0 = float(center_freq_mhz or spec.get("center_freq_mhz") or 10000.0)
        bw = float(bandwidth_mhz or spec.get("bandwidth_mhz") or 500.0)
        if target_matrix is not None:
            struct["active_matrix"] = target_matrix
        if s2p_text is not None:
            data["cme_s2p_text"] = s2p_text
            data["cme_source_label"] = f"HFSS Auto-ASM ({job_id})"

        best_vars = job_state.get("best_vars_mm") or job_state.get("best_vars") or job_state.get("best_design") or {}
        is_converged = (
            bool(job_state["converged"])
            if job_state.get("converged") is not None
            else bool(job_state.get("status") == "converged")
        )
        target_rl_val = float(job_state.get("target_rl_db") or spec.get("return_loss_db") or 20.0)

        freq_axis = list(best_s_params.get("freq_mhz") or job_state.get("freq_mhz") or [])
        if len(freq_axis) < 2:
            freq_axis = [round(f0 - bw, 3), round(f0, 3), round(f0 + bw, 3)]
        freq_arr = np.asarray(freq_axis, dtype=np.float64)
        n_pts = len(freq_axis)
        best_s11_db = list(best_s_params.get("s11_db") or [])
        best_s21_db = list(best_s_params.get("s21_db") or [])
        if len(best_s11_db) != n_pts:
            rl_fill = -abs(float(best_rl)) if best_rl is not None else -20.0
            best_s11_db = [round(rl_fill, 3)] * n_pts
        if len(best_s21_db) != n_pts:
            il_fill = -abs(float(best_il)) if best_il is not None else -0.5
            best_s21_db = [round(il_fill, 3)] * n_pts

        final_design_obj = _build_frontend_design_obj(best_payload, filter_kind=filter_kind, order=order)
        raw_history = list(job_state.get("history") or [])
        sm_history: list[dict[str, Any]] = []
        for idx_h, h in enumerate(raw_history):
            if not isinstance(h, dict):
                continue
            it_num = int(h.get("iteration", idx_h))
            rl_h = float(h.get("passband_rl_db") if h.get("passband_rl_db") is not None else (h.get("inband_rl_db") if h.get("inband_rl_db") is not None else (best_rl or 0.0)))
            err_h = float(h.get("parameter_error_norm") if h.get("parameter_error_norm") is not None else (h.get("cme_residual") if h.get("cme_residual") is not None else (h.get("err_norm") or 0.0)))
            h_s11 = h.get("s11_db") if isinstance(h.get("s11_db"), list) and len(h["s11_db"]) == n_pts else None
            h_s21 = h.get("s21_db") if isinstance(h.get("s21_db"), list) and len(h["s21_db"]) == n_pts else None
            if h_s11 is None or h_s21 is None:
                h_s11, h_s21 = _interp_or_fallback_trace(
                    str(h.get("s2p_path") or ""), freq_arr, best_s11_db, best_s21_db
                )
            sm_history.append(
                {
                    "iteration": it_num,
                    "parameter_error_norm": round(err_h, 5),
                    "passband_rl_db": round(rl_h, 3),
                    "measured_f0_mhz": round(float(h.get("measured_f0_mhz") or f0), 3),
                    "measured_bw_mhz": round(float(h.get("measured_bw_mhz") or bw), 3),
                    "s11_db": h_s11,
                    "s21_db": h_s21,
                    "design": final_design_obj,
                }
            )
        if not sm_history:
            sm_history.append(
                {
                    "iteration": 0,
                    "parameter_error_norm": 0.0,
                    "passband_rl_db": round(float(best_rl) if best_rl is not None else 0.0, 3),
                    "measured_f0_mhz": round(f0, 3),
                    "measured_bw_mhz": round(bw, 3),
                    "s11_db": best_s11_db,
                    "s21_db": best_s21_db,
                    "design": final_design_obj,
                }
            )

        # Update cavity_config, coaxial em_live_tune_overrides, & schema-valid tuning_timeline checkpoint
        cav_cfg = dict(struct.get("cavity_config") or {})
        cav_cfg["filterKind"] = filter_kind
        if best_payload:
            cav_cfg["converged_payload"] = best_payload
        if best_vars:
            cav_cfg["converged_vars_mm"] = best_vars
        struct["cavity_config"] = cav_cfg

        if filter_kind == "coaxial_cavity" and best_payload:
            live_ov = dict(struct.get("em_live_tune_overrides") or {})
            # Use exact EmLiveTuneOverrides keys accepted by frontend validateLiveTuneOverrides()
            if isinstance(best_payload.get("rod_lengths_mm"), list) and len(best_payload["rod_lengths_mm"]) == order:
                live_ov["perRodLengths"] = [float(v) for v in best_payload["rod_lengths_mm"]]
            is_open_ch = best_payload.get("channel_mode") == "open_channel"
            iris_src = best_payload.get("post_spacings_mm") if is_open_ch else best_payload.get("iris_widths_mm")
            if isinstance(iris_src, list) and len(iris_src) == max(0, order - 1):
                live_ov["perIrisWidths"] = [float(v) for v in iris_src]
            if isinstance(best_payload.get("tuning_screw_depths_mm"), list) and len(best_payload["tuning_screw_depths_mm"]) == order:
                live_ov["perScrewDepths"] = [float(v) for v in best_payload["tuning_screw_depths_mm"]]
            if isinstance(best_payload.get("tap_heights_mm"), (list, tuple)) and len(best_payload["tap_heights_mm"]) == 2:
                live_ov["overrideTapHeights"] = [
                    float(best_payload["tap_heights_mm"][0]),
                    float(best_payload["tap_heights_mm"][1]),
                ]
            if isinstance(best_payload.get("iris_screw_depths_mm"), list) and len(best_payload["iris_screw_depths_mm"]) == max(0, order - 1):
                live_ov["perIrisScrewDepths"] = [float(v) for v in best_payload["iris_screw_depths_mm"]]
            if isinstance(best_payload.get("cross_probe_pens_mm"), (list, tuple)) and best_payload["cross_probe_pens_mm"]:
                pen_map_wb = {
                    f"{min(int(a), int(b)) + 1}-{max(int(a), int(b)) + 1}": float(p)
                    for a, b, p in best_payload["cross_probe_pens_mm"]
                }
                live_ov["perCrossPens"] = pen_map_wb
                cur_cpens = dict(cav_cfg.get("crossProbePensByPair") or {})
                cur_cpens.update(pen_map_wb)
                cav_cfg["crossProbePensByPair"] = cur_cpens
            if isinstance(best_payload.get("cross_iris"), (list, tuple)) and best_payload["cross_iris"]:
                cur_cw = dict(cav_cfg.get("irisWidthsByPair") or {})
                for a, b, cw_v in best_payload["cross_iris"]:
                    cur_cw[f"{min(int(a), int(b)) + 1}-{max(int(a), int(b)) + 1}"] = float(cw_v)
                cav_cfg["irisWidthsByPair"] = cur_cw
            struct["cavity_config"] = cav_cfg
            struct["em_live_tune_overrides"] = live_ov

        timeline = list(struct.get("tuning_timeline") or [])
        tl_id = f"hfss_{job_id}_{now_dt.strftime('%H%M%S')}"
        screw_depths = (
            [float(v) for v in best_payload["tuning_screw_depths_mm"]]
            if isinstance(best_payload.get("tuning_screw_depths_mm"), list)
            and len(best_payload["tuning_screw_depths_mm"]) == order
            else [0.0] * order
        )
        tl_entry: dict[str, Any] = {
            "id": tl_id,
            "label": f"HFSS Auto-ASM ({job_id})",
            "source": "hfss",
            "round": len(timeline) + 1,
            "ts": now_ms,
            "screwDepths": screw_depths,
            "rlDb": float(best_rl) if best_rl is not None else None,
            "converged": is_converged,
            "filter_kind": filter_kind,
            "vars_mm": best_vars,
        }
        if isinstance(best_payload.get("rod_lengths_mm"), list) and len(best_payload["rod_lengths_mm"]) == order:
            tl_entry["rodLengths"] = [float(v) for v in best_payload["rod_lengths_mm"]]
        tl_iris_src = (
            best_payload.get("post_spacings_mm")
            if best_payload.get("channel_mode") == "open_channel"
            else best_payload.get("iris_widths_mm")
        )
        if isinstance(tl_iris_src, list) and len(tl_iris_src) == max(0, order - 1):
            tl_entry["irisWidths"] = [float(v) for v in tl_iris_src]
        timeline.append(tl_entry)
        struct["tuning_timeline"] = timeline[-30:]
        struct["active_timeline_id"] = tl_id

        final_rl_num = float(best_rl) if best_rl is not None else float(sm_history[-1]["passband_rl_db"])
        final_il_num = float(best_il) if best_il is not None else None
        # Full SpaceMappingData schema accepted by EmOptimizationPanel, emCharts, ExportCenterModal & ReliabilityPanel
        data["em_space_mapping"] = {
            "task_id": job_id,
            "job_id": job_id,
            "engine": job_state.get("engine") or "hfss_auto_asm",
            "filter_kind": filter_kind,
            "status": job_state.get("status"),
            "converged": is_converged,
            "iterations_used": len(sm_history),
            "target_rl_db": target_rl_val,
            "initial_rl_db": float(sm_history[0]["passband_rl_db"]),
            "final_rl_db": final_rl_num,
            "final_il_db": final_il_num,
            "initial_f0_error_pct": 0.0,
            "initial_bw_error_pct": 0.0,
            "freq_mhz": freq_axis,
            "final_design": final_design_obj,
            "best_vars_mm": best_vars,
            "history": sm_history,
            "s_params": {"freq_mhz": freq_axis, "s11_db": best_s11_db, "s21_db": best_s21_db},
            "synced_at": now_iso,
        }
        if filter_kind != "coaxial_cavity" and best_payload:
            sub_preset = str(
                cav_cfg.get("substratePreset")
                or best_payload.get("substrate_preset")
                or best_payload.get("substrate_name")
                or "RO4350B_0508"
            )
            mat_sig = _compute_matrix_sig(struct.get("active_matrix") or target_matrix)
            status_str = "converged" if is_converged else str(job_state.get("status") or "completed")
            # Canonical camelCase PlanarAsmConvergedState (frontend projectValidation.ts) + compat keys
            data["planar_asm_converged"] = {
                "filterKind": filter_kind,
                "order": order,
                "centerFreqMhz": f0,
                "bandwidthMhz": bw,
                "substratePreset": sub_preset,
                "matrixSig": mat_sig,
                "jobId": job_id,
                "status": status_str,
                "bestRlDb": final_rl_num,
                "bestIlDb": final_il_num,
                "bestVarsMm": best_vars,
                "bestPayload": best_payload,
                "updatedAt": now_ms,
                "converged": is_converged,
                "synced_at": now_iso,
            }

        manifest = _save_managed_project_locked(
            pid,
            {
                "name": bundle.get("name") or pid,
                "structure": struct,
                "data": data,
            },
            artifacts=artifacts,
        )

        rev_tag = revision_tag or f"rev_{job_id}_{now_dt.strftime('%Y%m%d_%H%M%S')}"
        rev_meta = _snapshot_project_revision_locked(
            pid,
            rev_tag,
            note=f"HFSS Auto-ASM writeback (RL={best_rl} dB, IL={best_il} dB)",
        )

    return {
        "ok": True,
        "project_id": pid,
        "revision_tag": rev_meta["revision_tag"],
        "written_artifacts": sorted(artifacts.keys()),
        "manifest": manifest,
    }
