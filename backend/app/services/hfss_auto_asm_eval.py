"""Coaxial Auto-ASM S-parameter evaluation, design reconstruction and adjoint loaders."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.services.hfss_auto_asm_plan import AsmVarSpec
from app.services.touchstone import parse_touchstone_s2p_string


def _select_main_passband_3db(
    freq_mhz: np.ndarray,
    s21_db: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> tuple[float, float, dict[str, Any]]:
    """Select the primary 3 dB passband island by grouping contiguous super-threshold intervals.

    Prevents double-peaked or spurious-contaminated traces from averaging ``above3[0]`` and
    ``above3[-1]`` into the deep stopband valley between two disjoint peaks.
    """
    f = np.asarray(freq_mhz, dtype=np.float64)
    s_db = np.asarray(s21_db, dtype=np.float64)
    if f.size == 0:
        return float(center_freq_mhz), 0.0, {"num_islands": 0, "peak_db": -120.0}

    pk = float(np.max(s_db))
    bw_ref = max(1e-3, float(bandwidth_mhz))

    def _collect_islands(thresh_db: float) -> list[np.ndarray]:
        idx = np.where(s_db >= thresh_db)[0]
        if idx.size == 0:
            return []
        splits = np.where(np.diff(idx) > 1)[0] + 1
        return [seg for seg in np.split(idx, splits) if seg.size > 0]

    islands = _collect_islands(pk - 3.0)
    # If all top-3dB islands are needle-thin spikes (< 0.12 * BW) while a broader main passband
    # sits slightly lower (within 9 dB of pk and above -28 dB), include local islands too.
    if islands and all(float(f[seg[-1]] - f[seg[0]]) < 0.12 * bw_ref for seg in islands):
        wide_thresh = max(pk - 9.0, -28.0)
        if wide_thresh < pk - 3.0:
            broader = _collect_islands(wide_thresh)
            if len(broader) > len(islands):
                islands = broader

    if not islands:
        pk_i = int(np.argmax(s_db))
        return float(f[pk_i]), 0.0, {"num_islands": 0, "peak_db": pk}

    best_score = -1e18
    best_mid = float(f[int(np.argmax(s_db))])
    best_bw = 0.0
    best_pk = pk
    for seg in islands:
        seg_vals = s_db[seg]
        seg_pk = float(np.max(seg_vals))
        sub_mask = seg_vals >= (seg_pk - 3.0)
        sub_idx = seg[sub_mask]
        if sub_idx.size >= 2:
            f_lo_i = float(f[sub_idx[0]])
            f_hi_i = float(f[sub_idx[-1]])
            seg_mid = 0.5 * (f_lo_i + f_hi_i)
            seg_bw = max(0.0, f_hi_i - f_lo_i)
        else:
            pk_local = int(seg[int(np.argmax(seg_vals))])
            seg_mid = float(f[pk_local])
            seg_bw = 0.0

        s_peak = (seg_pk - pk) / 3.0
        bw_ratio = seg_bw / bw_ref
        s_bw = min(1.0, bw_ratio / 0.55) - 0.35 * max(0.0, bw_ratio - 1.8)
        dist_bw = abs(seg_mid - float(center_freq_mhz)) / bw_ref
        s_dist = -0.45 * min(6.0, dist_bw)
        score = 1.20 * s_peak + 1.10 * s_bw + s_dist
        if score > best_score:
            best_score = score
            best_mid = seg_mid
            best_bw = seg_bw
            best_pk = seg_pk

    return (
        best_mid,
        best_bw,
        {
            "num_islands": len(islands),
            "peak_db": pk,
            "selected_peak_db": best_pk,
        },
    )


def _estimate_oof_resonance_with_confidence(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> tuple[float | None, float, str]:
    """Estimate actual filter resonance center frequency with an explicit confidence score in [0, 1].

    Returns ``(f_est_mhz, confidence, method)``. In weak-signal / flat noise-floor scenarios with
    no prominent S21 island, no sharp S11 group-delay peak, and no unambiguous band-edge skirt,
    returns ``(None, 0.0, "low_confidence")`` so callers never blindly force a fabricated detuning.
    """
    f = np.asarray(freq_mhz, dtype=np.float64)
    if f.size == 0:
        return None, 0.0, "empty"
    s21_mag = np.abs(np.asarray(s21, dtype=np.complex128))
    s21_db = 20.0 * np.log10(np.maximum(s21_mag, 1e-12))
    max_s21_db = float(np.max(s21_db))
    med_s21_db = float(np.median(s21_db))
    prominence_db = max_s21_db - med_s21_db

    if max_s21_db > -35.0 and prominence_db >= 2.5:
        f_isl, _bw_isl, _ = _select_main_passband_3db(f, s21_db, center_freq_mhz, bandwidth_mhz)
        conf = 0.85 if max_s21_db > -22.0 else (0.60 + 0.20 * min(1.0, (prominence_db - 2.5) / 8.0))
        return float(f_isl), round(float(conf), 3), "s21_3db_island"

    # Below -35 dB (or nearly flat weak transmission), reflection group delay -d(angle(S11))/df
    # still peaks sharply at f_res when ports couple into the first/last cavity.
    if len(f) >= 5:
        ph = np.unwrap(np.angle(np.asarray(s11, dtype=np.complex128)))
        gd = -np.gradient(ph, f)
        med = float(np.median(np.abs(gd)))
        pk_idx = int(np.argmax(gd))
        if float(gd[pk_idx]) > max(1e-4, 2.5 * med):
            return float(f[pk_idx]), 0.65, "s11_group_delay"

    # Resonance lies beyond one edge of the sweep: require an unambiguous skirt rise (> +3 dB over
    # opposite edge and clearly above interior median) before claiming an out-of-sweep direction.
    k = max(1, min(5, len(s21_mag) // 4))
    left_lvl = float(np.mean(s21_mag[:k]))
    right_lvl = float(np.mean(s21_mag[-k:]))
    mid_lvl = float(np.median(s21_mag))
    if right_lvl > max(left_lvl * 1.42, mid_lvl * 1.35) and right_lvl > 1e-5:
        return float(f[-1] + 0.5 * bandwidth_mhz), 0.48, "high_edge_skirt"
    if left_lvl > max(right_lvl * 1.42, mid_lvl * 1.35) and left_lvl > 1e-5:
        return float(f[0] - 0.5 * bandwidth_mhz), 0.48, "low_edge_skirt"

    return None, 0.0, "low_confidence"


def _estimate_oof_resonance_mhz(
    freq_mhz: np.ndarray,
    s11: np.ndarray,
    s21: np.ndarray,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> float:
    """Estimate actual filter resonance center frequency even when passband is outside or on edge of sweep."""
    f_est, _conf, _method = _estimate_oof_resonance_with_confidence(
        freq_mhz, s11, s21, center_freq_mhz, bandwidth_mhz
    )
    return float(f_est) if f_est is not None else float(center_freq_mhz)


def _evaluate_s2p_metrics(
    s2p_text: str,
    center_freq_mhz: float,
    bandwidth_mhz: float,
) -> dict[str, Any]:
    from app.core.band_metrics import bandpass_edges_mhz, passband_mask

    parsed = parse_touchstone_s2p_string(s2p_text)
    f = parsed.freq_mhz
    s11_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s11), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s21), 1e-12))
    f_lo, f_hi = bandpass_edges_mhz(center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    pb = passband_mask(f, center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    if not np.any(pb):
        pb = np.ones_like(f, dtype=bool)
    pb_rl_db = float(-np.max(s11_db[pb]))
    mid_idx = int(np.argmin(np.abs(f - center_freq_mhz)))
    pb_il_mid_db = float(-s21_db[mid_idx])
    pb_il_worst_db = float(-np.min(s21_db[pb]))

    # 3dB bandwidth & center freq via contiguous super-threshold island selection
    f_mid, bw3, island_meta = _select_main_passband_3db(f, s21_db, center_freq_mhz, bandwidth_mhz)

    # Local finite transmission zero notches
    tz_lo = None
    tz_hi = None
    lo_cands = [
        (float(f[i]), float(s21_db[i]))
        for i in range(1, len(f) - 1)
        if f[i] < f_lo and s21_db[i] < s21_db[i - 1] and s21_db[i] < s21_db[i + 1]
    ]
    hi_cands = [
        (float(f[i]), float(s21_db[i]))
        for i in range(1, len(f) - 1)
        if f[i] > f_hi and s21_db[i] < s21_db[i - 1] and s21_db[i] < s21_db[i + 1]
    ]
    if lo_cands:
        tz_lo = list(min(lo_cands, key=lambda t: t[1]))
    if hi_cands:
        tz_hi = list(min(hi_cands, key=lambda t: t[1]))

    return {
        "freq_mhz": [round(float(v), 3) for v in f],
        "s11_db": [round(float(v), 2) for v in s11_db],
        "s21_db": [round(float(v), 2) for v in s21_db],
        "pb_rl_db": round(pb_rl_db, 2),
        "pb_il_mid_db": round(pb_il_mid_db, 2),
        "pb_il_worst_db": round(pb_il_worst_db, 2),
        "f_mid_mhz": round(f_mid, 2),
        "bw3_mhz": round(bw3, 2),
        "num_3db_islands": int(island_meta["num_islands"]),
        "tz_lo": tz_lo,
        "tz_hi": tz_hi,
    }


def _reconstruct_design_dict(
    x: np.ndarray,
    vars_plan: list[AsmVarSpec],
    order: int,
    half_symmetry: bool,
    base_rods: list[float],
    base_screws: list[float],
    base_iris_w: list[float],
    base_iris_screws: list[float],
    base_taps: tuple[float, float],
    base_cross_pens: dict[tuple[int, int], float],
    base_cross_w: dict[tuple[int, int], float],
    tuning_screw_diameters: list[float] | None = None,
    iris_screw_diameters: list[float] | None = None,
    channel_mode: str = "iris_septum",
    base_post_spacings: list[float] | None = None,
    out_tap_inverted: bool = False,
    cavity_height_mm: float = 0.0,
) -> dict[str, Any]:
    rods = list(base_rods)
    screws = list(base_screws)
    iw = list(base_iris_w)
    pitches = list(base_post_spacings) if base_post_spacings is not None else list(base_iris_w)
    isc = list(base_iris_screws)
    taps = [float(base_taps[0]), float(base_taps[1])]
    cpens = dict(base_cross_pens)
    cws = dict(base_cross_w)
    has_pitch_var = False

    for val, vs in zip(x, vars_plan, strict=True):
        v = round(float(val), 4)
        if vs.kind == "rod":
            i = vs.index[0]
            rods[i] = v
            if half_symmetry:
                rods[order - 1 - i] = v
        elif vs.kind == "screw":
            i = vs.index[0]
            screws[i] = v
            if half_symmetry:
                screws[order - 1 - i] = v
        elif vs.kind == "iris_screw":
            i = vs.index[0]
            isc[i] = v
            if half_symmetry:
                isc[order - 2 - i] = v
        elif vs.kind == "tap":
            side = vs.index[0]
            if side == 1 and out_tap_inverted and cavity_height_mm > 0.0:
                # Convert HFSS world-Z tap_h_out back to root-relative distance from ceiling post root
                taps[1] = round(max(0.05, float(cavity_height_mm) - v), 4)
            else:
                taps[side] = v
            if half_symmetry:
                taps[1] = taps[0]
        elif vs.kind == "pitch":
            has_pitch_var = True
            i = vs.index[0]
            pitches[i] = v
            if half_symmetry:
                pitches[order - 2 - i] = v
        elif vs.kind == "iris_w":
            i = vs.index[0]
            iw[i] = v
            if half_symmetry:
                iw[order - 2 - i] = v
        elif vs.kind == "cross_pen":
            lo, hi = vs.index
            cpens[(lo, hi)] = v
            if half_symmetry:
                cpens[(order - 1 - hi, order - 1 - lo)] = v
        elif vs.kind == "cross_w":
            lo, hi = vs.index
            cws[(lo, hi)] = v
            if half_symmetry:
                cws[(order - 1 - hi, order - 1 - lo)] = v

    out: dict[str, Any] = {
        "rod_lengths_mm": [round(v, 4) for v in rods],
        "screw_depths_mm": [round(v, 4) for v in screws],
        "iris_widths_mm": [round(v, 4) for v in iw],
        "iris_screw_depths_mm": [round(v, 4) for v in isc],
        "tap_heights_mm": [round(taps[0], 4), round(taps[1], 4)],
        "cross_probe_pens_mm": {f"{lo + 1}-{hi + 1}": round(v, 4) for (lo, hi), v in sorted(cpens.items())},
        "cross_widths_mm": {f"{lo + 1}-{hi + 1}": round(v, 4) for (lo, hi), v in sorted(cws.items())},
    }
    if channel_mode == "open_channel" or has_pitch_var:
        out["channel_mode"] = "open_channel"
        out["post_spacings_mm"] = [round(v, 4) for v in pitches]
    if tuning_screw_diameters is not None:
        out["tuning_screw_diameters_mm"] = [round(float(v), 4) for v in tuning_screw_diameters]
    if iris_screw_diameters is not None:
        out["iris_screw_diameters_mm"] = [round(float(v), 4) for v in iris_screw_diameters]
    return out


def _load_and_group_adjoint_derivatives(
    solve_res: dict[str, Any],
    cur_vars_plan: Sequence[Any],
    target_freq_mhz: np.ndarray,
    *,
    job_dir: Path | None = None,
) -> list[dict[str, np.ndarray] | None] | None:
    """Load HFSS adjoint S-derivatives (JSON file or inline mock dict) and group paired symmetry vars."""
    payload: dict[str, Any] | None = None
    inline = solve_res.get("s_derivatives")
    if isinstance(inline, dict) and inline:
        payload = inline
    else:
        dpath_str = str(solve_res.get("derivatives_out") or "").strip()
        if dpath_str:
            dpath = Path(dpath_str)
            confined = True
            if job_dir is not None:
                try:
                    confined = dpath.resolve().parent == job_dir.resolve()
                except Exception:
                    confined = False
            if confined and dpath.is_file():
                try:
                    loaded = json.loads(dpath.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                except Exception:
                    payload = None
    if not payload:
        return None

    raw_vars = payload.get("vars") if isinstance(payload.get("vars"), dict) else payload
    if not isinstance(raw_vars, dict) or not raw_vars:
        return None

    f_tgt = np.asarray(target_freq_mhz, dtype=np.float64)
    if f_tgt.size < 5:
        return None
    raw_f = payload.get("freq_mhz")
    f_src = np.asarray(raw_f, dtype=np.float64) if raw_f is not None else None
    need_interp = False
    if f_src is not None:
        if f_src.size < 5:
            return None
        # Ensure ascending order for np.interp
        if f_src[-1] < f_src[0]:
            order_idx = np.argsort(f_src)
            f_src = f_src[order_idx]
        else:
            order_idx = None
        if f_src.size != f_tgt.size or float(np.max(np.abs(f_src - f_tgt))) > 1e-3:
            if float(f_src[0]) > float(f_tgt[0]) + 1.0 or float(f_src[-1]) < float(f_tgt[-1]) - 1.0:
                return None
            need_interp = True
    else:
        order_idx = None

    def _parse_complex_trace(entry: dict[str, Any], key: str) -> np.ndarray | None:
        arr: np.ndarray | None = None
        if key in entry and entry[key] is not None:
            arr = np.asarray(entry[key], dtype=np.complex128)
        elif f"{key}_re" in entry and f"{key}_im" in entry:
            re_a = np.asarray(entry[f"{key}_re"], dtype=np.float64)
            im_a = np.asarray(entry[f"{key}_im"], dtype=np.float64)
            if re_a.size == im_a.size:
                arr = re_a + 1j * im_a
        if arr is None:
            return None
        if f_src is not None:
            if arr.size != f_src.size:
                return None
            if order_idx is not None:
                arr = arr[order_idx]
            if need_interp:
                arr = np.interp(f_tgt, f_src, arr.real) + 1j * np.interp(f_tgt, f_src, arr.imag)
        elif arr.size != f_tgt.size:
            return None
        return arr

    grouped: list[dict[str, np.ndarray] | None] = []
    any_valid = False
    for vs in cur_vars_plan:
        raw_hvars = getattr(vs, "hfss_vars", None)
        hvars = tuple(raw_hvars) if raw_hvars else (str(vs.name),)
        if not hvars or not all(isinstance(raw_vars.get(hv), dict) for hv in hvars):
            grouped.append(None)
            continue
        sum_11 = np.zeros(f_tgt.size, dtype=np.complex128)
        sum_21 = np.zeros(f_tgt.size, dtype=np.complex128)
        sum_22 = np.zeros(f_tgt.size, dtype=np.complex128)
        has_22 = True
        ok_col = True
        for hv in hvars:
            ent = raw_vars[hv]
            a11 = _parse_complex_trace(ent, "ds11")
            a21 = _parse_complex_trace(ent, "ds21")
            a22 = _parse_complex_trace(ent, "ds22")
            if a11 is None or a21 is None:
                ok_col = False
                break
            sum_11 += a11
            sum_21 += a21
            if a22 is not None:
                sum_22 += a22
            else:
                has_22 = False
        if not ok_col:
            grouped.append(None)
            continue
        col_dict: dict[str, np.ndarray] = {"ds11": sum_11, "ds21": sum_21}
        if has_22:
            col_dict["ds22"] = sum_22
        grouped.append(col_dict)
        any_valid = True
    return grouped if any_valid else None
