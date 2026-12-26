"""Self-contained, offline-printable HTML Engineering Design Review Report generator.

Generates an A4 print-ready HTML review package for ALL 10 RF filter families
(coaxial cavity, SIW, microstrip coupled-line / hairpin / open-loop / interdigital,
stepped-Z LPF, waveguide iris, dielectric resonator, helical) with:
  * Executive RF KPI summary cards
  * Inline SVG S11/S21 magnitude chart (with passband window & target RL line)
  * Inline SVG Group Delay (ns) chart
  * Full (N+2)x(N+2) coupling matrix table
  * Physical structure / material / substrate parameters
  * Pre-flight readiness checklist & engineering sign-off block
"""

from __future__ import annotations

import html
import math
import re
from datetime import UTC, datetime
from typing import Any

import numpy as np

from app.core.dr_bandstop_synth import simulate_bandstop_s_params
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix


def _sanitize_unloaded_q(raw_q: Any) -> float | list[float] | None:
    """Drop non-positive, non-finite, or null unloaded_q inputs before simulation."""
    if raw_q is None:
        return None
    if isinstance(raw_q, (int, float)):
        val = float(raw_q)
        return val if (math.isfinite(val) and val > 0.0) else None
    if isinstance(raw_q, list):
        valid = [float(x) for x in raw_q if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0.0]
        if not valid:
            return None
        if len(valid) == len(raw_q):
            return valid
        return float(np.mean(valid))
    return None

_FILTER_KIND_LABELS: dict[str, str] = {
    "coaxial_cavity": "同轴梳状腔体滤波器 (Coaxial Combline)",
    "siw_cavity": "基片集成波导腔体 (SIW Cavity)",
    "microstrip_coupled_line": "微带平行耦合线 (Microstrip Coupled-Line)",
    "microstrip_hairpin": "微带发夹线 (Microstrip Hairpin)",
    "microstrip_open_loop": "微带开环谐振器 (Microstrip Open-Loop)",
    "microstrip_interdigital": "微带交指滤波器 (Microstrip Interdigital)",
    "microstrip_stub_lc": "微带支节 LC 谐振滤波器 (Stub-Loaded LC BPF)",
    "microstrip_stepped_lpf": "微带高低阻抗阶跃低通 (Stepped-Z LPF)",
    "microstrip_radial_stub": "微带扇形支节电容低通 (Radial-Stub LPF)",
    "microstrip_spiral_lc": "微带环形电感半集总 LC 低通 (Loop-LC LPF)",
    "waveguide_iris": "矩形波导感性膜片 (Waveguide Iris)",
    "waveguide_circular": "圆波导直连膜片腔 (Circular Waveguide TE111)",
    "bandstop_notch": "带阻 / 陷波滤波器 (Bandstop / Notch)",
    "dielectric_resonator": "介质谐振腔 (Dielectric Resonator)",
    "diplexer_manifold": "星形结双工器 (3-Port Manifold Diplexer)",
    "helical": "螺旋腔体滤波器 (Helical Cavity)",
}


def _safe_slug(raw: str, fallback: str = "rf_design_review") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_-")
    return cleaned[:64] if cleaned else fallback


def _compute_rf_kpis(
    freq_mhz: list[float],
    s11_db: list[float],
    s21_db: list[float],
    group_delay_ns: list[float],
    center_freq_mhz: float,
    bandwidth_mhz: float,
    filter_type: str,
) -> dict[str, Any]:
    if (
        len(freq_mhz) == 0
        or len(s11_db) != len(freq_mhz)
        or len(s21_db) != len(freq_mhz)
    ):
        pb_lo = 0.0 if filter_type == "lowpass" else max(0.0, center_freq_mhz - 0.5 * bandwidth_mhz)
        pb_hi = max(1.0, bandwidth_mhz) if filter_type == "lowpass" else center_freq_mhz + 0.5 * bandwidth_mhz
        fbw_pct = (100.0 * bandwidth_mhz / max(1e-6, center_freq_mhz)) if filter_type != "lowpass" else 0.0
        return {
            "pb_lo_mhz": round(pb_lo, 3),
            "pb_hi_mhz": round(pb_hi, 3),
            "fbw_pct": round(fbw_pct, 3),
            "passband_min_rl_db": 0.0,
            "passband_max_il_db": 0.0,
            "midband_il_db": 0.0,
            "bw_3db_mhz": round(float(bandwidth_mhz), 2),
            "gd_max_ns": 0.0,
            "gd_ripple_ns": 0.0,
        }

    f = np.asarray(freq_mhz, dtype=np.float64)
    s11 = np.asarray(s11_db, dtype=np.float64)
    s21 = np.asarray(s21_db, dtype=np.float64)
    gd = np.asarray(group_delay_ns, dtype=np.float64) if len(group_delay_ns) == len(freq_mhz) else np.zeros_like(f)

    if filter_type == "lowpass":
        pb_lo, pb_hi = 0.0, max(1.0, bandwidth_mhz)
        pb_mask = (f >= pb_lo) & (f <= pb_hi)
    elif filter_type == "bandstop":
        pb_lo = max(0.0, center_freq_mhz - 0.5 * bandwidth_mhz)
        pb_hi = center_freq_mhz + 0.5 * bandwidth_mhz
        # Bandstop passband lies OUTSIDE the stopband (+/- 1.5 * BW from f0)
        pb_mask = np.abs(f - center_freq_mhz) >= 1.5 * bandwidth_mhz
    else:
        from app.core.band_metrics import bandpass_edges_mhz, passband_mask

        pb_lo, pb_hi = bandpass_edges_mhz(center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
        pb_mask = passband_mask(f, center_freq_mhz, bandwidth_mhz, edge_omega=1.0)
    if not np.any(pb_mask):
        pb_mask = np.ones_like(f, dtype=bool)

    pb_s11 = s11[pb_mask]
    pb_s21 = s21[pb_mask]
    pb_gd = gd[pb_mask]

    worst_rl_db = float(-np.max(pb_s11)) if pb_s11.size else 0.0
    max_il_db = float(-np.min(pb_s21)) if pb_s21.size else 0.0
    if filter_type == "bandstop":
        mid_il_db = float(-np.min(s21)) if s21.size else 0.0
    else:
        mid_idx = int(np.argmin(np.abs(f - (0.5 * pb_hi if filter_type == "lowpass" else center_freq_mhz))))
        mid_il_db = float(-s21[mid_idx]) if s21.size else 0.0

    finite_gd = pb_gd[np.isfinite(pb_gd)]
    gd_max_ns = float(np.max(finite_gd)) if finite_gd.size else 0.0
    gd_min_ns = float(np.min(finite_gd)) if finite_gd.size else 0.0
    gd_ripple_ns = max(0.0, gd_max_ns - gd_min_ns)

    # 3 dB bandwidth estimate (passband peak - 3 dB, or stopband <= -3 dB for bandstop)
    if filter_type == "bandstop":
        rej_3db = f[s21 <= -3.0]
        bw_3db_mhz = float(rej_3db[-1] - rej_3db[0]) if rej_3db.size >= 2 else float(bandwidth_mhz)
    else:
        peak_s21 = float(np.max(pb_s21)) if pb_s21.size else 0.0
        above_3db = f[s21 >= (peak_s21 - 3.0)]
        bw_3db_mhz = float(above_3db[-1] - above_3db[0]) if above_3db.size >= 2 else float(bandwidth_mhz)
    fbw_pct = (100.0 * bandwidth_mhz / max(1e-6, center_freq_mhz)) if filter_type != "lowpass" else 0.0

    return {
        "pb_lo_mhz": round(pb_lo, 3),
        "pb_hi_mhz": round(pb_hi, 3),
        "fbw_pct": round(fbw_pct, 3),
        "passband_min_rl_db": round(worst_rl_db, 2),
        "passband_max_il_db": round(max_il_db, 3),
        "midband_il_db": round(mid_il_db, 3),
        "bw_3db_mhz": round(bw_3db_mhz, 2),
        "gd_max_ns": round(gd_max_ns, 3),
        "gd_ripple_ns": round(gd_ripple_ns, 3),
    }


def _render_svg_sparam(
    freq_mhz: list[float],
    s11_db: list[float],
    s21_db: list[float],
    *,
    pb_lo_mhz: float,
    pb_hi_mhz: float,
    target_rl_db: float,
) -> str:
    if len(freq_mhz) < 2 or len(s11_db) != len(freq_mhz) or len(s21_db) != len(freq_mhz):
        return "<p class='muted'>暂无 S 参数曲线数据。</p>"
    pts = [
        (float(f), float(a), float(b))
        for f, a, b in zip(freq_mhz, s11_db, s21_db, strict=True)
        if math.isfinite(float(f)) and math.isfinite(float(a)) and math.isfinite(float(b))
    ]
    if len(pts) < 2:
        return "<p class='muted'>S 参数包含非有限数值，已跳过绘图。</p>"

    w, h = 720, 230
    pl, pr, pt, pb = 50, 18, 18, 30
    pw, ph = w - pl - pr, h - pt - pb
    f_vals = [p[0] for p in pts]
    f_min, f_max = min(f_vals), max(f_vals)
    f_span = max(1e-6, f_max - f_min)
    y_min, y_max = -70.0, 2.0

    def _x(fv: float) -> float:
        return pl + ((fv - f_min) / f_span) * pw

    def _y(db: float) -> float:
        clamped = max(y_min, min(y_max, db))
        return pt + ((y_max - clamped) / (y_max - y_min)) * ph

    step = max(1, len(pts) // 280)
    idx_list = list(range(0, len(pts), step))
    if idx_list[-1] != len(pts) - 1:
        idx_list.append(len(pts) - 1)
    p11 = " ".join(f"{_x(pts[i][0]):.1f},{_y(pts[i][1]):.1f}" for i in idx_list)
    p21 = " ".join(f"{_x(pts[i][0]):.1f},{_y(pts[i][2]):.1f}" for i in idx_list)

    # Shaded passband window
    bx0 = max(pl, min(w - pr, _x(pb_lo_mhz)))
    bx1 = max(pl, min(w - pr, _x(pb_hi_mhz)))
    pb_rect = (
        f'<rect x="{bx0:.1f}" y="{pt}" width="{max(0.0, bx1 - bx0):.1f}" height="{ph}" '
        f'fill="#dbeafe" fill-opacity="0.45"/>'
        if bx1 > bx0
        else ""
    )
    rl_y = _y(-abs(target_rl_db))
    rl_line = (
        f'<line x1="{pl}" y1="{rl_y:.1f}" x2="{w - pr}" y2="{rl_y:.1f}" '
        f'stroke="#f97316" stroke-width="1" stroke-dasharray="5,4" opacity="0.8"/>'
        f'<text x="{pl + 6}" y="{rl_y - 3:.1f}" font-size="9.5" fill="#c2410c">'
        f'Target RL -{abs(target_rl_db):.1f} dB</text>'
    )

    grid: list[str] = []
    for tick in (0, -10, -20, -30, -40, -50, -60, -70):
        yy = _y(float(tick))
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{pl - 6}" y="{yy + 3:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{tick}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" class="chart-svg">'
        + pb_rect
        + "".join(grid)
        + rl_line
        + f'<polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{p21}"/>'
        + f'<polyline fill="none" stroke="#ea580c" stroke-width="1.7" points="{p11}"/>'
        + f'<text x="{pl}" y="{h - 8}" font-size="10" fill="#475569">{f_min:.1f} MHz</text>'
        + f'<text x="{pl + pw / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="#475569">Frequency (MHz)</text>'
        + f'<text x="{w - pr}" y="{h - 8}" text-anchor="end" font-size="10" fill="#475569">{f_max:.1f} MHz</text>'
        + f'<text x="{w - pr - 4}" y="{pt + 12}" text-anchor="end" font-size="10" font-weight="600" fill="#1d4ed8">S21 (蓝) / S11 (橙)</text>'
        + "</svg>"
    )


def _render_svg_group_delay(
    freq_mhz: list[float],
    group_delay_ns: list[float],
    *,
    pb_lo_mhz: float,
    pb_hi_mhz: float,
) -> str:
    if len(freq_mhz) < 2 or len(group_delay_ns) != len(freq_mhz):
        return "<p class='muted'>暂无群时延曲线数据。</p>"
    pts = [
        (float(f), float(g))
        for f, g in zip(freq_mhz, group_delay_ns, strict=True)
        if math.isfinite(float(f)) and math.isfinite(float(g))
    ]
    if len(pts) < 2:
        return "<p class='muted'>群时延数据不足。</p>"

    w, h = 720, 175
    pl, pr, pt, pb = 50, 18, 16, 28
    pw, ph = w - pl - pr, h - pt - pb
    f_vals = [p[0] for p in pts]
    f_min, f_max = min(f_vals), max(f_vals)
    f_span = max(1e-6, f_max - f_min)
    g_vals = [p[1] for p in pts]
    g_min = min(0.0, min(g_vals))
    g_max = max(g_min + 0.5, max(g_vals) * 1.08)

    def _x(fv: float) -> float:
        return pl + ((fv - f_min) / f_span) * pw

    def _y(gv: float) -> float:
        return pt + ((g_max - gv) / max(1e-9, g_max - g_min)) * ph

    step = max(1, len(pts) // 260)
    idx_list = list(range(0, len(pts), step))
    if idx_list[-1] != len(pts) - 1:
        idx_list.append(len(pts) - 1)
    poly = " ".join(f"{_x(pts[i][0]):.1f},{_y(pts[i][1]):.1f}" for i in idx_list)

    bx0 = max(pl, min(w - pr, _x(pb_lo_mhz)))
    bx1 = max(pl, min(w - pr, _x(pb_hi_mhz)))
    pb_rect = (
        f'<rect x="{bx0:.1f}" y="{pt}" width="{max(0.0, bx1 - bx0):.1f}" height="{ph}" '
        f'fill="#dcfce7" fill-opacity="0.45"/>'
        if bx1 > bx0
        else ""
    )

    grid: list[str] = []
    for k in range(5):
        val = g_min + (g_max - g_min) * k / 4.0
        yy = _y(val)
        grid.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{pl - 6}" y="{yy + 3:.1f}" text-anchor="end" font-size="9.5" fill="#64748b">{val:.1f}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" class="chart-svg">'
        + pb_rect
        + "".join(grid)
        + f'<polyline fill="none" stroke="#059669" stroke-width="1.9" points="{poly}"/>'
        + f'<text x="{pl}" y="{h - 7}" font-size="10" fill="#475569">{f_min:.1f} MHz</text>'
        + f'<text x="{w - pr}" y="{h - 7}" text-anchor="end" font-size="10" fill="#475569">{f_max:.1f} MHz</text>'
        + f'<text x="{w - pr - 4}" y="{pt + 12}" text-anchor="end" font-size="10" font-weight="600" fill="#059669">Group Delay τg (ns)</text>'
        + "</svg>"
    )


def build_design_review_report(
    *,
    project_name: str,
    filter_kind: str,
    spec: dict[str, Any],
    matrix: list[list[float]] | None = None,
    freq_mhz: list[float] | None = None,
    s11_db: list[float] | None = None,
    s21_db: list[float] | None = None,
    group_delay_ns: list[float] | None = None,
    readiness_checks: list[dict[str, Any]] | None = None,
    geometry_summary: dict[str, Any] | None = None,
    pcb_blueprint_svg: str | None = None,
    geometry_payload: dict[str, Any] | None = None,
    reliability_summary: dict[str, Any] | None = None,
    bench_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standalone, offline-printable HTML Engineering Design Review Report."""
    esc = html.escape
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    from app.core.planar_synth import PLANAR_LPF_KINDS

    is_planar_lpf = filter_kind in PLANAR_LPF_KINDS
    is_bandstop = filter_kind == "bandstop_notch" or str(spec.get("filter_type") or "").lower() == "bandstop"
    filter_type = (
        "lowpass"
        if is_planar_lpf
        else ("bandstop" if is_bandstop else str(spec.get("filter_type") or "bandpass").lower())
    )
    center_freq_mhz = float(spec.get("center_freq_mhz") or 2400.0)
    bandwidth_mhz = float(spec.get("bandwidth_mhz") or 100.0)
    lpf_cutoff_mhz = float(
        (geometry_payload.get("center_freq_mhz") if isinstance(geometry_payload, dict) else None)
        or spec.get("center_freq_mhz")
        or spec.get("bandwidth_mhz")
        or 2400.0
    )
    kpi_bw_mhz = lpf_cutoff_mhz if is_planar_lpf else bandwidth_mhz
    target_rl_db = float(spec.get("return_loss_db") or 20.0)
    for fname, val in (
        ("center_freq_mhz", center_freq_mhz),
        ("bandwidth_mhz", bandwidth_mhz),
        ("return_loss_db", target_rl_db),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"spec.{fname} must be a finite positive number (got {val}).")
    order = int(
        (geometry_payload.get("order") if is_planar_lpf and isinstance(geometry_payload, dict) else None)
        or spec.get("order")
        or (max(1, len(matrix) - 2) if (matrix and not is_planar_lpf) else 5 if is_planar_lpf else 4)
    )
    topology = "lpf_abcd" if is_planar_lpf else str(spec.get("topology") or "folded")
    unloaded_q = _sanitize_unloaded_q(spec.get("unloaded_q"))
    effective_matrix = None if is_planar_lpf else matrix

    # Backfill frequency response directly from planar LPF ABCD or coupling matrix
    f_arr = list(freq_mhz or [])
    s11_arr = list(s11_db or [])
    s21_arr = list(s21_db or [])
    gd_arr = list(group_delay_ns or [])
    if is_planar_lpf and len(f_arr) >= 2 and min(f_arr) > 0.45 * lpf_cutoff_mhz:
        # Discard stale Stage 1 BPF curve if caller forwarded it alongside a planar LPF
        f_arr, s11_arr, s21_arr, gd_arr = [], [], [], []
    if is_planar_lpf and (len(f_arr) < 2 or len(s11_arr) != len(f_arr) or len(s21_arr) != len(f_arr)):
        from app.services.release_pack import _synthesize_matrixless_planar_lpf_response

        lpf_resp = _synthesize_matrixless_planar_lpf_response(
            filter_kind=filter_kind,
            spec=spec,
            geometry_payload=geometry_payload,
        )
        if lpf_resp is not None:
            f_np = np.asarray(lpf_resp["freq_mhz"], dtype=np.float64)
            f_arr = f_np.tolist()
            s11_arr = np.asarray(lpf_resp["s11_db"], dtype=np.float64).tolist()
            s21_arr = np.asarray(lpf_resp["s21_db"], dtype=np.float64).tolist()
            s21_c = lpf_resp.get("s21")
            if s21_c is not None and f_np.size >= 3:
                ph = np.unwrap(np.angle(np.asarray(s21_c, dtype=np.complex128)))
                dph_dw = np.gradient(ph, 2.0 * math.pi * f_np * 1e6)
                gd_arr = np.clip(-dph_dw * 1e9, 0.0, 1e4).tolist()
    elif is_bandstop and (
        len(f_arr) < 2 or len(s11_arr) != len(f_arr) or len(s21_arr) != len(f_arr)
    ):
        qu_bs = (
            float(np.mean(unloaded_q))
            if isinstance(unloaded_q, list)
            else (float(unloaded_q) if isinstance(unloaded_q, (int, float)) and unloaded_q >= 20.0 else 1500.0)
        )
        cm_bs = (
            CouplingMatrix.from_array(np.asarray(effective_matrix, dtype=np.float64), topology)
            if effective_matrix is not None
            else None
        )
        bs_sim = simulate_bandstop_s_params(
            order=cm_bs.order if cm_bs is not None else order,
            center_freq_mhz=center_freq_mhz,
            stopband_bw_mhz=bandwidth_mhz,
            passband_rl_db=target_rl_db,
            unloaded_q=max(20.0, qu_bs),
            num_points=401,
            cm=cm_bs,
        )
        f_arr = bs_sim["freq_mhz"].tolist()
        s11_arr = bs_sim["s11_db"].tolist()
        s21_arr = bs_sim["s21_db"].tolist()
        gd_arr = bs_sim["group_delay_ns"].tolist()
    elif filter_kind == "diplexer_manifold" and (
        len(f_arr) < 2 or len(s11_arr) != len(f_arr) or len(s21_arr) != len(f_arr)
    ):
        from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer

        gp = geometry_payload if isinstance(geometry_payload, dict) else {}
        ch1_spec = DiplexerChannelSpec(
            order=int(gp.get("low_order") or gp.get("ch1_order") or order or 4),
            center_freq_mhz=float(gp.get("low_freq_mhz") or gp.get("ch1_center_freq_mhz") or center_freq_mhz or 1950.0),
            bandwidth_mhz=float(gp.get("low_bw_mhz") or gp.get("ch1_bandwidth_mhz") or bandwidth_mhz or 60.0),
            return_loss_db=float(gp.get("low_return_loss_db") or gp.get("ch1_return_loss_db") or target_rl_db or 20.0),
        )
        ch2_spec = DiplexerChannelSpec(
            order=int(gp.get("high_order") or gp.get("ch2_order") or order or 4),
            center_freq_mhz=float(
                gp.get("high_freq_mhz")
                or gp.get("ch2_center_freq_mhz")
                or (ch1_spec.center_freq_mhz + max(150.0, 2.5 * ch1_spec.bandwidth_mhz))
            ),
            bandwidth_mhz=float(gp.get("high_bw_mhz") or gp.get("ch2_bandwidth_mhz") or ch1_spec.bandwidth_mhz),
            return_loss_db=float(gp.get("high_return_loss_db") or gp.get("ch2_return_loss_db") or ch1_spec.return_loss_db),
        )
        dip = synthesize_diplexer(ch1_spec, ch2_spec, optimize_junction=True, num_points=301)
        f_arr = dip.response.freq_mhz.tolist()
        s11_arr = dip.response.s11_db.tolist()
        # Show dominant forward transmission envelope max(S21, S31) in 2-curve summary chart
        s21_arr = np.maximum(dip.response.s21_db, dip.response.s31_db).tolist()
        if dip.response.freq_mhz.size >= 3:
            ph_lo = np.unwrap(np.angle(dip.response.s21))
            gd_arr = np.clip(-np.gradient(ph_lo, 2.0 * math.pi * dip.response.freq_mhz * 1e6) * 1e9, 0.0, 1e4).tolist()
        center_freq_mhz = ch1_spec.center_freq_mhz
        kpi_bw_mhz = ch1_spec.bandwidth_mhz
    elif effective_matrix is not None and (
        len(f_arr) < 2 or len(s11_arr) != len(f_arr) or len(s21_arr) != len(f_arr)
    ):
        cm = CouplingMatrix.from_array(np.asarray(effective_matrix, dtype=np.float64), topology)
        sim = simulate_coupling_matrix(
            cm,
            center_freq_mhz=center_freq_mhz,
            bandwidth_mhz=bandwidth_mhz,
            num_points=401,
            span_factor=3.5,
            unloaded_q=unloaded_q,
            filter_type="lowpass" if filter_type == "lowpass" else "bandpass",
        )
        f_arr = sim.freq_mhz.tolist()
        s11_arr = sim.s11_db.tolist()
        s21_arr = sim.s21_db.tolist()
        gd_arr = sim.group_delay_ns.tolist()

    kpis = _compute_rf_kpis(
        f_arr,
        s11_arr,
        s21_arr,
        gd_arr,
        center_freq_mhz=center_freq_mhz,
        bandwidth_mhz=kpi_bw_mhz,
        filter_type=filter_type,
    )
    svg_sparam = _render_svg_sparam(
        f_arr,
        s11_arr,
        s21_arr,
        pb_lo_mhz=kpis["pb_lo_mhz"],
        pb_hi_mhz=kpis["pb_hi_mhz"],
        target_rl_db=target_rl_db,
    )
    svg_gd = _render_svg_group_delay(
        f_arr,
        gd_arr,
        pb_lo_mhz=kpis["pb_lo_mhz"],
        pb_hi_mhz=kpis["pb_hi_mhz"],
    )

    # Coupling matrix HTML table
    matrix_section = ""
    if effective_matrix:
        n_dim = len(effective_matrix)
        labels = ["S"] + [str(i) for i in range(1, max(1, n_dim - 1))] + ["L"]
        header_cells = "<th>Node</th>" + "".join(f"<th>{esc(lbl)}</th>" for lbl in labels[:n_dim])
        body_rows: list[str] = []
        for r_idx, row in enumerate(effective_matrix):
            lbl = labels[r_idx] if r_idx < len(labels) else str(r_idx)
            tds: list[str] = [f"<th>{esc(lbl)}</th>"]
            for c_idx, val in enumerate(row):
                fv = float(val)
                cls = ""
                if abs(fv) > 1e-4:
                    cls = "nz-diag" if r_idx == c_idx else "nz-cpl"
                tds.append(f"<td class='{cls}'>{fv:+.4f}</td>")
            body_rows.append("<tr>" + "".join(tds) + "</tr>")
        matrix_section = (
            "<section class='card avoid-break'>"
            "<h2>3. 归一化耦合矩阵 M (N+2 × N+2)</h2>"
            "<div class='table-wrap'><table class='mat-tbl'>"
            f"<thead><tr>{header_cells}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table></div></section>"
        )

    # Geometry / material summary rows
    geom_rows = ""
    if geometry_summary:
        items = [(k, v) for k, v in geometry_summary.items() if v is not None and str(v) != ""]
        if items:
            geom_rows = (
                "<section class='card avoid-break'>"
                "<h2>4. 物理结构与材料参数摘要</h2>"
                "<table class='kv-tbl'><tbody>"
                + "".join(
                    f"<tr><th>{esc(str(k))}</th><td class='mono'>{esc(str(v))}</td></tr>"
                    for k, v in items
                )
                + "</tbody></table></section>"
            )

    # Readiness checks
    checks = list(readiness_checks or [])
    check_section = ""
    if checks:
        chk_rows = "".join(
            f"<tr><td>{esc(str(c.get('label', '')))}</td>"
            f"<td><span class='badge {'ok' if c.get('ok') else 'warn'}'>{'PASS' if c.get('ok') else 'CHECK'}</span></td>"
            f"<td class='mono'>{esc(str(c.get('detail', '')))}</td></tr>"
            for c in checks
        )
        check_section = (
            "<section class='card avoid-break'>"
            "<h2>5. 交付前工程预检清单</h2>"
            "<table class='std-tbl'><thead><tr><th>检查项</th><th>状态</th><th>实测 / 明细</th></tr></thead>"
            f"<tbody>{chk_rows}</tbody></table></section>"
        )

    rel_bench_section = ""
    for sec_title, sec_dict in (
        ("6. 可靠性与环境裕量评估 (Stage 5)", reliability_summary),
        ("7. 实测调谐 / CME / CAT 闭环记录 (Stage 4)", bench_summary),
    ):
        if isinstance(sec_dict, dict) and sec_dict:
            rows_rb = "".join(
                f"<tr><th>{esc(str(k))}</th><td class='mono'>{esc(str(v))}</td></tr>"
                for k, v in sec_dict.items()
                if v is not None and str(v) != ""
            )
            if rows_rb:
                rel_bench_section += (
                    f"<section class='card avoid-break'><h2>{esc(sec_title)}</h2>"
                    f"<table class='kv-tbl'><tbody>{rows_rb}</tbody></table></section>"
                )

    family_label = _FILTER_KIND_LABELS.get(filter_kind, filter_kind)
    qu_label = str(unloaded_q) if unloaded_q is not None else "无损 (∞)"
    rl_pass = kpis["passband_min_rl_db"] >= target_rl_db - 0.15

    report_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{esc(project_name)} — RF 滤波器工程评审报告</title>
<style>
  :root {{
    --ink: #0f172a; --muted: #475569; --line: #cbd5e1; --bg: #f8fafc;
    --card: #ffffff; --blue: #1d4ed8; --ok: #15803d; --warn: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    font-size: 13px; line-height: 1.5;
  }}
  .page {{ max-width: 960px; margin: 0 auto; }}
  header {{
    background: #0f172a; color: #f8fafc; padding: 20px 24px; border-radius: 10px;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
    margin-bottom: 18px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 20px; letter-spacing: 0.2px; }}
  header .sub {{ color: #cbd5e1; font-size: 12px; }}
  .print-btn {{
    background: #2563eb; color: #fff; border: 0; padding: 8px 14px; border-radius: 6px;
    cursor: pointer; font-size: 12px; font-weight: 600;
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px;
    margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px;
  }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); }}
  .kpi .val {{ font-size: 18px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; margin-top: 2px; }}
  .kpi .val.ok {{ color: var(--ok); }}
  .kpi .val.warn {{ color: var(--warn); }}
  .card {{
    background: var(--card); border: 1px solid var(--line); border-radius: 8px;
    padding: 16px 18px; margin-bottom: 16px;
  }}
  h2 {{ margin: 0 0 10px; font-size: 14px; color: #1e293b; border-left: 3px solid var(--blue); padding-left: 8px; }}
  .chart-svg {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; display: block; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  .std-tbl th, .std-tbl td, .kv-tbl th, .kv-tbl td {{
    border: 1px solid #e2e8f0; padding: 6px 10px; text-align: left;
  }}
  .std-tbl th, .kv-tbl th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .kv-tbl th {{ width: 28%; }}
  .mat-tbl th, .mat-tbl td {{
    border: 1px solid #e2e8f0; padding: 4px 6px; text-align: right;
    font-family: ui-monospace, Consolas, monospace; font-size: 11px;
  }}
  .mat-tbl th {{ background: #f1f5f9; text-align: center; }}
  .mat-tbl td.nz-cpl {{ background: #eff6ff; color: #1d4ed8; font-weight: 600; }}
  .mat-tbl td.nz-diag {{ background: #fef3c7; color: #92400e; font-weight: 600; }}
  .mono {{ font-family: ui-monospace, Consolas, monospace; }}
  .muted {{ color: var(--muted); }}
  .badge {{
    display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 10.5px; font-weight: 700;
  }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .signoff {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 8px;
  }}
  .sign-box {{
    border: 1px dashed var(--line); border-radius: 6px; padding: 10px; min-height: 68px;
    font-size: 11px; color: var(--muted);
  }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .print-btn {{ display: none; }}
    header {{ border-radius: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .card {{ box-shadow: none; }}
    .avoid-break {{ page-break-inside: avoid; break-inside: avoid; }}
  }}
</style>
</head>
<body>
<div class="page">
  <header>
    <div>
      <h1>{esc(project_name)} — RF 滤波器工程评审报告</h1>
      <div class="sub">
        结构族：{esc(family_label)} · 阶数 N={order} · 拓扑 {esc(topology.upper())} · 生成时间 {esc(generated_at)}
      </div>
    </div>
    <button class="print-btn" onclick="window.print()">打印 / 另存 PDF</button>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">{'截止频率 fc' if filter_type == 'lowpass' else '中心频率 f₀ / 带宽 BW'}</div>
      <div class="val">{f'{kpi_bw_mhz:.1f} MHz' if filter_type == 'lowpass' else f'{center_freq_mhz:.1f} / {bandwidth_mhz:.1f} MHz'}</div>
    </div>
    <div class="kpi">
      <div class="lbl">通带最差回损 RL (目标 {target_rl_db:.1f} dB)</div>
      <div class="val {'ok' if rl_pass else 'warn'}">{kpis['passband_min_rl_db']:.2f} dB</div>
    </div>
    <div class="kpi">
      <div class="lbl">带中插损 / 通带最大插损</div>
      <div class="val">{kpis['midband_il_db']:.2f} / {kpis['passband_max_il_db']:.2f} dB</div>
    </div>
    <div class="kpi">
      <div class="lbl">最大群时延 / 通带时延波动</div>
      <div class="val">{kpis['gd_max_ns']:.2f} / {kpis['gd_ripple_ns']:.2f} ns</div>
    </div>
  </div>

  <section class="card avoid-break">
    <h2>1. 滤波器电气指标总览</h2>
    <table class="kv-tbl">
      <tbody>
        <tr><th>滤波器类型 / 原型</th><td>{esc(filter_type.upper())} / {esc(str(spec.get('prototype') or 'generalized_chebyshev'))}</td></tr>
        <tr><th>通带窗口 [f_lo, f_hi]</th><td class="mono">{kpis['pb_lo_mhz']:.2f} ~ {kpis['pb_hi_mhz']:.2f} MHz (FBW {kpis['fbw_pct']:.2f}%)</td></tr>
        <tr><th>3 dB 带宽 / 空载品质因数 Qu</th><td class="mono">{kpis['bw_3db_mhz']:.2f} MHz / {esc(qu_label)}</td></tr>
        <tr><th>阶数 N / 耦合拓扑</th><td class="mono">N = {order} / {esc(topology.upper())}</td></tr>
      </tbody>
    </table>
  </section>

  <section class="card avoid-break">
    <h2>2. 频域传输与反射响应 (S11 / S21) 及群时延 (τg)</h2>
    {svg_sparam}
    <div style="height:10px"></div>
    {svg_gd}
  </section>

  {matrix_section}
  {geom_rows}
  {f'<section class="card avoid-break"><h2>平面制板 2D 工程蓝图 (1:1 Metric)</h2><div style="overflow:hidden;border-radius:6px">{pcb_blueprint_svg}</div></section>' if pcb_blueprint_svg else ''}
  {check_section}
  {rel_bench_section}

  <section class="card avoid-break">
    <h2>工程评审签核 (Sign-Off)</h2>
    <div class="signoff">
      <div class="sign-box">RF 综合设计：<br/><br/>日期：</div>
      <div class="sign-box">EM 仿真复核：<br/><br/>日期：</div>
      <div class="sign-box">结构 / 工艺评审：<br/><br/>日期：</div>
      <div class="sign-box">质量 / 交付批准：<br/><br/>日期：</div>
    </div>
  </section>
</div>
</body>
</html>
"""

    slug = _safe_slug(project_name, fallback=f"{filter_kind}_N{order}")
    return {
        "filename": f"{slug}_design_review.html",
        "html": report_html,
        "kpis": kpis,
        "generated_at": generated_at,
    }
