"""Unified One-Click Release Pack (.zip) & Formal HTML Engineering Sign-Off Report Generator (Wave A1).

Assembles a production-ready, self-verifying archive containing:
  * ``01_Design_Report.html`` — self-contained formal sign-off report with SVG S11/S21 response,
    coupling matrix summary, family-specific DFM/process checklist, and KPIs
  * ``02_CAD_STEP_DXF/``     — ISO 10303-21 ``.step`` + AutoCAD R12 ``.dxf`` (for ALL 10 filter kinds)
  * ``03_PCB_Gerber_Excellon/`` — Gerber RS-274X + Excellon drill files (for PCB/SIW kinds)
  * ``04_BOM_CNC_CSV/``      — Coaxial CNC BOM + CSV OR PCB/SIW BOM + spec_summary.json
  * ``05_Touchstone/``       — Standard ``.s2p`` (or ``.s3p`` for diplexer)
  * ``manifest.json``        — SHA-256 checksums, filter family, timestamp, and file inventory
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import math
import re
import zipfile
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.core.dr_bandstop_synth import simulate_bandstop_s_params
from app.core.matrix import CouplingMatrix
from app.core.planar_synth import PLANAR_LPF_KINDS, synthesize_microstrip_filter
from app.core.response import simulate_coupling_matrix
from app.services.touchstone import (
    export_raw_s2p_string,
    export_touchstone_s2p_string,
    export_touchstone_s3p_string,
)

from app.runtime_paths import ensure_bundle_root_on_sys_path

_PROJECT_ROOT = ensure_bundle_root_on_sys_path()

_PLANAR_SIW_KINDS = frozenset(
    {
        "siw_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    }
)


_CORE_GEOM_KINDS = frozenset(
    {
        "coaxial_cavity",
        "siw_cavity",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "waveguide_iris",
        "waveguide_circular",
        "bandstop_notch",
        "dielectric_resonator",
        "diplexer_manifold",
    }
)


def _is_planar_pcb_model_safe(model: Any) -> bool:
    """Check whether a built 3D model is a planar PCB/SIW stackup (including microstrip_stub bandstop)."""
    try:
        from bridge_em import gerber_export

        fn = getattr(gerber_export, "is_planar_pcb_model", None)
        if callable(fn):
            return bool(fn(model))
    except Exception:  # noqa: BLE001
        pass
    kind = str(getattr(model, "filter_kind", ""))
    if kind in _PLANAR_SIW_KINDS:
        return True
    if kind == "bandstop_notch":
        return any(getattr(p, "role", "") == "substrate" for p in getattr(model, "parts", ()))
    return False


def _ascii_slug(raw: str, fallback: str = "rf_filter") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_-")
    return cleaned[:64] if cleaned else fallback


def _resolve_release_geometry_payload(
    *,
    filter_kind: str,
    spec: dict[str, Any],
    matrix: list[list[float]] | None,
    geometry_payload: dict[str, Any],
) -> dict[str, Any]:
    """Resolve full canonical CAD payload preserving configured/converged dimensions across all 10 families."""
    pl: dict[str, Any] = {}
    # Unpack converged_payload (from HFSS/ASM writeback) first so explicit overrides still win
    conv = geometry_payload.get("converged_payload")
    if isinstance(conv, dict):
        pl.update(conv)
    for k, v in geometry_payload.items():
        if k == "converged_payload":
            continue
        if v is not None:
            pl[k] = v

    pl["filter_kind"] = filter_kind
    if "order" not in pl and spec.get("order"):
        pl["order"] = int(spec["order"])
    if "housing_material" not in pl and isinstance(pl.get("material"), str):
        pl["housing_material"] = pl["material"]

    # Map ASM final_design generic keys (resonator_lengths_mm / coupling_dims_mm / port_dims_mm / cross_pairs)
    # into canonical family-specific geometry keys before handing to Geometry3DRequest resolver.
    res_lens = pl.get("resonator_lengths_mm")
    cpl_dims = pl.get("coupling_dims_mm")
    port_dims = pl.get("port_dims_mm")
    explicit_open_loop_side = (
        isinstance(pl.get("open_loop_side_mm"), (int, float)) and float(pl["open_loop_side_mm"]) > 0.0
    )
    if filter_kind == "coaxial_cavity":
        if isinstance(res_lens, list) and "rod_lengths_mm" not in pl:
            pl["rod_lengths_mm"] = [float(x) for x in res_lens]
        if isinstance(cpl_dims, list):
            if pl.get("channel_mode") == "open_channel" and "post_spacings_mm" not in pl:
                pl["post_spacings_mm"] = [float(x) for x in cpl_dims]
            elif pl.get("channel_mode") != "open_channel" and "iris_widths_mm" not in pl:
                pl["iris_widths_mm"] = [float(x) for x in cpl_dims]
        if isinstance(port_dims, list) and len(port_dims) >= 2 and "tap_heights_mm" not in pl:
            pl["tap_heights_mm"] = [float(port_dims[0]), float(port_dims[1])]
        cross_pairs = pl.get("cross_pairs")
        cross_dims = pl.get("cross_dims_mm")
        if (
            "cross_iris" not in pl
            and isinstance(cross_pairs, list)
            and isinstance(cross_dims, list)
            and len(cross_pairs) > 0
            and len(cross_pairs) == len(cross_dims)
        ):
            pl["cross_iris"] = [
                [int(pair[0]) - 1, int(pair[1]) - 1, float(dim)]
                for pair, dim in zip(cross_pairs, cross_dims, strict=True)
                if isinstance(pair, (list, tuple)) and len(pair) == 2
            ]
    elif filter_kind in _PLANAR_SIW_KINDS and filter_kind != "siw_cavity":
        if isinstance(res_lens, list) and "strip_lengths_mm" not in pl:
            pl["strip_lengths_mm"] = [float(x) for x in res_lens]
        if isinstance(cpl_dims, list) and "gaps_mm" not in pl and filter_kind not in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"):
            pl["gaps_mm"] = [float(x) for x in cpl_dims]

    elif filter_kind == "waveguide_iris":
        if "band" in pl and "band_name" not in pl and isinstance(pl.get("band"), str):
            pl["band_name"] = pl["band"]
    elif filter_kind == "dielectric_resonator":
        if "er" in pl and "ceramic_er" not in pl:
            pl["ceramic_er"] = pl["er"]
        if "tan_d" in pl and "ceramic_tan_d" not in pl:
            pl["ceramic_tan_d"] = pl["tan_d"]
    elif filter_kind == "bandstop_notch":
        if "style" in pl and "implementation_style" not in pl:
            pl["implementation_style"] = pl["style"]

    # Strip non-positive unused optional feed floats before strict Geometry3DRequest validation
    for opt_pos_key in ("cpw_gap_mm", "probe_diameter_mm", "antipad_diameter_mm", "probe_inset_mm"):
        val = pl.get(opt_pos_key)
        if isinstance(val, (int, float)) and float(val) <= 0.0:
            pl.pop(opt_pos_key, None)

    if filter_kind not in _CORE_GEOM_KINDS:
        return pl

    # Route core 8 families through the exact canonical Geometry3DRequest + resolve_geometry_payload
    # so coaxial open_channel/hollow_post/cross_iris/materials, SIW apertures/slots, waveguide_iris,
    # and microstrip_stepped_lpf match /api/v1/em/geometry/export 1:1.
    from app.schemas import Geometry3DRequest
    from app.services.geometry_resolver import resolve_geometry_payload

    allowed = set(Geometry3DRequest.model_fields.keys())
    req_dict: dict[str, Any] = {k: v for k, v in pl.items() if k in allowed and v is not None}
    req_dict["filter_kind"] = filter_kind
    req_dict.setdefault("center_freq_mhz", float(spec.get("center_freq_mhz") or 2400.0))
    req_dict.setdefault("bandwidth_mhz", float(spec.get("bandwidth_mhz") or 100.0))
    if filter_kind in PLANAR_LPF_KINDS:
        req_dict.pop("matrix", None)
    elif matrix is not None and "matrix" not in req_dict:
        req_dict["matrix"] = matrix
    geom_req = Geometry3DRequest.model_validate(req_dict)
    resolved = resolve_geometry_payload(geom_req)
    # Preserve per-resonator converged strip_lengths_mm for microstrip_open_loop when open_loop_side_mm
    # was NOT explicitly supplied (so analytical pl_res.open_loop_side_mm cannot overwrite converged lengths).
    if (
        filter_kind == "microstrip_open_loop"
        and "strip_lengths_mm" in pl
        and not explicit_open_loop_side
    ):
        resolved.pop("open_loop_side_mm", None)
    return resolved


def _render_svg_s_plot(freq_mhz: list[float], s11_db: list[float], s21_db: list[float]) -> str:
    """Render a crisp inline SVG S11/S21 plot for the offline HTML sign-off report."""
    if len(freq_mhz) < 2 or len(s11_db) != len(freq_mhz) or len(s21_db) != len(freq_mhz):
        return "<p style='color:#64748b'>暂无频响曲线数据。</p>"
    pts = [
        (float(f), float(s11), float(s21))
        for f, s11, s21 in zip(freq_mhz, s11_db, s21_db, strict=True)
        if math.isfinite(float(f)) and math.isfinite(float(s11)) and math.isfinite(float(s21))
    ]
    if len(pts) < 2:
        return "<p style='color:#64748b'>频响曲线数据包含非有限值，已跳过绘制。</p>"
    w, h = 660, 210
    pl, pr, pt, pb = 48, 16, 16, 28
    pw, ph = w - pl - pr, h - pt - pb
    f_vals = [p[0] for p in pts]
    f_min, f_max = min(f_vals), max(f_vals)
    f_span = max(1e-6, f_max - f_min)
    y_min, y_max = -60.0, 2.0

    def _xy(f: float, db: float) -> str:
        x = pl + ((f - f_min) / f_span) * pw
        clamped = max(y_min, min(y_max, float(db)))
        y = pt + ((y_max - clamped) / (y_max - y_min)) * ph
        return f"{x:.1f},{y:.1f}"

    step = max(1, len(pts) // 240)
    idx_list = list(range(0, len(pts), step))
    if idx_list[-1] != len(pts) - 1:
        idx_list.append(len(pts) - 1)
    p11 = " ".join(_xy(pts[i][0], pts[i][1]) for i in idx_list)
    p21 = " ".join(_xy(pts[i][0], pts[i][2]) for i in idx_list)

    grid_lines: list[str] = []
    for db_tick in (0, -10, -20, -30, -40, -50, -60):
        y = pt + ((y_max - db_tick) / (y_max - y_min)) * ph
        grid_lines.append(
            f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{pl - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{db_tick}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:680px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px">'
        + "".join(grid_lines)
        + f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{p21}"/>'
        + f'<polyline fill="none" stroke="#ea580c" stroke-width="1.8" points="{p11}"/>'
        + f'<text x="{pl}" y="{h - 8}" font-size="10" fill="#475569">{f_min:.1f} MHz</text>'
        + f'<text x="{w - pr}" y="{h - 8}" text-anchor="end" font-size="10" fill="#475569">{f_max:.1f} MHz</text>'
        + f'<text x="{w - pr - 4}" y="{pt + 12}" text-anchor="end" font-size="10" fill="#2563eb">S21 (蓝) / S11 (橙)</text>'
        + "</svg>"
    )


def evaluate_release_gate(checklist: list[dict[str, Any]]) -> dict[str, Any]:
    """Classify checklist items into pass / failed / pending and derive the formal sign-off gate."""
    failed_checks: list[str] = []
    pending_checks: list[str] = []
    for idx, item in enumerate(checklist or []):
        if not isinstance(item, dict):
            pending_checks.append(f"check_{idx + 1}")
            continue
        label = str(
            item.get("label")
            or item.get("name")
            or item.get("id")
            or f"check_{idx + 1}"
        )
        status = str(item.get("status") or "").strip().lower()
        if status in {"fail", "failed", "error", "blocked", "prohibited"}:
            failed_checks.append(label)
            continue
        if status in {
            "pending",
            "warn",
            "warning",
            "todo",
            "skipped",
            "skip",
            "check",
            "unknown",
            "incomplete",
        }:
            pending_checks.append(label)
            continue
        if status in {"pass", "passed", "ok", "complete", "completed"}:
            continue
        ok_val = item.get("ok")
        if ok_val is True:
            continue
        if ok_val is False:
            failed_checks.append(label)
            continue
        pending_checks.append(label)
    return {
        "gate_ok": len(failed_checks) == 0 and len(pending_checks) == 0,
        "failed_checks": failed_checks,
        "pending_checks": pending_checks,
    }


def build_extended_family_bom(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Generate structured CNC/assembly BOM + CSV for DR, Coaxial Bandstop, and Diplexer filters."""
    kind = str(getattr(model, "filter_kind", payload.get("filter_kind") or "extended"))
    meta = dict(getattr(model, "metadata", {}) or {})
    bmin, bmax = getattr(model, "bounding_box_mm", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    sx = round(float(bmax[0] - bmin[0]), 3)
    sy = round(float(bmax[1] - bmin[1]), 3)
    sz = round(float(bmax[2] - bmin[2]), 3)
    mat_name = str(meta.get("housing_material") or payload.get("housing_material") or "aluminum_6061")
    rows: list[tuple[str, str, str, str]] = []
    csv_lines = ["part,parameter,value,notes"]

    if kind == "dielectric_resonator":
        title = f"介质谐振腔 (TE01δ) 加工与陶瓷装配清单 (N={getattr(model, 'order', payload.get('order', 4))})"
        puck_d = float(meta.get("puck_diameter_mm") or payload.get("puck_diameter_mm") or 0.0)
        puck_h = float(meta.get("puck_height_mm") or payload.get("puck_height_mm") or 0.0)
        sup_h = float(meta.get("support_height_mm") or payload.get("support_height_mm") or 0.0)
        sup_d = float(
            meta.get("support_diameter_mm")
            or payload.get("support_diameter_mm")
            or (0.55 * puck_d if puck_d > 0.0 else 0.0)
        )
        cav_span = float(
            meta.get("cavity_width_mm")
            or meta.get("cavity_diameter_mm")
            or payload.get("cavity_width_mm")
            or payload.get("cavity_diameter_mm")
            or 0.0
        )
        cav_h = float(meta.get("cavity_height_mm") or payload.get("cavity_height_mm") or 0.0)
        rows.extend(
            [
                ("陶瓷介质柱", "直径 D × 高度 H", f"{puck_d:.3f} × {puck_h:.3f} mm", f"εr={float(meta.get('ceramic_er') or payload.get('ceramic_er') or 36.0):.1f}"),
                ("低损耗支撑柱", "支撑高度 / 直径", f"{sup_h:.3f} / {sup_d:.3f} mm", "石英 / 氧化铝支撑"),
                ("金属屏蔽腔", "单腔宽 / 腔高", f"{cav_span:.3f} / {cav_h:.3f} mm", mat_name),
            ]
        )
    elif kind == "diplexer_manifold":
        title = "星形结双工器 (3-Port Manifold Diplexer) 机械加工清单"
        lo_n = int(meta.get("low_order") or payload.get("low_order") or meta.get("ch1_order") or payload.get("ch1_order") or 4)
        hi_n = int(meta.get("high_order") or payload.get("high_order") or meta.get("ch2_order") or payload.get("ch2_order") or 4)
        lo_f = float(meta.get("low_freq_mhz") or payload.get("low_freq_mhz") or meta.get("ch1_center_freq_mhz") or payload.get("ch1_center_freq_mhz") or 1950.0)
        hi_f = float(meta.get("high_freq_mhz") or payload.get("high_freq_mhz") or meta.get("ch2_center_freq_mhz") or payload.get("ch2_center_freq_mhz") or 2140.0)
        rows.extend(
            [
                ("通道 1 (Ch1)", "阶数 / 中心频点", f"N={lo_n} / {lo_f:.1f} MHz", "TX / 低频支路"),
                ("通道 2 (Ch2)", "阶数 / 中心频点", f"N={hi_n} / {hi_f:.1f} MHz", "RX / 高频支路"),
                ("公共星形结", "外壳材质 / 实体数", f"{mat_name} / {len(getattr(model, 'parts', ()))} parts", "3-Port ANT/Ch1/Ch2"),
            ]
        )
    else:
        title = f"同轴陷波 / 带阻腔体加工清单 (N={getattr(model, 'order', payload.get('order', 4))})"
        rows.extend(
            [
                ("主传输线", "特性阻抗 / 实现工艺", f"50 Ω / {str(meta.get('style') or payload.get('implementation_style') or 'coaxial_cavity_notch')}", mat_name),
                ("陷波支节腔", "腔数 / 实体数", f"N={getattr(model, 'order', payload.get('order', 4))} / {len(getattr(model, 'parts', ()))} parts", "λ/4 并联开/短路谐振腔"),
            ]
        )
    rows.append(("整机包络", "外形尺寸 X × Y × Z", f"{sx:.2f} × {sy:.2f} × {sz:.2f} mm", f"水密性={'PASS' if getattr(model, 'is_watertight', True) else 'CHECK'}"))
    md_lines = [
        f"# {title}",
        "",
        "| 部件 | 参数项 | 规格数值 | 备注 |",
        "|:---|:---|:---|:---|",
    ]
    for part_lbl, param_lbl, val_str, note_str in rows:
        md_lines.append(f"| {part_lbl} | {param_lbl} | {val_str} | {note_str} |")
        csv_lines.append(f'"{part_lbl}","{param_lbl}","{val_str}","{note_str}"')
    return {
        "filter_kind": kind,
        "housing_material": mat_name,
        "envelope_mm": [sx, sy, sz],
        "part_count": len(getattr(model, "parts", ())),
        "dfm_all_ok": bool(getattr(model, "is_watertight", True)),
        "markdown": "\n".join(md_lines) + "\n",
        "csv": "\n".join(csv_lines) + "\n",
    }


def _evaluate_post_resolved_pcb_dfm(
    model: Any,
    pl: dict[str, Any],
    spec: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Evaluate PCB/SIW DFM rules on the actual resolved 3D CAD payload.

    Returns ``(dfm_result, error_message)`` so DFM exceptions are explicitly surfaced
    and NEVER silently converted into a false ``PASS``.
    """
    from app.core.dfm_pcb import evaluate_microstrip_dfm_rules, evaluate_siw_dfm_rules

    meta = dict(getattr(model, "metadata", {}) or {})
    tier = str(pl.get("process_tier") or meta.get("process_tier") or "rf_precision_pcb")
    if tier not in ("standard_pcb", "rf_precision_pcb", "thin_film"):
        tier = "rf_precision_pcb"
    f0 = float(pl.get("center_freq_mhz") or spec.get("center_freq_mhz") or 2400.0)
    bw = float(pl.get("bandwidth_mhz") or spec.get("bandwidth_mhz") or 100.0)
    er = float(meta.get("substrate_er") or pl.get("substrate_er") or 3.55)
    sub_h = float(meta.get("substrate_height_mm") or pl.get("substrate_height_mm") or 0.508)
    kind = str(getattr(model, "filter_kind", pl.get("filter_kind") or ""))
    try:
        if kind == "siw_cavity":
            cavs = list(pl.get("siw_cavities") or ())
            cav_span = float(cavs[0][2]) if cavs and len(cavs[0]) >= 3 else float(meta.get("cavity_width_mm") or 8.0)
            iris_aps = [float(a[2]) for a in (pl.get("siw_iris_apertures") or ()) if len(a) >= 3 and float(a[2]) > 0.0]
            return (
                evaluate_siw_dfm_rules(
                    cavity_span_mm=cav_span,
                    via_diameter_mm=float(meta.get("via_diameter_mm") or pl.get("via_diameter_mm") or 0.30),
                    via_pitch_mm=float(meta.get("via_pitch_mm") or pl.get("via_pitch_mm") or 0.55),
                    substrate_height_mm=sub_h,
                    er=er,
                    center_freq_mhz=f0,
                    bandwidth_mhz=bw,
                    min_iris_window_mm=min(iris_aps) if iris_aps else None,
                    min_trace_or_slot_mm=float(pl.get("cpw_gap_mm") or pl.get("feed_width_mm") or 0.30),
                    process_tier=tier,  # type: ignore[arg-type]
                    min_gap_mm_override=pl.get("min_gap_mm"),
                ),
                None,
            )
        widths = [float(w) for w in (pl.get("strip_widths_mm") or meta.get("strip_widths_mm") or ()) if float(w) > 0.0]
        if not widths and meta.get("feed_width_mm"):
            widths = [float(meta["feed_width_mm"])]
        gaps = [float(g) for g in (pl.get("gaps_mm") or meta.get("gaps_mm") or ()) if float(g) > 0.0]
        vias = list(meta.get("via_hits_xy_d_mm") or ())
        gvia_d = min((float(v[2]) for v in vias if float(v[2]) > 0.0), default=None)
        return (
            evaluate_microstrip_dfm_rules(
                strip_widths_mm=widths or [0.5],
                gaps_mm=gaps,
                substrate_height_mm=sub_h,
                er=er,
                center_freq_mhz=f0,
                bandwidth_mhz=bw,
                ground_via_diameter_mm=gvia_d,
                enclosure_width_mm=float(meta["shield_width_mm"]) if meta.get("shield_enabled") and meta.get("shield_width_mm") else None,
                enclosure_height_mm=float(meta["shield_height_mm"]) if meta.get("shield_enabled") and meta.get("shield_height_mm") else None,
                process_tier=tier,  # type: ignore[arg-type]
                min_gap_mm_override=pl.get("min_gap_mm"),
            ),
            None,
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def build_design_signoff_report_html(
    *,
    project_name: str,
    filter_kind: str,
    spec: dict[str, Any],
    matrix: list[list[float]] | None,
    freq_mhz: list[float],
    s11_db: list[float],
    s21_db: list[float],
    checklist: list[dict[str, Any]],
    artifacts_included: list[str],
    generated_at: str,
    reliability_summary: dict[str, Any] | None = None,
    bench_summary: dict[str, Any] | None = None,
) -> str:
    """Build a self-contained, XSS-safe HTML engineering sign-off report."""
    esc = html.escape
    svg_plot = _render_svg_s_plot(freq_mhz, s11_db, s21_db)
    gate = evaluate_release_gate(checklist)
    gate_alert_html = ""
    if gate["failed_checks"]:
        failed_items = "".join(f"<li>{esc(label)}</li>" for label in gate["failed_checks"])
        pending_suffix = ""
        if gate["pending_checks"]:
            pending_items = "".join(
                f"<li>{esc(label)}</li>" for label in gate["pending_checks"]
            )
            pending_suffix = (
                "<div style='margin-top:6px;font-weight:700'>待确认预检项：</div>"
                f"<ul style='margin:4px 0 0 18px'>{pending_items}</ul>"
            )
        gate_alert_html = (
            "<div class='release-gate-alert' role='alert' "
            "style='margin:12px 0 16px;padding:12px 14px;border:2px solid #dc2626;"
            "border-radius:8px;background:#fef2f2;color:#991b1b'>"
            "<div style='font-size:15px;font-weight:800'>"
            "⚠ 含未通过预检项（草稿/风险包）"
            "</div>"
            "<div style='margin-top:4px;font-size:12.5px'>"
            "本报告为风险草稿，未经正式签核放行；以下预检项未通过："
            "</div>"
            f"<ul style='margin:6px 0 0 18px'>{failed_items}</ul>"
            f"{pending_suffix}"
            "</div>"
        )
    elif gate["pending_checks"]:
        pending_items = "".join(
            f"<li>{esc(label)}</li>" for label in gate["pending_checks"]
        )
        gate_alert_html = (
            "<div class='release-gate-alert' role='alert' "
            "style='margin:12px 0 16px;padding:12px 14px;border:2px solid #d97706;"
            "border-radius:8px;background:#fffbeb;color:#92400e'>"
            "<div style='font-size:15px;font-weight:800'>"
            "⚠ 含待确认预检项（草稿包）"
            "</div>"
            f"<ul style='margin:6px 0 0 18px'>{pending_items}</ul>"
            "</div>"
        )

    chk_rows = "".join(
        f"<tr><td>{esc(str(c.get('label', '')))}</td>"
        f"<td style='font-weight:700;color:{'#16a34a' if c.get('ok') else '#dc2626'}'>"
        f"{'PASS' if c.get('ok') else 'CHECK'}</td>"
        f"<td>{esc(str(c.get('detail', '')))}</td></tr>"
        for c in checklist
    )
    file_items = "".join(f"<li><code>{esc(p)}</code></li>" for p in artifacts_included)

    mat_html = ""
    if matrix:
        rows_html = []
        for r in matrix:
            cells = "".join(f"<td style='text-align:right;padding:3px 6px'>{float(v):+.4f}</td>" for v in r)
            rows_html.append(f"<tr>{cells}</tr>")
        mat_html = (
            "<h2>3. 目标耦合矩阵 (N+2 归一化)</h2>"
            "<table style='border-collapse:collapse;font-family:monospace;font-size:11px;border:1px solid #cbd5e1'>"
            + "".join(rows_html)
            + "</table>"
        )

    extra_sections = ""
    for sec_title, sec_dict in (
        ("可靠性与环境裕量摘要 (Stage 5)", reliability_summary),
        ("实测 / CME / CAT 调谐闭环摘要 (Stage 4)", bench_summary),
    ):
        if isinstance(sec_dict, dict) and sec_dict:
            kv = "".join(
                f"<tr><th style='width:34%'>{esc(str(k))}</th><td>{esc(str(v))}</td></tr>"
                for k, v in sec_dict.items()
                if v is not None and str(v) != ""
            )
            if kv:
                extra_sections += f"<h2>{esc(sec_title)}</h2><table><tbody>{kv}</tbody></table>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<title>{esc(project_name)} — RF Filter Engineering Sign-Off Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; color:#0f172a; max-width:860px; margin:24px auto; padding:0 16px; line-height:1.55; }}
  h1 {{ font-size:20px; border-bottom:2px solid #0ea5e9; padding-bottom:6px; }}
  h2 {{ font-size:15px; margin-top:22px; color:#1e293b; }}
  table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:12.5px; }}
  th, td {{ border:1px solid #cbd5e1; padding:6px 10px; text-align:left; }}
  th {{ background:#f1f5f9; }}
  .meta {{ color:#475569; font-size:12px; margin-bottom:14px; }}
</style>
</head>
<body>
  {gate_alert_html}
  <h1>射频滤波器工程签收评审报告 — {esc(project_name)}</h1>
  <div class="meta">
    工艺族: <b>{esc(filter_kind)}</b> · 阶数: <b>N={esc(str(spec.get('order', '-')))}</b> ·
    {
        f"截止频率 fc: <b>{esc(str(spec.get('center_freq_mhz', '-')))} MHz</b>"
        if filter_kind in PLANAR_LPF_KINDS
        else f"中心频率: <b>{esc(str(spec.get('center_freq_mhz', '-')))} MHz</b> · 带宽: <b>{esc(str(spec.get('bandwidth_mhz', '-')))} MHz</b>"
    } ·
    目标回损: <b>{esc(str(spec.get('return_loss_db', '-')))} dB</b> ·
    生成时间: {esc(generated_at)}
  </div>
  <h2>1. 电磁响应曲线 (S21 / S11)</h2>
  {svg_plot}
  <h2>2. 工艺族专属签收检查清单</h2>
  <table>
    <thead><tr><th>检查项</th><th>状态</th><th>工程详情</th></tr></thead>
    <tbody>{chk_rows}</tbody>
  </table>
  {mat_html}
  {extra_sections}
  <h2>4. 本次归档交付文件清单</h2>
  <ul>{file_items}</ul>
</body>
</html>
"""


def _synthesize_matrixless_planar_lpf_response(
    *,
    filter_kind: str,
    spec: dict[str, Any],
    geometry_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Synthesize exact distributed ABCD electrical response for matrix-less planar LPFs."""
    if filter_kind not in PLANAR_LPF_KINDS:
        return None
    gp = geometry_payload if isinstance(geometry_payload, dict) else {}
    n_lpf = max(2, min(16, int(gp.get("order") or spec.get("order") or 5)))
    fc = float(
        gp.get("center_freq_mhz")
        or spec.get("center_freq_mhz")
        or spec.get("bandwidth_mhz")
        or 2400.0
    )
    rl = float(gp.get("return_loss_db") or spec.get("return_loss_db") or 20.0)
    cm_zero = CouplingMatrix.from_array(np.zeros((n_lpf + 2, n_lpf + 2), dtype=np.float64), "inline")
    pl_res = synthesize_microstrip_filter(
        cm_zero,
        filter_kind=filter_kind,  # type: ignore[arg-type]
        center_freq_mhz=fc,
        bandwidth_mhz=float(gp.get("bandwidth_mhz") or spec.get("bandwidth_mhz") or fc),
        substrate_preset=str(gp.get("substrate_preset") or "rogers_4350b"),
        er=float(gp["substrate_er"]) if gp.get("substrate_er") is not None else None,
        tan_d=float(gp["substrate_tan_d"]) if gp.get("substrate_tan_d") is not None else None,
        height_mm=float(gp["substrate_height_mm"]) if gp.get("substrate_height_mm") is not None else None,
        copper_thickness_mm=float(gp["copper_thickness_mm"]) if gp.get("copper_thickness_mm") is not None else None,
        z0_ohm=float(gp.get("z0_ohm") or 50.0),
        roughness_rq_um=gp.get("roughness_rq_um"),
        shield_enabled=bool(gp.get("shield_enabled", False)),
        shield_air_height_mm=gp.get("shield_air_height_mm"),
        process_tier=gp.get("process_tier", "rf_precision_pcb"),
        min_gap_mm=gp.get("min_gap_mm"),
        lpf_z_high_ohm=float(gp.get("lpf_z_high_ohm") or 110.0),
        lpf_z_low_ohm=float(gp.get("lpf_z_low_ohm") or 20.0),
        return_loss_db=rl,
        radial_angle_deg=float(gp.get("radial_angle_deg") or 60.0),
        radial_butterfly=bool(gp.get("radial_butterfly", True)),
        spiral_shape=str(gp.get("spiral_shape") or "t_stub"),  # type: ignore[arg-type]
        rejection_goals=gp.get("rejection_goals") if isinstance(gp.get("rejection_goals"), list) else None,
    )
    return pl_res.lpf_response


def _serialize_planar_lpf(response: dict[str, Any], name: str, geometry: dict[str, Any]) -> str:
    s11 = np.asarray(response["s11"], dtype=np.complex128)
    s21 = np.asarray(response["s21"], dtype=np.complex128)
    s22 = response.get("s22")
    return export_raw_s2p_string(
        np.asarray(response["freq_mhz"], dtype=np.float64),
        s11,
        s21,
        np.asarray(s22, dtype=np.complex128) if s22 is not None else s11,
        name=name,
        z0_ohm=float(geometry.get("z0_ohm") or 50.0),
    )


def export_planar_lpf_touchstone(name: str, geometry: dict[str, Any]) -> tuple[str, str]:
    kind = geometry["filter_kind"]
    response = _synthesize_matrixless_planar_lpf_response(
        filter_kind=kind, spec=geometry, geometry_payload=geometry,
    )
    if response is None:
        raise ValueError("请选择平面低通结构。")
    base = _ascii_slug(name, fallback=kind)
    return f"{base}.s2p", _serialize_planar_lpf(response, base, geometry)


def build_release_pack_zip(
    *,
    project_name: str,
    filter_kind: str,
    spec: dict[str, Any],
    matrix: list[list[float]] | None = None,
    geometry_payload: dict[str, Any] | None = None,
    s2p_text: str | None = None,
    freq_mhz: list[float] | None = None,
    s11_db: list[float] | None = None,
    s21_db: list[float] | None = None,
    extra_checks: list[dict[str, Any]] | None = None,
    reliability_summary: dict[str, Any] | None = None,
    bench_summary: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build an in-memory Release Pack ZIP covering CAD (STEP/DXF), Gerber/BOM, Touchstone, and HTML report."""
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_base = _ascii_slug(project_name, fallback=_ascii_slug(filter_kind, fallback="rf_filter"))

    files_to_zip: dict[str, bytes] = {}
    checklist: list[dict[str, Any]] = list(extra_checks or [])

    # 1. Electrical simulation & Touchstone .s2p / .s3p
    is_planar_lpf = filter_kind in PLANAR_LPF_KINDS
    is_bandstop = filter_kind == "bandstop_notch" or str(spec.get("filter_type") or "").lower() == "bandstop"
    is_diplexer = filter_kind == "diplexer_manifold"
    f_list = list(freq_mhz or [])
    s11_list = list(s11_db or [])
    s21_list = list(s21_db or [])
    s2p_content = s2p_text
    s3p_content: str | None = None
    if is_diplexer:
        gp = geometry_payload if isinstance(geometry_payload, dict) else {}
        ch1_f0 = float(gp.get("low_freq_mhz") or gp.get("ch1_center_freq_mhz") or spec.get("center_freq_mhz") or 1950.0)
        raw_ch2_f0 = gp.get("high_freq_mhz") or gp.get("ch2_center_freq_mhz")
        spec_bw_raw = float(spec.get("bandwidth_mhz") or 60.0)
        ch2_f0 = float(raw_ch2_f0) if raw_ch2_f0 is not None else (ch1_f0 + max(150.0, 2.5 * spec_bw_raw))
        ch_sep = abs(ch2_f0 - ch1_f0)
        safe_default_bw = min(spec_bw_raw, max(10.0, 0.35 * ch_sep)) if ch_sep > 20.0 else max(10.0, 0.03 * ch1_f0)
        ch1_bw = float(gp.get("low_bw_mhz") or gp.get("ch1_bandwidth_mhz") or safe_default_bw)
        ch2_bw = float(gp.get("high_bw_mhz") or gp.get("ch2_bandwidth_mhz") or ch1_bw)
        ch1 = DiplexerChannelSpec(
            order=int(gp.get("low_order") or gp.get("ch1_order") or spec.get("order") or 4),
            center_freq_mhz=ch1_f0,
            bandwidth_mhz=ch1_bw,
            return_loss_db=float(gp.get("low_return_loss_db") or gp.get("ch1_return_loss_db") or spec.get("return_loss_db") or 20.0),
        )
        ch2 = DiplexerChannelSpec(
            order=int(gp.get("high_order") or gp.get("ch2_order") or spec.get("order") or 4),
            center_freq_mhz=ch2_f0,
            bandwidth_mhz=ch2_bw,
            return_loss_db=float(gp.get("high_return_loss_db") or gp.get("ch2_return_loss_db") or ch1.return_loss_db),
        )
        dpx = synthesize_diplexer(ch1, ch2, optimize_junction=True)
        dpx_resp = dpx.response
        s3p_content = export_touchstone_s3p_string(
            dpx_resp.freq_mhz,
            dpx_resp.s11,
            dpx_resp.s21,
            dpx_resp.s31,
            dpx_resp.s22,
            dpx_resp.s33,
            dpx_resp.s32,
            name=safe_base,
        )
        if len(f_list) < 2:
            f_list = [round(float(v), 4) for v in dpx_resp.freq_mhz]
            s11_list = [round(float(v), 3) for v in dpx_resp.s11_db]
            # Plot composite TX/RX transmission envelope max(S21, S31) on 2D sign-off plot
            s21_list = [round(float(max(a, b)), 3) for a, b in zip(dpx_resp.s21_db, dpx_resp.s31_db, strict=True)]
        min_rl_dpx = min(float(dpx_resp.ch1_passband_rl_db), float(dpx_resp.ch2_passband_rl_db))
        min_branch_rl_dpx = min(float(dpx_resp.p2_port_rl_db), float(dpx_resp.p3_port_rl_db))
        dpx_target_rl = min(float(ch1.return_loss_db), float(ch2.return_loss_db))
        # Allow 2.0 dB junction-loading sign-off tolerance relative to the actual channel RL target
        dpx_pass_floor = max(10.0, dpx_target_rl - 2.0)
        checklist.append(
            {
                "label": "三端口双工器星形结综合与 .s3p 导出",
                "ok": bool(min_rl_dpx >= dpx_pass_floor and min_branch_rl_dpx >= dpx_pass_floor),
                "detail": (
                    f"Ch1={ch1.center_freq_mhz:.0f} MHz / Ch2={ch2.center_freq_mhz:.0f} MHz · "
                    f"P1(S11) 最差 RL={min_rl_dpx:.1f} dB · P2/P3(S22/S33) 最差 RL={min_branch_rl_dpx:.1f} dB "
                    f"(目标 {dpx_target_rl:.1f} dB, 签核线 ≥{dpx_pass_floor:.1f} dB) · 隔离度={dpx_resp.min_isolation_db:.1f} dB"
                ),
            }
        )
    elif is_planar_lpf:
        eff_fc = float(
            (geometry_payload.get("center_freq_mhz") if isinstance(geometry_payload, dict) else None)
            or spec.get("center_freq_mhz")
            or spec.get("bandwidth_mhz")
            or 2400.0
        )
        # Discard stale narrowband BPF curves if a caller accidentally forwarded Stage 1 BPF sweep
        if len(f_list) >= 2 and min(f_list) > 0.45 * eff_fc:
            f_list, s11_list, s21_list = [], [], []
        lpf_resp = _synthesize_matrixless_planar_lpf_response(
            filter_kind=filter_kind,
            spec=spec,
            geometry_payload=geometry_payload,
        )
        if lpf_resp is not None:
            f_arr = np.asarray(lpf_resp["freq_mhz"], dtype=np.float64)
            checklist.append(
                {
                    "label": "无矩阵平面 LPF 物理 ABCD 仿真",
                    "ok": True,
                    "detail": f"{filter_kind} · {f_arr.size} 频点 (截止 fc={eff_fc:.0f} MHz)",
                }
            )
            if not s2p_content:
                s2p_content = _serialize_planar_lpf(lpf_resp, safe_base, geometry_payload or {})
            if len(f_list) < 2:
                f_list = [round(float(v), 4) for v in f_arr]
                s11_list = [round(float(v), 3) for v in lpf_resp["s11_db"]]
                s21_list = [round(float(v), 3) for v in lpf_resp["s21_db"]]
    elif is_bandstop:
        gp = geometry_payload if isinstance(geometry_payload, dict) else {}
        f0 = float(gp.get("center_freq_mhz") or spec.get("center_freq_mhz") or 2400.0)
        bw = float(gp.get("stopband_bw_mhz") or spec.get("bandwidth_mhz") or 80.0)
        n_bs = max(2, min(16, int(gp.get("order") or spec.get("order") or (len(matrix) - 2 if matrix else 4))))
        rl_bs = float(spec.get("return_loss_db") or 20.0)
        q_raw = spec.get("unloaded_q")
        qu_bs = 1500.0
        if isinstance(q_raw, (int, float)) and math.isfinite(float(q_raw)) and float(q_raw) >= 20.0:
            qu_bs = float(q_raw)
        elif isinstance(q_raw, list):
            vals = [float(x) for x in q_raw if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) >= 20.0]
            if vals:
                qu_bs = float(np.mean(vals))
        cm_bs = (
            CouplingMatrix.from_array(np.asarray(matrix, dtype=np.float64), "custom")
            if matrix is not None
            else None
        )
        if not s2p_content or len(f_list) < 2:
            bs_sim = simulate_bandstop_s_params(
                order=cm_bs.order if cm_bs is not None else n_bs,
                center_freq_mhz=f0,
                stopband_bw_mhz=bw,
                passband_rl_db=rl_bs,
                unloaded_q=qu_bs,
                num_points=301,
                cm=cm_bs,
            )
            if not s2p_content:
                s2p_content = export_raw_s2p_string(
                    bs_sim["freq_mhz"],
                    bs_sim["s11"],
                    bs_sim["s21"],
                    bs_sim["s22"],
                    name=safe_base,
                )
            if len(f_list) < 2:
                f_list = [round(float(v), 4) for v in bs_sim["freq_mhz"]]
                s11_list = [round(float(v), 3) for v in bs_sim["s11_db"]]
                s21_list = [round(float(v), 3) for v in bs_sim["s21_db"]]
        checklist.append(
            {
                "label": "带阻 / 陷波频响变换仿真",
                "ok": True,
                "detail": f"N={cm_bs.order if cm_bs is not None else n_bs} · f₀={f0:.0f} MHz · 阻带={bw:.1f} MHz",
            }
        )
    elif matrix is not None:
        cm = CouplingMatrix.from_array(np.asarray(matrix, dtype=np.float64), "custom")
        checklist.append({"label": "耦合矩阵规范校验", "ok": True, "detail": f"N={cm.order} 合法对称矩阵"})
        if not s2p_content or len(f_list) < 2:
            f0 = float(spec.get("center_freq_mhz") or 2400.0)
            bw = float(spec.get("bandwidth_mhz") or 100.0)
            q_raw = spec.get("unloaded_q")
            qu_arg: float | list[float] | None = None
            if isinstance(q_raw, (int, float)) and float(q_raw) > 10.0:
                qu_arg = float(q_raw)
            elif isinstance(q_raw, list) and q_raw:
                vals = [float(x) for x in q_raw if isinstance(x, (int, float)) and float(x) > 10.0]
                if len(vals) == cm.order:
                    # Preserve per-resonator non-uniform Q_u vector identically
                    qu_arg = vals
                elif vals:
                    qu_arg = float(np.mean(vals))
            filter_mode: Literal["bandpass", "lowpass"] = (
                "lowpass" if str(spec.get("filter_type") or "").lower() == "lowpass" else "bandpass"
            )
            sim = simulate_coupling_matrix(
                cm,
                center_freq_mhz=f0,
                bandwidth_mhz=bw,
                unloaded_q=qu_arg,
                num_points=301,
                filter_type=filter_mode,
            )
            if not s2p_content:
                s2p_content = export_touchstone_s2p_string(sim, name=safe_base)
            if len(f_list) < 2:
                f_list = [round(float(v), 4) for v in sim.freq_mhz]
                s11_list = [round(float(v), 3) for v in sim.s11_db]
                s21_list = [round(float(v), 3) for v in sim.s21_db]
    if s3p_content:
        files_to_zip[f"05_Touchstone/{safe_base}.s3p"] = s3p_content.encode("utf-8")
    elif s2p_content:
        files_to_zip[f"05_Touchstone/{safe_base}.s2p"] = s2p_content.encode("utf-8")

    dfm_manifest_status: str = "not_applicable"
    dfm_manifest_error: str | None = None
    cad_watertight: bool | None = None

    # 2. 3D CAD (STEP + DXF) + Family-specific BOM / Gerber / CNC CSV
    if geometry_payload and isinstance(geometry_payload, dict):
        from bridge_em.bom_export import build_coaxial_machining_bom
        from bridge_em.geometry_3d import export_dxf_string, export_step_string
        from bridge_em.gerber_export import export_pcb_gerber_bundle
        from bridge_em.model_factory import (
            build_coax_params_from_payload,
            build_model_from_payload,
        )
        from bridge_em.pcb_bom import build_pcb_fabrication_bom

        pl = _resolve_release_geometry_payload(
            filter_kind=filter_kind,
            spec=spec,
            matrix=None if is_planar_lpf else matrix,
            geometry_payload=geometry_payload,
        )
        model = build_model_from_payload(pl)
        cad_watertight = bool(model.is_watertight)
        checklist.append(
            {
                "label": "3D 几何实体水密性",
                "ok": bool(model.is_watertight),
                "detail": f"{len(model.parts)} 实体零件 · filter_kind={model.filter_kind}",
            }
        )
        step_txt = export_step_string(model, use_cadquery=False)
        dxf_txt = export_dxf_string(model, three_view=True)
        files_to_zip[f"02_CAD_STEP_DXF/{safe_base}.step"] = step_txt.encode("utf-8")
        files_to_zip[f"02_CAD_STEP_DXF/{safe_base}.dxf"] = dxf_txt.encode("utf-8")

        if model.filter_kind == "coaxial_cavity":
            coax_p = build_coax_params_from_payload(pl)
            bom = build_coaxial_machining_bom(
                coax_p,
                center_freq_mhz=float(spec.get("center_freq_mhz") or 2400.0),
                bandwidth_mhz=float(spec.get("bandwidth_mhz") or 100.0),
                topology=str(spec.get("topology") or "inline"),
            )
            files_to_zip["04_BOM_CNC_CSV/coaxial_bom.md"] = str(bom.get("markdown", "")).encode("utf-8")
            files_to_zip["04_BOM_CNC_CSV/cnc_holes.csv"] = str(bom.get("csv", "")).encode("utf-8")
            dfm_manifest_status = "pass" if bool(bom.get("dfm_all_ok", True)) else "prohibited"
            checklist.append(
                {
                    "label": "同轴 CNC 加工与紧固件 DFM",
                    "ok": bool(bom.get("dfm_all_ok", True)),
                    "detail": f"盖板螺孔 {bom['mechanical_fasteners']['lid_bolt_count']} 颗 · 法兰孔 {bom['mechanical_fasteners']['flange_hole_count']} 颗",
                }
            )
        elif model.filter_kind in {"waveguide_iris", "waveguide_circular"}:
            from bridge_em.waveguide_bom import build_waveguide_bom

            bom = build_waveguide_bom(model, pl)
            prefix = f"04_BOM_CNC_CSV/{model.filter_kind}"
            files_to_zip[f"{prefix}_bom.md"] = bom["markdown"].encode("utf-8")
            files_to_zip[f"{prefix}_dimensions.csv"] = bom["csv"].encode("utf-8")
            n_cav_phys = len(bom.get("cavity_lengths_mm") or ()) or model.order
            n_iris_phys = (
                len(bom.get("iris_diameters_mm") or ())
                if model.filter_kind == "waveguide_circular"
                else len(bom.get("iris_widths_mm") or ())
            ) or (n_cav_phys + 1)
            wg_dfm = bom.get("dfm") if isinstance(bom.get("dfm"), dict) else None
            wg_dfm_status = str(wg_dfm.get("status", "pass")).upper() if wg_dfm else "PASS"
            dfm_manifest_status = wg_dfm_status.lower()
            checklist.append(
                {
                    "label": "波导加工清单与 CNC DFM 校验",
                    "ok": bool(bom.get("dfm_all_ok", True)),
                    "detail": f"{n_cav_phys} 物理腔 · {n_iris_phys} 个膜片 · {bom['housing_material']} · DFM={wg_dfm_status}",
                }
            )
        elif _is_planar_pcb_model_safe(model):
            from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

            gerber_pkg = export_pcb_gerber_bundle(model)
            for gname, gcontent in (gerber_pkg.get("files") or {}).items():
                files_to_zip[f"03_PCB_Gerber_Excellon/{gname}"] = str(gcontent).encode("utf-8")
            svg_bp = export_planar_siw_svg_string(model, dark_mode=False)
            files_to_zip[f"02_CAD_STEP_DXF/{safe_base}_blueprint_2d.svg"] = svg_bp.encode("utf-8")
            pcb_dfm, pcb_dfm_err = _evaluate_post_resolved_pcb_dfm(model, pl, spec)
            extra_cpwg_drills = list((gerber_pkg.get("summary") or {}).get("cpwg_vias_xy_d_mm") or ())
            pcb_bom = build_pcb_fabrication_bom(
                model,
                dfm=pcb_dfm,
                extra_drills=extra_cpwg_drills,
                dfm_error=pcb_dfm_err,
            )
            files_to_zip["04_BOM_CNC_CSV/pcb_siw_bom.md"] = str(pcb_bom.get("markdown", "")).encode("utf-8")
            if pcb_bom.get("csv"):
                files_to_zip["04_BOM_CNC_CSV/pcb_drill_dimensions.csv"] = str(pcb_bom["csv"]).encode("utf-8")
            if pcb_dfm is None or pcb_dfm_err:
                pcb_dfm_ok = False
                pcb_dfm_lbl = "ERROR"
                dfm_manifest_status = "error"
                dfm_manifest_error = pcb_dfm_err or "PCB DFM 评估返回空结果"
                dfm_detail_suffix = f" · DFM=ERROR ({dfm_manifest_error})"
            else:
                pcb_dfm_ok = bool(pcb_bom.get("dfm_all_ok", False))
                pcb_dfm_lbl = str(pcb_dfm.get("status", "error")).upper()
                dfm_manifest_status = pcb_dfm_lbl.lower()
                dfm_detail_suffix = f" · DFM={pcb_dfm_lbl}"
            checklist.append(
                {
                    "label": "PCB/SIW Gerber + Excellon + 2D 工程蓝图 + DFM 校验",
                    "ok": pcb_dfm_ok,
                    "detail": (
                        f"输出 {len(gerber_pkg.get('files') or {})} 个 Gerber/钻孔 + 2D DXF/SVG 蓝图 · "
                        f"钻孔 {pcb_bom.get('via_count', 0)} 个{dfm_detail_suffix}"
                    ),
                }
            )
        else:
            ext_bom = build_extended_family_bom(model, pl)
            prefix = f"04_BOM_CNC_CSV/{model.filter_kind}"
            files_to_zip[f"{prefix}_bom.md"] = str(ext_bom["markdown"]).encode("utf-8")
            files_to_zip[f"{prefix}_dimensions.csv"] = str(ext_bom["csv"]).encode("utf-8")
            checklist.append(
                {
                    "label": f"扩展工艺族 ({model.filter_kind}) 3D/2D 与 BOM 交付",
                    "ok": bool(ext_bom.get("dfm_all_ok", model.is_watertight)),
                    "detail": f"已输出 STEP 实体、三视图 DXF 及加工 BOM ({ext_bom['part_count']} 实体)",
                }
            )

    files_to_zip["04_BOM_CNC_CSV/spec_summary.json"] = json.dumps(
        {"project_name": project_name, "filter_kind": filter_kind, "spec": spec, "generated_at": now_iso},
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")

    # 3. Formal HTML Sign-Off Report
    gate = evaluate_release_gate(checklist)
    report_html = build_design_signoff_report_html(
        project_name=project_name,
        filter_kind=filter_kind,
        spec=spec,
        matrix=None if is_planar_lpf else matrix,
        freq_mhz=f_list,
        s11_db=s11_list,
        s21_db=s21_list,
        checklist=checklist,
        artifacts_included=sorted(list(files_to_zip.keys()) + ["01_Design_Report.html", "manifest.json"]),
        generated_at=now_iso,
        reliability_summary=reliability_summary,
        bench_summary=bench_summary,
    )
    files_to_zip["01_Design_Report.html"] = report_html.encode("utf-8")

    # 4. Manifest with SHA-256 checksums, design signature & engineering traceability
    from app.version import APP_VERSION
    from bridge_em.em_quality import audit_touchstone_text

    touchstone_audit: dict[str, Any] | None = None
    if s3p_content:
        touchstone_audit = audit_touchstone_text(s3p_content, expected_ports=3, solver="release_pack")
    elif s2p_content:
        touchstone_audit = audit_touchstone_text(s2p_content, expected_ports=2, solver="release_pack")

    sig_payload = json.dumps(
        {
            "filter_kind": filter_kind,
            "spec": spec,
            "matrix": matrix,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    design_signature = hashlib.sha256(sig_payload).hexdigest()[:16]

    checksums = {
        fname: {"size_bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        for fname, blob in sorted(files_to_zip.items())
    }
    manifest = {
        "schema_version": 2,
        "app_version": APP_VERSION,
        "project_name": project_name,
        "filter_kind": filter_kind,
        "design_signature": design_signature,
        "unloaded_q_spec": spec.get("unloaded_q"),
        "dfm_status": dfm_manifest_status,
        "dfm_error": dfm_manifest_error,
        "em_quality": touchstone_audit,
        "consistency_checks": {
            "touchstone_present": bool(s2p_content or s3p_content),
            "cad_watertight": cad_watertight,
            "dfm_evaluated": dfm_manifest_status not in ("not_applicable", "error"),
            "all_checklist_ok": all(bool(item.get("ok")) for item in checklist),
            "gate_ok": gate["gate_ok"],
        },
        "gate_ok": gate["gate_ok"],
        "failed_checks": gate["failed_checks"],
        "pending_checks": gate["pending_checks"],
        "generated_at": now_iso,
        "file_count": len(checksums) + 1,
        "checklist": checklist,
        "files": checksums,
    }
    files_to_zip["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(files_to_zip.keys()):
            zf.writestr(fname, files_to_zip[fname])
    return buf.getvalue(), manifest
