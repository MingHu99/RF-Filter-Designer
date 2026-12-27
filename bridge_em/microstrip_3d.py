"""Parametric 3D CAD builders for all 5 planar microstrip filter topologies.

Supports:
  1. ``coupled_line``  — Parallel edge-coupled quarter-wave bandpass
  2. ``hairpin``       — U-folded hairpin with optional Douville-James 45 deg mitered bends & tapped feed
  3. ``open_loop``     — Square open-loop resonators supporting CQ / CT cross-coupling (electric/magnetic)
  4. ``interdigital``  — Alternating quarter-wave grounded-via interdigital microstrip
  5. ``stepped_lpf``   — Stepped-impedance high-Z/low-Z cascaded lowpass filter

Also supports optional 3D metal shield enclosure (``shield_enabled=True``) and emits rich board,
port, and via-hit metadata for STEP, DXF, Gerber/Excellon, and native parametric HFSS export.
"""

from __future__ import annotations

# Keep the original geometry and helper imports available to existing callers.
import math  # noqa: F401
from collections.abc import Sequence  # noqa: F401
from typing import Any, Literal

from bridge_em.geometry_3d import (  # noqa: F401
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    FilterKind,
    Microstrip3DParams,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    _compute_model_bbox,
    _make_part,
)
from bridge_em.gerber_export import _collect_cpwg_launch_features, _prim_xy_bounds  # noqa: F401
from bridge_em.microstrip_3d_bpf import (
    _build_coupled_line_microstrip,
    _build_hairpin_microstrip,
    _build_interdigital_microstrip,
    _build_open_loop_microstrip,
    _build_stub_lc_microstrip,
)
from bridge_em.microstrip_3d_common import (  # noqa: F401
    _finalize_microstrip_model,
    _mitered_u_polygon,
    _open_loop_polygon,
    _planar_ring_loop_poly,
    _radial_fan_poly,
    _rect_poly,
    _t_stub_poly,
)
from bridge_em.microstrip_3d_lpf import (
    _build_radial_stub_microstrip,
    _build_spiral_lc_microstrip,
    _build_stepped_lpf_microstrip,
)


def microstrip_params_from_synth(synth: Any) -> Microstrip3DParams:
    """Convert a ``PlanarFilterSynthResult`` directly into a ``Microstrip3DParams`` CAD blueprint."""
    style_map = {
        "microstrip_coupled_line": "coupled_line",
        "microstrip_hairpin": "hairpin",
        "microstrip_open_loop": "open_loop",
        "microstrip_interdigital": "interdigital",
        "microstrip_stub_lc": "stub_lc",
        "microstrip_stepped_lpf": "stepped_lpf",
        "microstrip_radial_stub": "radial_stub",
        "microstrip_spiral_lc": "spiral_lc",
    }
    style = style_map.get(str(synth.filter_kind), "coupled_line")
    sub = synth.substrate
    stages = list(synth.stages or ())
    if style in ("coupled_line", "stepped_lpf", "radial_stub", "spiral_lc") and stages:
        strip_widths = tuple(float(st["width_mm"]) for st in stages)
        strip_lengths = tuple(float(st["length_mm"]) for st in stages)
        gaps = tuple(float(st.get("gap_mm", 0.25)) for st in stages) if style == "coupled_line" else ()
    else:
        strip_widths = tuple(float(synth.resonator_width_mm) for _ in synth.resonator_lengths_mm)
        strip_lengths = tuple(float(v) for v in synth.resonator_lengths_mm)
        gaps = tuple(float(g) for g in synth.coupling_gaps_mm)

    radial_angle = 60.0
    radial_bfly = True
    spiral_sh: Literal["t_stub", "square", "octagonal"] = "t_stub"
    for st in stages:
        if st.get("angle_deg") is not None:
            radial_angle = float(st["angle_deg"])
        if st.get("butterfly") is not None:
            radial_bfly = bool(st["butterfly"])
        if st.get("shape") in ("t_stub", "square", "octagonal"):
            spiral_sh = st["shape"]

    cross_gap: float | None = None
    cross_elec = True
    if synth.cross_coupling_pairs:
        cp0 = synth.cross_coupling_pairs[0]
        cross_gap = float(cp0.get("gap_mm", 0.40))
        cmode = str(cp0.get("coupling_mode", cp0.get("coupling_type", "electric"))).lower()
        cross_elec = "magnetic" not in cmode

    shield = synth.shield_enclosure_mm
    return Microstrip3DParams(
        order=int(synth.order),
        style=style,  # type: ignore[arg-type]
        substrate_er=float(sub["er"]),
        substrate_tan_d=float(sub["tan_d"]),
        substrate_height_mm=float(sub["height_mm"]),
        copper_thickness_mm=float(sub["copper_thickness_mm"]),
        substrate_preset=str(sub.get("preset_id", "custom")),
        roughness_rq_um=float(sub.get("roughness_rq_um", 0.60)),
        z0_ohm=float(synth.z0_ohm),
        strip_widths_mm=strip_widths,
        strip_lengths_mm=strip_lengths,
        gaps_mm=gaps,
        feed_width_mm=float(synth.feed_width_mm),
        feed_length_mm=float(synth.feed_length_mm),
        margin_mm=max(2.0, 3.5 * float(sub["height_mm"])),
        miter_cut_mm=float(synth.miter_cut_mm),
        tap_offset_mm=float(synth.tap_offset_mm) if synth.tap_offset_mm is not None else None,
        tap_offset_in_mm=float(getattr(synth, "tap_offset_in_mm", None))
        if getattr(synth, "tap_offset_in_mm", None) is not None
        else None,
        tap_offset_out_mm=float(getattr(synth, "tap_offset_out_mm", None))
        if getattr(synth, "tap_offset_out_mm", None) is not None
        else None,
        feed_mode=(
            "tapped"
            if str(getattr(synth, "feed_mode", "")).lower() == "tapped"
            else ("coupled" if str(getattr(synth, "feed_mode", "")).lower() == "coupled" else ("coupled" if style == "coupled_line" else "tapped"))
        ),
        io_coupled_gap_mm=(
            float(getattr(synth, "io_coupled_gap_in_mm", None))
            if (
                str(getattr(synth, "feed_mode", "")).lower() == "coupled"
                or (not getattr(synth, "feed_mode", None) and style == "coupled_line")
            )
            and getattr(synth, "io_coupled_gap_in_mm", None) is not None
            else None
        ),
        io_coupled_gap_out_mm=(
            float(getattr(synth, "io_coupled_gap_out_mm", None))
            if (
                str(getattr(synth, "feed_mode", "")).lower() == "coupled"
                or (not getattr(synth, "feed_mode", None) and style == "coupled_line")
            )
            and getattr(synth, "io_coupled_gap_out_mm", None) is not None
            else None
        ),
        ground_via_diameter_mm=float(synth.ground_via_diameter_mm or 0.30),
        open_loop_side_mm=float(synth.open_loop_side_mm) if synth.open_loop_side_mm is not None else None,
        open_loop_gap_mm=float(synth.open_loop_gap_mm or 0.30),
        cross_coupling_gap_mm=cross_gap,
        cross_coupling_electric=cross_elec,
        cross_coupling_gaps=tuple(
            (
                int(cp["i"]),
                int(cp["j"]),
                float(cp.get("gap_mm", 0.40)),
                "magnetic" not in str(cp.get("coupling_mode", cp.get("coupling_type", "electric"))).lower(),
            )
            for cp in (getattr(synth, "cross_coupling_pairs", None) or ())
            if isinstance(cp, dict) and "i" in cp and "j" in cp
        ),
        shield_enabled=bool(shield is not None),
        shield_air_height_mm=float(shield["air_height_mm"]) if shield else 6.0,
        radial_angle_deg=radial_angle,
        radial_butterfly=radial_bfly,
        spiral_shape=spiral_sh,
        stages=tuple(dict(s) for s in stages),
    )


def build_microstrip_filter_model(params: Microstrip3DParams) -> Filter3DModel:
    """Build parametric 3D microstrip filter solid model across all 8 supported topologies."""
    if not isinstance(params, Microstrip3DParams):
        raise TypeError("params must be an instance of Microstrip3DParams.")
    if params.style == "hairpin":
        return _build_hairpin_microstrip(params)
    if params.style == "open_loop":
        return _build_open_loop_microstrip(params)
    if params.style == "interdigital":
        return _build_interdigital_microstrip(params)
    if params.style == "stub_lc":
        return _build_stub_lc_microstrip(params)
    if params.style == "stepped_lpf":
        return _build_stepped_lpf_microstrip(params)
    if params.style == "radial_stub":
        return _build_radial_stub_microstrip(params)
    if params.style == "spiral_lc":
        return _build_spiral_lc_microstrip(params)
    return _build_coupled_line_microstrip(params)
