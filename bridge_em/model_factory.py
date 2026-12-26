"""Lightweight, FastAPI-free 3D CAD Model Factory for Coaxial, SIW, and Microstrip Payloads.

Allows backend services (``planar_asm``, ``workspace_sync``, ``hfss_auto_asm``) to construct
``Filter3DModel`` and ``CoaxialCavity3DParams`` directly from plain payload dicts without importing
``bridge_em.server`` (and its FastAPI app / background job manager).
"""

from __future__ import annotations

from typing import Any

from bridge_em.geometry_3d import (
    CoaxialCavity3DParams,
    Filter3DModel,
    Microstrip3DParams,
    build_coaxial_cavity_model,
    build_microstrip_filter_model,
)
from bridge_em.siw_3d import Siw3DParams, build_siw_filter_model

_MICROSTRIP_STYLE_MAP: dict[str, str] = {
    "microstrip_coupled_line": "coupled_line",
    "microstrip_hairpin": "hairpin",
    "microstrip_open_loop": "open_loop",
    "microstrip_interdigital": "interdigital",
    "microstrip_stub_lc": "stub_lc",
    "microstrip_stepped_lpf": "stepped_lpf",
    "microstrip_radial_stub": "radial_stub",
    "microstrip_spiral_lc": "spiral_lc",
}


def build_coax_params_from_payload(payload: dict[str, Any]) -> CoaxialCavity3DParams:
    """Build a ``CoaxialCavity3DParams`` dataclass directly from a normalized geometry payload dict."""
    n = int(payload.get("order", 4))
    cavity_width = float(payload.get("cavity_width_mm", 24.0))
    cavity_height = float(payload.get("cavity_height_mm", 28.0))
    rod_d = float(payload.get("rod_diameter_mm", 6.68))
    rod_lengths = tuple(float(v) for v in (payload.get("rod_lengths_mm") or [0.75 * cavity_height] * n))
    iris_widths = tuple(float(v) for v in (payload.get("iris_widths_mm") or [0.45 * cavity_width] * max(1, n - 1)))
    iris_heights = (
        tuple(float(v) for v in payload["iris_heights_mm"])
        if payload.get("iris_heights_mm") is not None
        else None
    )
    iris_thks = (
        tuple(float(v) for v in payload["iris_thicknesses_mm"])
        if payload.get("iris_thicknesses_mm") is not None
        else None
    )
    iris_sc_depths = (
        tuple(float(v) for v in payload["iris_screw_depths_mm"])
        if payload.get("iris_screw_depths_mm") is not None
        else None
    )
    tune_depths = tuple(float(v) for v in (payload.get("tuning_screw_depths_mm") or [0.5] * n))
    tune_diams = (
        tuple(float(v) for v in payload["tuning_screw_diameters_mm"])
        if payload.get("tuning_screw_diameters_mm") is not None
        else None
    )
    iris_diams = (
        tuple(float(v) for v in payload["iris_screw_diameters_mm"])
        if payload.get("iris_screw_diameters_mm") is not None
        else None
    )
    tap_h = payload.get("tap_heights_mm") or (8.0, 8.0)
    port_h = payload.get("port_heights_mm")
    end_clr = payload.get("end_wall_clearances_mm")
    post_sp = payload.get("post_spacings_mm")
    cross_iris = tuple((int(a), int(b), float(w)) for a, b, w in (payload.get("cross_iris") or ()))
    negative_cross_pairs = tuple(
        (int(a), int(b)) for a, b in (payload.get("negative_cross_pairs") or ())
    )
    cross_pens = tuple((int(a), int(b), float(p)) for a, b, p in (payload.get("cross_probe_pens_mm") or ()))

    raw_iris_thick = float(payload.get("iris_thickness_mm", 3.0))
    eff_ch_mode = payload.get("channel_mode")
    if eff_ch_mode is None:
        if post_sp is not None or (
            payload.get("cross_coupling_style") == "interdigital_inline" and raw_iris_thick <= 1e-6
        ):
            eff_ch_mode = "open_channel"
        else:
            eff_ch_mode = "iris_septum"
    diel_diam = (
        float(payload["feedthrough_diel_diameter_mm"])
        if payload.get("feedthrough_diel_diameter_mm") is not None
        else (None if "feedthrough_diel_diameter_mm" in payload else 2.05)
    )
    sleeve_diam = (
        float(payload["feedthrough_sleeve_diameter_mm"])
        if payload.get("feedthrough_sleeve_diameter_mm") is not None
        else (None if "feedthrough_sleeve_diameter_mm" in payload else 2.50)
    )

    return CoaxialCavity3DParams(
        order=n,
        cavity_width_mm=cavity_width,
        cavity_height_mm=cavity_height,
        rod_diameter_mm=rod_d,
        rod_lengths_mm=rod_lengths,
        iris_widths_mm=iris_widths,
        iris_heights_mm=iris_heights,
        iris_thicknesses_mm=iris_thks,
        iris_screw_depths_mm=iris_sc_depths,
        iris_thickness_mm=0.0 if eff_ch_mode == "open_channel" else raw_iris_thick,
        channel_mode=eff_ch_mode,
        post_spacings_mm=tuple(float(v) for v in post_sp) if post_sp is not None else None,
        end_wall_clearances_mm=(float(end_clr[0]), float(end_clr[1])) if end_clr is not None else None,
        iris_coupling_screw_depth_mm=float(payload.get("iris_coupling_screw_depth_mm", 0.0)),
        wall_thickness_mm=float(payload.get("wall_thickness_mm", 4.0)),
        cover_thickness_mm=float(payload["cover_thickness_mm"]) if payload.get("cover_thickness_mm") is not None else None,
        side_wall_thickness_mm=float(payload["side_wall_thickness_mm"]) if payload.get("side_wall_thickness_mm") is not None else None,
        port_wall_thickness_mm=float(payload["port_wall_thickness_mm"]) if payload.get("port_wall_thickness_mm") is not None else None,
        tuning_screw_diameter_mm=float(payload.get("tuning_screw_diameter_mm", 3.0)),
        tuning_screw_diameters_mm=tune_diams,
        iris_screw_diameter_mm=float(payload["iris_screw_diameter_mm"]) if payload.get("iris_screw_diameter_mm") is not None else None,
        iris_screw_diameters_mm=iris_diams,
        tuning_screw_depths_mm=tune_depths,
        tap_heights_mm=(float(tap_h[0]), float(tap_h[1])),
        port_heights_mm=(float(port_h[0]), float(port_h[1])) if port_h is not None else None,
        feedthrough_preset=payload.get("feedthrough_preset", "bead_038"),
        feedthrough_dielectric=payload.get("feedthrough_dielectric", "corning_7070"),
        feedthrough_er=float(payload.get("feedthrough_er", 4.1)),
        feedthrough_tand=float(payload.get("feedthrough_tand", 0.0006)),
        feedthrough_pin_diameter_mm=float(payload.get("feedthrough_pin_diameter_mm", 0.38)),
        feedthrough_diel_diameter_mm=diel_diam,
        feedthrough_sleeve_diameter_mm=sleeve_diam,
        feedthrough_pin_protrusion_mm=float(payload.get("feedthrough_pin_protrusion_mm", 1.8)),
        tap_connection_style=payload.get("tap_connection_style", "integral_arm"),
        tap_arm_width_mm=float(payload.get("tap_arm_width_mm", 2.0)),
        tap_arm_thickness_mm=float(payload.get("tap_arm_thickness_mm", 1.8)),
        tap_wall_clearance_mm=float(payload.get("tap_wall_clearance_mm", 1.2)),
        cross_iris=cross_iris,
        negative_cross_pairs=negative_cross_pairs,
        cross_probe_pens_mm=cross_pens,
        cross_section=payload.get("cross_section", "square"),
        cavity_corner_radius_mm=float(payload.get("cavity_corner_radius_mm", 0.0)),
        post_cross_section=payload.get("post_cross_section", "circular"),
        post_style=payload.get("post_style", "straight_rod"),
        top_hat_diameter_mm=float(payload["top_hat_diameter_mm"]) if payload.get("top_hat_diameter_mm") is not None else None,
        top_hat_thickness_mm=float(payload.get("top_hat_thickness_mm", 3.0)),
        hollow_bore_diameter_mm=float(payload["hollow_bore_diameter_mm"]) if payload.get("hollow_bore_diameter_mm") is not None else None,
        hollow_bore_depth_mm=float(payload["hollow_bore_depth_mm"]) if payload.get("hollow_bore_depth_mm") is not None else None,
        tap_style=payload.get("tap_style", "direct_tap"),
        port_face=payload.get("port_face", "end_wall"),
        probe_gap_mm=float(payload.get("probe_gap_mm", 1.2)),
        loop_area_mm2=float(payload.get("loop_area_mm2", 18.0)),
        cross_coupling_style=payload.get("cross_coupling_style", "capacitive_probe"),
        housing_material=str(payload.get("housing_material", "silver")),
        resonator_material=payload.get("resonator_material"),
        screw_material=str(payload.get("screw_material", "silver")),
        waveport_deembed=bool(payload.get("waveport_deembed", True)),
        top_diel_enabled=bool(payload.get("top_diel_enabled", False)),
        top_diel_preset=str(payload.get("top_diel_preset", "alumina_996")),
        top_diel_er=float(payload.get("top_diel_er", 9.8)),
        top_diel_tan_d=float(payload.get("top_diel_tan_d", 0.0002)),
        top_diel_od_mm=(
            float(payload["top_diel_od_mm"])
            if payload.get("top_diel_od_mm") is not None
            else None
        ),
        top_diel_id_mm=(
            float(payload["top_diel_id_mm"])
            if payload.get("top_diel_id_mm") is not None
            else None
        ),
        top_diel_thickness_mm=float(payload.get("top_diel_thickness_mm", 1.5)),
    )


def build_model_from_payload(payload: dict[str, Any]) -> Filter3DModel:
    """Build a ``Filter3DModel`` for any filter_kind directly from a plain payload dict."""
    kind = str(payload.get("filter_kind", "coaxial_cavity"))
    n = int(payload.get("order", 4))

    if kind == "coaxial_cavity":
        return build_coaxial_cavity_model(build_coax_params_from_payload(payload))

    if kind == "siw_cavity":
        raw_cavs = payload.get("siw_cavities")
        cavs = (
            tuple((float(c[0]), float(c[1]), float(c[2]), float(c[3])) for c in raw_cavs)
            if raw_cavs
            else tuple(((i - 0.5 * (n - 1)) * 5.2, 0.0, 5.2, 5.2) for i in range(n))
        )
        raw_irises = payload.get("siw_iris_apertures")
        irises = (
            tuple((int(a[0]), int(a[1]), float(a[2])) for a in raw_irises)
            if raw_irises
            else tuple([(0, 1, 2.6)] + [(i, i + 1, 1.8) for i in range(1, n)] + [(n, n + 1, 2.6)])
        )
        raw_slots = payload.get("siw_cross_slots")
        slots = (
            tuple((float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4])) for s in raw_slots)
            if raw_slots
            else ()
        )
        siw_params = Siw3DParams(
            order=n,
            cavity_shape=payload.get("siw_cavity_shape", "rectangular"),
            layout=payload.get("siw_layout", "inline"),
            feed_type=payload.get("siw_feed_type", "microstrip_taper"),
            substrate_preset=str(payload.get("substrate_preset", "rogers_5880")),
            substrate_er=float(payload.get("substrate_er", 2.20)),
            substrate_tan_d=float(payload.get("substrate_tan_d", 0.0009)),
            substrate_height_mm=float(payload.get("substrate_height_mm", 0.254)),
            copper_thickness_mm=float(payload.get("copper_thickness_mm", 0.0175)),
            roughness_rq_um=float(payload.get("roughness_rq_um", 0.35)),
            z0_ohm=float(payload.get("z0_ohm", 50.0)),
            via_diameter_mm=float(payload.get("via_diameter_mm", 0.30)),
            via_pitch_mm=float(payload.get("via_pitch_mm", 0.55)),
            cavities=cavs,
            iris_apertures=irises,
            cross_slots=slots,
            feed_width_mm=float(payload.get("feed_width_mm", 0.78)),
            feed_length_mm=float(payload.get("feed_length_mm", 2.20)),
            taper_width_mm=float(payload.get("taper_width_mm", 1.60)),
            taper_length_mm=float(payload.get("taper_length_mm", 2.60)),
            cpw_gap_mm=float(payload.get("cpw_gap_mm", 0.15)),
            probe_diameter_mm=float(payload.get("probe_diameter_mm", 0.30)),
            antipad_diameter_mm=float(payload.get("antipad_diameter_mm", 1.05)),
            probe_inset_mm=float(payload.get("probe_inset_mm", 1.20)),
            equivalent_wall_mode=bool(payload.get("equivalent_wall_mode", False)),
        )
        return build_siw_filter_model(siw_params)

    if kind == "waveguide_iris":
        from bridge_em.waveguide_3d import WaveguideIris3DParams, build_waveguide_iris_model

        wg_params = WaveguideIris3DParams(
            order=n,
            a_mm=float(payload.get("a_mm", 22.86)),
            b_mm=float(payload.get("b_mm", 10.16)),
            cavity_lengths_mm=tuple(float(v) for v in (payload.get("cavity_lengths_mm") or [16.0] * n)),
            iris_widths_mm=tuple(float(v) for v in (payload.get("iris_widths_mm") or [9.0] * (n + 1))),
            iris_thickness_mm=float(payload.get("iris_thickness_mm", 1.5)),
            wall_thickness_mm=float(payload.get("wall_thickness_mm", 1.6)),
            port_stub_length_mm=float(payload.get("port_stub_length_mm", 6.0)),
            band_name=str(payload.get("band", payload.get("band_name", "WR-90"))),
            flange_style=str(payload.get("flange_style", "UG-39/U")),
            housing_material=str(payload.get("housing_material", "silver")),
            cross_iris=tuple((int(a), int(b), float(w)) for a, b, w in (payload.get("cross_iris") or ())),
            negative_cross_pairs=tuple((int(a), int(b)) for a, b in (payload.get("negative_cross_pairs") or ())),
        )
        return build_waveguide_iris_model(wg_params)

    if kind == "waveguide_circular":
        from bridge_em.waveguide_3d import CircularWaveguide3DParams, build_circular_waveguide_model

        r_mm = float(payload.get("radius_mm", 11.5))
        cw_params = CircularWaveguide3DParams(
            order=n,
            radius_mm=r_mm,
            cavity_lengths_mm=tuple(float(v) for v in (payload.get("cavity_lengths_mm") or [18.0] * n)),
            iris_diameters_mm=tuple(float(v) for v in (payload.get("iris_diameters_mm") or [0.9 * r_mm] * (n + 1))),
            iris_thickness_mm=float(payload.get("iris_thickness_mm", 1.5)),
            wall_thickness_mm=float(payload.get("wall_thickness_mm", 2.0)),
            port_stub_length_mm=float(payload.get("port_stub_length_mm", 7.0)),
            dual_mode=bool(payload.get("dual_mode", False)),
            housing_material=str(payload.get("housing_material", "silver")),
        )
        return build_circular_waveguide_model(cw_params)

    if kind == "bandstop_notch":
        from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model

        raw_g = payload.get("prototype_g_values") or ()
        bs_params = Bandstop3DParams(
            order=n,
            style=str(payload.get("implementation_style", payload.get("style", "coax_notch"))),  # type: ignore[arg-type]
            center_freq_mhz=float(payload.get("center_freq_mhz", 2400.0)),
            stopband_bw_mhz=float(payload.get("stopband_bw_mhz", payload.get("bandwidth_mhz", 80.0))),
            prototype_g_values=tuple(float(v) for v in raw_g),
            z0_ohm=float(payload.get("z0_ohm", 50.0)),
            housing_material=str(payload.get("housing_material", "silver")),
            substrate_er=float(payload.get("substrate_er", payload.get("er", 3.55))),
            substrate_tan_d=float(payload.get("substrate_tan_d", 0.0027)),
            substrate_height_mm=float(payload.get("substrate_height_mm", payload.get("height_mm", 0.508))),
            copper_thickness_mm=float(payload.get("copper_thickness_mm", 0.035)),
        )
        return build_bandstop_model(bs_params)

    if kind == "dielectric_resonator":
        from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model

        dr_params = DielectricResonator3DParams(
            order=n,
            puck_diameter_mm=float(payload.get("puck_diameter_mm", 14.0)),
            puck_height_mm=float(payload.get("puck_height_mm", 6.0)),
            support_diameter_mm=float(payload.get("support_diameter_mm", 7.5)),
            support_height_mm=float(payload.get("support_height_mm", 3.3)),
            cavity_width_mm=float(payload.get("cavity_width_mm", 23.0)),
            cavity_height_mm=float(payload.get("cavity_height_mm", 13.5)),
            iris_widths_mm=tuple(float(v) for v in (payload.get("iris_widths_mm") or [10.0] * max(1, n - 1))),
            iris_thickness_mm=float(payload.get("iris_thickness_mm", 2.0)),
            wall_thickness_mm=float(payload.get("wall_thickness_mm", 3.0)),
            ceramic_er=float(payload.get("er", payload.get("ceramic_er", 36.0))),
            ceramic_tan_d=float(payload.get("tan_d", payload.get("ceramic_tan_d", 0.0001))),
            ceramic_name=str(payload.get("ceramic_name", "ZST (εr=36)")),
            screw_material=str(payload.get("screw_material") or "brass"),
            cross_iris=tuple((int(a), int(b), float(w)) for a, b, w in (payload.get("cross_iris") or ())),
            negative_cross_pairs=tuple((int(a), int(b)) for a, b in (payload.get("negative_cross_pairs") or ())),
        )
        return build_dr_cavity_model(dr_params)

    if kind == "diplexer_manifold":
        from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model

        n_lo = int(payload.get("low_order", 4))
        n_hi = int(payload.get("high_order", 4))
        dip_params = Diplexer3DParams(
            low_order=n_lo,
            high_order=n_hi,
            low_cavity_width_mm=float(payload.get("low_cavity_width_mm", 24.0)),
            high_cavity_width_mm=float(payload.get("high_cavity_width_mm", 20.0)),
            cavity_height_mm=float(payload.get("cavity_height_mm", 28.0)),
            low_rod_diameter_mm=float(payload.get("low_rod_diameter_mm", 6.5)),
            high_rod_diameter_mm=float(payload.get("high_rod_diameter_mm", 5.5)),
            low_rod_lengths_mm=tuple(float(v) for v in (payload.get("low_rod_lengths_mm") or [22.0] * n_lo)),
            high_rod_lengths_mm=tuple(float(v) for v in (payload.get("high_rod_lengths_mm") or [19.0] * n_hi)),
            low_iris_widths_mm=tuple(float(v) for v in (payload.get("low_iris_widths_mm") or [9.0] * (n_lo - 1))),
            high_iris_widths_mm=tuple(float(v) for v in (payload.get("high_iris_widths_mm") or [8.0] * (n_hi - 1))),
            wall_thickness_mm=float(payload.get("wall_thickness_mm", 3.0)),
            iris_thickness_mm=float(payload.get("iris_thickness_mm", 2.0)),
            manifold_length_mm=float(payload.get("manifold_length_mm", 16.0)),
            low_freq_mhz=float(payload.get("low_freq_mhz", 1800.0)),
            high_freq_mhz=float(payload.get("high_freq_mhz", 2100.0)),
        )
        return build_diplexer_manifold_model(dip_params)

    style = _MICROSTRIP_STYLE_MAP.get(kind)
    if style is None:
        raise ValueError(f"Unsupported filter_kind: {kind!r}")

    feed_w = float(payload.get("feed_width_mm", 1.08))
    raw_widths = payload.get("strip_widths_mm")
    raw_feed_mode = str(payload.get("feed_mode") or "").lower()
    if raw_feed_mode in ("tapped", "coupled"):
        eff_feed_mode = raw_feed_mode
    elif style == "coupled_line":
        eff_feed_mode = "tapped" if (raw_widths is not None and len(raw_widths) == n - 1 and n >= 2) else "coupled"
    else:
        eff_feed_mode = "tapped"

    if style == "coupled_line" and eff_feed_mode == "coupled":
        n_sec_default = n + 1
        n_gap_default = n + 1
    elif style == "coupled_line" and eff_feed_mode == "tapped":
        n_sec_default = max(1, n - 1)
        n_gap_default = max(1, n - 1)
    else:
        n_sec_default = n
        n_gap_default = max(1, n - 1)

    widths = tuple(float(v) for v in (raw_widths or [feed_w] * n_sec_default))
    lengths = tuple(float(v) for v in (payload.get("strip_lengths_mm") or [12.0] * n_sec_default))
    gaps = (
        tuple(float(v) for v in (payload.get("gaps_mm") or ()))
        if style in ("stepped_lpf", "radial_stub", "spiral_lc")
        else tuple(float(v) for v in (payload.get("gaps_mm") or [0.45] * n_gap_default))
    )
    ms_params = Microstrip3DParams(
        order=n,
        style=style,  # type: ignore[arg-type]
        substrate_preset=str(payload.get("substrate_preset", "rogers_4350b")),
        substrate_er=float(payload.get("substrate_er", 3.66)),
        substrate_tan_d=float(payload.get("substrate_tan_d", 0.0037)),
        substrate_height_mm=float(payload.get("substrate_height_mm", 0.508)),
        copper_thickness_mm=float(payload.get("copper_thickness_mm", 0.0175)),
        roughness_rq_um=float(payload.get("roughness_rq_um", 0.60)),
        z0_ohm=float(payload.get("z0_ohm", 50.0)),
        strip_widths_mm=widths,
        strip_lengths_mm=lengths,
        gaps_mm=gaps,
        feed_width_mm=feed_w,
        feed_length_mm=float(payload.get("feed_length_mm", 4.0)),
        miter_cut_mm=float(payload.get("miter_cut_mm", 0.0)),
        tap_offset_mm=float(payload["tap_offset_mm"]) if payload.get("tap_offset_mm") is not None else None,
        tap_offset_in_mm=float(payload["tap_offset_in_mm"]) if payload.get("tap_offset_in_mm") is not None else None,
        tap_offset_out_mm=float(payload["tap_offset_out_mm"]) if payload.get("tap_offset_out_mm") is not None else None,
        feed_mode=eff_feed_mode,  # type: ignore[arg-type]
        io_coupled_gap_mm=(
            float(payload["io_coupled_gap_mm"])
            if eff_feed_mode == "coupled" and payload.get("io_coupled_gap_mm") is not None
            else None
        ),
        io_coupled_gap_out_mm=(
            float(payload["io_coupled_gap_out_mm"])
            if eff_feed_mode == "coupled" and payload.get("io_coupled_gap_out_mm") is not None
            else None
        ),
        ground_via_diameter_mm=float(payload.get("ground_via_diameter_mm", 0.30)),
        open_loop_side_mm=float(payload["open_loop_side_mm"]) if payload.get("open_loop_side_mm") is not None else None,
        open_loop_gap_mm=float(payload.get("open_loop_gap_mm", 0.30)),
        cross_coupling_gap_mm=float(payload["cross_coupling_gap_mm"]) if payload.get("cross_coupling_gap_mm") is not None else None,
        cross_coupling_electric=bool(payload.get("cross_coupling_electric", True)),
        cross_coupling_gaps=tuple(
            (int(c[0]), int(c[1]), float(c[2]), bool(c[3]))
            for c in (payload.get("cross_coupling_gaps") or ())
            if isinstance(c, (list, tuple)) and len(c) >= 4
        ),
        shield_enabled=bool(payload.get("shield_enabled", False)),
        shield_air_height_mm=float(payload["shield_air_height_mm"]) if payload.get("shield_air_height_mm") is not None else 6.0,
        radial_angle_deg=float(payload.get("radial_angle_deg", 60.0)),
        radial_butterfly=bool(payload.get("radial_butterfly", True)),
        spiral_shape=(
            "square"
            if str(payload.get("spiral_shape", "t_stub")).lower() == "square"
            else ("octagonal" if str(payload.get("spiral_shape", "t_stub")).lower() == "octagonal" else "t_stub")
        ),
        stages=tuple(dict(s) for s in (payload.get("stages") or ()) if isinstance(s, dict)),
    )
    return build_microstrip_filter_model(ms_params)
