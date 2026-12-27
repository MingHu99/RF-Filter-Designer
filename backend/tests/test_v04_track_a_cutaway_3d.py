"""Track A (v0.4.0) 3D Cutaway, Port Mounting Pads, Z-Tap Bracket Category & Multi-Family Parity Tests."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model  # noqa: E402
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model  # noqa: E402
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model  # noqa: E402
from bridge_em.dxf_export import export_dxf_string  # noqa: E402
from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model  # noqa: E402
from bridge_em.gerber_export import export_pcb_gerber_bundle  # noqa: E402
from bridge_em.siw_3d import Siw3DParams, build_siw_filter_model  # noqa: E402
from bridge_em.step_export import export_step_string  # noqa: E402
from bridge_em.waveguide_3d import CircularWaveguide3DParams, build_circular_waveguide_model  # noqa: E402


def test_inline_interdigital_zx_split_side_wall_not_sealed_and_keeps_port_pads() -> None:
    """A2.1: Inline interdigital (use_zx_split=True) + side_wall opens -Y front wall while keeping port pads."""
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=16.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=5.0,
        rod_lengths_mm=(12.5, 12.8, 12.8, 12.5),
        iris_widths_mm=(9.5, 9.0, 9.5),
        iris_thickness_mm=2.0,
        wall_thickness_mm=3.0,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depths_mm=(1.6, 1.8, 1.8, 1.6),
        tap_heights_mm=(7.5, 7.5),
        port_heights_mm=(5.5, 5.5),
        port_face="side_wall",
        cross_coupling_style="interdigital_inline",
        channel_mode="open_channel",
        post_spacings_mm=(12.0, 12.5, 12.0),
    )
    model = build_coaxial_cavity_model(params)
    assert model.is_watertight
    assert model.metadata["dfm_summary"]["split_plane"] == "ZX"

    front_cut_parts = [p for p in model.parts if p.id.startswith("housing_wall_front")]
    assert len(front_cut_parts) >= 2
    assert all(p.cutaway_hide is True for p in front_cut_parts)

    kept_pads = [p for p in model.parts if p.id.startswith("housing_wall_port_pad_")]
    assert len(kept_pads) >= 2
    assert all(p.cutaway_hide is False and p.category == "housing" for p in kept_pads)
    # Each port mounting collar cluster (lower + upper bore halves) is anchored on z = 0 floor!
    for p_idx in (1, 2):
        pad_cluster = [
            p
            for p in kept_pads
            if p.id == f"housing_wall_port_pad_{p_idx}"
            or p.id.startswith(f"housing_wall_port_pad_{p_idx}_")
        ]
        assert pad_cluster
        assert min(p.bounds_mm[0][2] for p in pad_cluster) == pytest.approx(0.0, abs=1e-5)

    # Tap brackets are tagged with category="bracket"
    brackets = [p for p in model.parts if "_tap_arm_" in p.id]
    assert len(brackets) >= 2
    assert all(p.category == "bracket" for p in brackets)

    step_str = export_step_string(model)
    dxf_str = export_dxf_string(model, three_view=True)
    assert "MANIFOLD_SOLID_BREP" in step_str
    assert "AC1009" in dxf_str


def test_multirow_coaxial_side_wall_cutaway_port_pads_and_bracket_category() -> None:
    """A2.2: U-Folded, Box-Grid, Cul-de-Sac, and CT side_wall layouts keep solid port collars and watertightness."""
    configs: list[tuple[str, CoaxialCavity3DParams]] = [
        # 1. U-Folded N=4
        (
            "u_folded",
            CoaxialCavity3DParams(
                order=4,
                cavity_width_mm=18.0,
                cavity_height_mm=20.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(14.0,) * 4,
                iris_widths_mm=(10.0, 9.5, 10.0),
                iris_thickness_mm=2.0,
                wall_thickness_mm=3.0,
                tuning_screw_depths_mm=(1.5,) * 4,
                tap_heights_mm=(8.5, 8.5),
                port_heights_mm=(5.5, 5.5),
                port_face="side_wall",
                cross_iris=((0, 3, 4.5),),
            ),
        ),
        # 2. Box-Grid N=4 (M[2,3] inactive -> iris_widths_mm[1] == 0.0)
        (
            "box_grid",
            CoaxialCavity3DParams(
                order=4,
                cavity_width_mm=18.0,
                cavity_height_mm=20.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(14.0,) * 4,
                iris_widths_mm=(10.0, 0.0, 10.0),
                iris_thickness_mm=2.0,
                wall_thickness_mm=3.0,
                tuning_screw_depths_mm=(1.5,) * 4,
                tap_heights_mm=(8.5, 8.5),
                port_heights_mm=(5.5, 5.5),
                port_face="side_wall",
                cross_iris=((0, 2, 4.5), (1, 3, 4.5)),
            ),
        ),
        # 3. Cul-de-Sac N=6 (center row [0, 1, 4, 5], top pocket 2, bottom pocket 3)
        (
            "cul_de_sac",
            CoaxialCavity3DParams(
                order=6,
                cavity_width_mm=18.0,
                cavity_height_mm=20.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(14.0,) * 6,
                iris_widths_mm=(10.0, 9.0, 0.0, 0.0, 10.0),
                iris_thickness_mm=2.2,
                wall_thickness_mm=3.0,
                tuning_screw_depths_mm=(1.5,) * 6,
                tap_heights_mm=(8.5, 8.5),
                port_heights_mm=(5.5, 5.5),
                port_face="side_wall",
                cross_iris=((1, 3, 4.5), (1, 4, 5.0), (2, 4, 4.5), (3, 4, 4.5)),
            ),
        ),
        # 4. Cascaded Triplet N=3
        (
            "cascaded_triplet",
            CoaxialCavity3DParams(
                order=3,
                cavity_width_mm=18.0,
                cavity_height_mm=20.0,
                rod_diameter_mm=6.0,
                rod_lengths_mm=(14.0,) * 3,
                iris_widths_mm=(10.0, 10.0),
                iris_thickness_mm=2.0,
                wall_thickness_mm=3.0,
                tuning_screw_depths_mm=(1.5,) * 3,
                tap_heights_mm=(8.5, 8.5),
                port_heights_mm=(5.5, 5.5),
                port_face="side_wall",
                cross_iris=((0, 2, 4.5),),
                tap_style="inductive_loop",
            ),
        ),
    ]

    for expected_layout, cfg in configs:
        mdl = build_coaxial_cavity_model(cfg)
        assert mdl.is_watertight, f"Layout {expected_layout} failed watertightness!"
        assert mdl.metadata["layout"] == expected_layout

        kept_pads = [
            p
            for p in mdl.parts
            if ("_port_pad_" in p.id or "_front_left_pad_" in p.id or "_front_right_pad_" in p.id)
        ]
        assert len(kept_pads) >= 1, f"Layout {expected_layout} missing kept side_wall port mounting collar!"
        assert all(not p.cutaway_hide for p in kept_pads)

        cut_front = [
            p
            for p in mdl.parts
            if (p.id.startswith("housing_wall_front") or p.id.startswith("housing_wing_front_"))
            and "_pad_" not in p.id
        ]
        assert len(cut_front) >= 2
        assert all(p.cutaway_hide for p in cut_front)

        brackets = [p for p in mdl.parts if "_tap_arm_" in p.id or "_loop_bracket_" in p.id]
        assert len(brackets) >= 2
        assert all(p.category == "bracket" for p in brackets)

        assert "AC1009" in export_dxf_string(mdl, three_view=True)


def test_circular_wg_siw_bandstop_diplexer_and_folded_dr_cutaway_upgrades() -> None:
    """A2.4: Circular WG split barrel, SIW top copper cutaway, Bandstop odd/even cutaway, Diplexer & DR split dividers."""
    # 1. Circular Waveguide: kept 280-deg barrel + removable 80-deg _cut barrel, zero floating screws
    cwg_params = CircularWaveguide3DParams(
        order=2,
        radius_mm=11.0,
        cavity_lengths_mm=(18.0, 18.0),
        iris_diameters_mm=(9.5, 8.0, 9.5),
        dual_mode=True,
    )
    cwg = build_circular_waveguide_model(cwg_params)
    assert cwg.is_watertight
    cwg_map = {p.id: p for p in cwg.parts}
    r_out = cwg_params.radius_mm + cwg_params.wall_thickness_mm
    for k in (1, 2):
        kept_b = cwg_map[f"wg_circ_cav_{k}_barrel"]
        cut_b = cwg_map[f"wg_circ_cav_{k}_barrel_cut"]
        assert kept_b.cutaway_hide is False
        assert cut_b.cutaway_hide is True
        # Kept barrel reaches full +Z (tuner_v), +Y (tuner_h), and -Z (cradle base) -> zero floating air gap!
        assert kept_b.bounds_mm[1][2] == pytest.approx(r_out, abs=1e-4)
        assert kept_b.bounds_mm[1][1] == pytest.approx(r_out, abs=1e-4)
        assert kept_b.bounds_mm[0][2] == pytest.approx(-r_out, abs=1e-4)
    assert "MANIFOLD_SOLID_BREP" in export_step_string(cwg)

    # 2. SIW: siw_cavity_top_* marked cutaway_hide=True, substrate translucent, Gerber & STEP valid
    siw = build_siw_filter_model(
        Siw3DParams(
            order=2,
            cavity_shape="rectangular",
            layout="inline",
            feed_type="microstrip_taper",
            substrate_preset="ro5880",
            substrate_er=2.2,
            substrate_tan_d=0.0009,
            substrate_height_mm=0.508,
            copper_thickness_mm=0.035,
            via_diameter_mm=0.5,
            via_pitch_mm=0.95,
            cavities=((-6.0, 0.0, 10.5, 11.0), (6.0, 0.0, 10.5, 11.0)),
            iris_apertures=((0, 1, 4.6), (1, 2, 4.2), (2, 3, 4.6)),
            feed_width_mm=1.54,
            feed_length_mm=3.5,
            taper_width_mm=2.8,
            taper_length_mm=4.0,
        )
    )
    assert siw.is_watertight
    siw_tops = [p for p in siw.parts if p.id.startswith("siw_cavity_top_")]
    assert len(siw_tops) == 2
    assert all(p.cutaway_hide is True for p in siw_tops)
    sub_part = next(p for p in siw.parts if p.id == "dielectric_substrate")
    assert sub_part.opacity == pytest.approx(0.78, abs=1e-4)
    assert len(export_pcb_gerber_bundle(siw)["files"]) >= 4

    # 3. Bandstop coax_notch: BOTH odd (+Y) and even (-Y) cavities cut open side walls & lids
    bs = build_bandstop_model(
        Bandstop3DParams(order=4, style="coax_notch", center_freq_mhz=2400.0, stopband_bw_mhz=80.0)
    )
    assert bs.is_watertight
    bs_map = {p.id: p for p in bs.parts}
    for k in (1, 2, 3, 4):
        assert bs_map[f"bs_cav_{k}_wall_l"].cutaway_hide is True
        assert bs_map[f"bs_cav_{k}_wall_r"].cutaway_hide is True

    # 4. Diplexer & U-Folded DR: split central divider/wall exposes rear channel in cutaway
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=2,
            high_order=2,
            low_cavity_width_mm=18.0,
            high_cavity_width_mm=14.0,
            cavity_height_mm=18.0,
            low_rod_diameter_mm=5.5,
            high_rod_diameter_mm=4.2,
            low_rod_lengths_mm=(13.0, 13.0),
            high_rod_lengths_mm=(10.0, 10.0),
            low_iris_widths_mm=(8.5,),
            high_iris_widths_mm=(6.5,),
        )
    )
    assert dip.is_watertight
    dip_map = {p.id: p for p in dip.parts}
    assert dip_map["diplexer_wall_divider"].cutaway_hide is False
    assert dip_map["diplexer_wall_divider_upper"].cutaway_hide is True
    assert dip_map["diplexer_wall_divider"].bounds_mm[1][2] < 6.0

    dr = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=6,
            puck_diameter_mm=12.0,
            puck_height_mm=5.2,
            support_diameter_mm=6.0,
            support_height_mm=3.5,
            cavity_width_mm=20.0,
            cavity_height_mm=14.0,
            iris_widths_mm=(8.0, 7.5, 7.2, 7.5, 8.0),
            cross_iris=((1, 4, 4.5),),
        )
    )
    assert dr.is_watertight
    dr_map = {p.id: p for p in dr.parts}
    assert dr_map["dr_center_wall_1"].cutaway_hide is False
    assert dr_map["dr_center_wall_1_upper"].cutaway_hide is True
