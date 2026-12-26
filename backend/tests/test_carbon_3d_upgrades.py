"""Regression suite for Carbon v0.2.0 3D CAD, STEP AP214, Cutaway, Fastener, and Bridge Schema upgrades."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model
from bridge_em.coax_params import CoaxialCavity3DParams
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
from bridge_em.geometry_3d import build_coaxial_cavity_model
from bridge_em.microstrip_3d import Microstrip3DParams, build_microstrip_filter_model
from bridge_em.primitives_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    FilterKind,
    PolygonPrismPrimitive3D,
    _compute_model_bbox,
    _make_part,
)
from bridge_em.server import GeometryBuildRequest, SimulateJobRequest, app as bridge_app
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from bridge_em.step_export import export_step_string
from bridge_em.waveguide_3d import (
    CircularWaveguide3DParams,
    WaveguideIris3DParams,
    build_circular_waveguide_model,
    build_waveguide_iris_model,
)


def _aabb(part: Any) -> tuple[float, float, float, float, float, float]:
    bmin, bmax = part.bounds_mm
    return (bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])


def _overlap_vol(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
) -> float:
    ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    oz = max(0.0, min(a[5], b[5]) - max(a[4], b[4]))
    return ox * oy * oz


def test_step_export_excludes_air_vacuum_and_annotation_parts() -> None:
    """Deliverable 1: STEP AP214 must never export siw_cross_slot_* ('air'/'vacuum'/'annotation') as solid B-Rep plugs."""
    cm_cq = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        topology="cq",
        transmission_zeros=[-1.6j, 1.6j],
    ).matrix
    # Force negative capacitive cross-coupling M14 < 0 so top-metal siw_cross_slot_1 (material='air') is emitted
    mat_neg = cm_cq.matrix.copy()
    mat_neg[1, 4] = mat_neg[4, 1] = -abs(float(cm_cq.matrix[1, 4]))
    cm_neg = type(cm_cq)(
        order=cm_cq.order,
        topology=cm_cq.topology,
        matrix=mat_neg,
        node_labels=cm_cq.node_labels,
    )
    siw_synth = synthesize_siw_filter(
        cm_neg,
        center_freq_mhz=10_000.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_5880",
    )
    siw_model = build_siw_filter_model(siw_params_from_synth(siw_synth))
    assert siw_model.is_watertight
    assert any(p.id.startswith("siw_cross_slot_") and p.material == "air" for p in siw_model.parts)

    step_native = export_step_string(siw_model, use_cadquery=False)
    assert "ISO-10303-21;" in step_native
    assert "siw_cross_slot_" not in step_native
    assert "siw_cavity_top_1" in step_native
    assert "dielectric_substrate" in step_native

    step_default = export_step_string(siw_model, use_cadquery=True)
    assert "siw_cross_slot_" not in step_default

    # Verify case-insensitive / whitespace-padded ' Air ', 'VACUUM', 'annotation' filtering
    solid = _make_part(
        part_id="solid_copper_block",
        name="Solid Copper",
        category="housing",
        material="copper",
        color="#d97706",
        primitives=[BoxPrimitive3D(0.0, 0.0, 0.0, 4.0, 4.0, 2.0)],
    )
    non_solids = [
        _make_part(
            part_id=f"skip_{idx}",
            name=f"Skip {mat}",
            category="iris_wall",
            material=mat,
            color="#38bdf8",
            primitives=[BoxPrimitive3D(1.0, 1.0, 2.0, 2.0, 2.0, 3.0)],
        )
        for idx, mat in enumerate((" Air ", "VACUUM", "annotation\n"), start=1)
    ]
    all_parts = (solid, *non_solids)
    synth_mdl = Filter3DModel(
        filter_kind="siw_cavity",
        order=2,
        parts=all_parts,
        bounding_box_mm=_compute_model_bbox(all_parts),
    )
    step_filtered = export_step_string(synth_mdl, use_cadquery=False)
    assert "solid_copper_block" in step_filtered
    for ns in non_solids:
        assert ns.id not in step_filtered


def test_dr_bandstop_and_diplexer_perforated_lids_and_cutaway_visible_tuners() -> None:
    """Deliverable 2: DR, Bandstop, and Diplexer tuners stay visible in Cutaway and pass through perforated lids with hex locknuts."""
    # 1. Inline & U-Folded Dielectric Resonator
    for cross_iris in ((), ((0, 3, 7.5),)):
        dr = build_dr_cavity_model(
            DielectricResonator3DParams(
                order=4,
                puck_diameter_mm=14.0,
                puck_height_mm=6.0,
                support_diameter_mm=7.5,
                support_height_mm=3.3,
                cavity_width_mm=23.0,
                cavity_height_mm=14.5,
                iris_widths_mm=(10.0, 8.5, 10.0),
                wall_thickness_mm=3.0,
                cross_iris=cross_iris,
            )
        )
        assert dr.is_watertight
        lid_parts = [p for p in dr.parts if p.id.startswith("dr_housing_lid")]
        assert len(lid_parts) >= 8  # Perforated 2D BSP lid sections around 4 circular screw bores
        assert all(p.cutaway_hide is True and p.category == "lid" for p in lid_parts)

        discs = [p for p in dr.parts if p.id.startswith("dr_tuner_disc_")]
        stems = [p for p in dr.parts if p.id.startswith("dr_tuner_stem_")]
        assert len(discs) == 4 and len(stems) == 4
        assert all(p.cutaway_hide is False for p in discs)
        assert all(p.cutaway_hide is False for p in stems)
        for st in stems:
            assert any(isinstance(pr, PolygonPrismPrimitive3D) for pr in st.primitives)
            assert st.bounds_mm[1][2] > 14.5 + 3.0 + 0.5  # Extends cleanly above outer lid face

    # 2. Bandstop Coax Notch
    bs = build_bandstop_model(
        Bandstop3DParams(order=4, style="coax_notch", center_freq_mhz=2400.0, stopband_bw_mhz=80.0)
    )
    assert bs.is_watertight
    bs_screws = [p for p in bs.parts if p.id.startswith("bs_tuning_screw_")]
    assert len(bs_screws) == 4
    assert all(p.cutaway_hide is False for p in bs_screws)
    for k in range(1, 5):
        cav_lids = [p for p in bs.parts if p.id.startswith(f"bs_cav_{k}_lid")]
        assert len(cav_lids) == 2  # Perforated left/right circular-bore sub-panels
        assert all(p.cutaway_hide is True for p in cav_lids)
        sc = next(p for p in bs_screws if p.id == f"bs_tuning_screw_{k}")
        assert any(isinstance(pr, PolygonPrismPrimitive3D) for pr in sc.primitives)
        assert sc.bounds_mm[1][2] > cav_lids[0].bounds_mm[1][2] + 0.4

    # 3. 3-Port Coaxial Manifold Diplexer
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=3,
            high_order=2,
            low_cavity_width_mm=22.0,
            high_cavity_width_mm=18.0,
            cavity_height_mm=26.0,
            low_rod_diameter_mm=6.0,
            high_rod_diameter_mm=5.0,
            low_rod_lengths_mm=(20.0, 20.0, 20.0),
            high_rod_lengths_mm=(17.0, 17.0),
            low_iris_widths_mm=(8.5, 8.5),
            high_iris_widths_mm=(7.5,),
            wall_thickness_mm=3.0,
        )
    )
    assert dip.is_watertight
    dip_lids = [p for p in dip.parts if p.id.startswith("dip_housing_lid")]
    assert len(dip_lids) >= 10  # 5 screw bores -> 10 watertight BSP sub-panels
    assert all(p.cutaway_hide is True and p.category == "lid" for p in dip_lids)
    lo_screws = [p for p in dip.parts if p.id.startswith("dip_low_tuning_screw_")]
    hi_screws = [p for p in dip.parts if p.id.startswith("dip_high_tuning_screw_")]
    assert len(lo_screws) == 3 and len(hi_screws) == 2
    for sc in (*lo_screws, *hi_screws):
        assert sc.category == "tuning_screw"
        assert sc.cutaway_hide is False
        assert any(isinstance(pr, PolygonPrismPrimitive3D) for pr in sc.primitives)
        assert sc.bounds_mm[1][2] > 26.0 + 3.0 + 0.5
        # Strictly clear of all resonator rods
        for res in (p for p in dip.parts if p.category == "resonator"):
            assert _overlap_vol(_aabb(sc), _aabb(res)) == 0.0


def test_cutaway_front_walls_on_cul_de_sac_triplet_ct_and_shielded_microstrip() -> None:
    """Deliverable 2: cul_de_sac, triplet_ct, and shielded microstrip mark front wall cutaway_hide=True."""
    # 1. Cul-de-Sac (N=4: R1-R2, R1-R3, R1-R4, R2-R4, R3-R4, zero R2-R3)
    cds = build_coaxial_cavity_model(
        CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=20.0,
            cavity_height_mm=24.0,
            rod_diameter_mm=5.6,
            rod_lengths_mm=(18.0,) * 4,
            iris_widths_mm=(8.0, 0.0, 8.0),
            cross_iris=((0, 2, 7.0), (0, 3, 5.5), (1, 3, 7.0)),
            tap_heights_mm=(6.0, 6.0),
        )
    )
    assert cds.is_watertight
    assert cds.metadata["layout"] == "cul_de_sac"
    cds_front = [p for p in cds.parts if p.id.startswith("housing_wall_front")]
    assert cds_front and all(p.cutaway_hide is True for p in cds_front)

    # 2. Cascaded Triplet CT (N=3 with cross 1-3)
    ct = build_coaxial_cavity_model(
        CoaxialCavity3DParams(
            order=3,
            cavity_width_mm=20.0,
            cavity_height_mm=24.0,
            rod_diameter_mm=5.6,
            rod_lengths_mm=(18.0,) * 3,
            iris_widths_mm=(8.0, 8.0),
            cross_iris=((0, 2, 5.5),),
            tap_heights_mm=(6.0, 6.0),
        )
    )
    assert ct.is_watertight
    assert ct.metadata["layout"] == "cascaded_triplet"
    ct_front = [p for p in ct.parts if p.id.startswith("housing_wall_front")]
    assert ct_front and all(p.cutaway_hide is True for p in ct_front)

    # 3. Shielded Microstrip
    ms = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="hairpin",
            strip_widths_mm=(1.1, 1.1, 1.1),
            strip_lengths_mm=(18.0, 18.0, 18.0),
            gaps_mm=(0.45, 0.45),
            shield_enabled=True,
            shield_air_height_mm=6.0,
        )
    )
    assert ms.is_watertight
    by_id = {p.id: p for p in ms.parts}
    assert by_id["shield_wall_front"].cutaway_hide is True
    assert by_id["shield_wall_back"].cutaway_hide is False


def test_waveguide_folded_metadata_flush_seating_and_circular_tuner_zero_overlap() -> None:
    """Deliverable 2: WG cross probe cutaway, negative_cross_pairs metadata, flush dowels/bolts/cradle, split circular tuners."""
    # 1. Folded rectangular WG with negative cross-coupling probe
    wg_folded = build_waveguide_iris_model(
        WaveguideIris3DParams(
            order=4,
            a_mm=22.86,
            b_mm=10.16,
            cavity_lengths_mm=(16.0, 16.5, 16.5, 16.0),
            iris_widths_mm=(10.2, 8.0, 7.2, 8.0, 10.2),
            cross_iris=((0, 3, 5.2),),
            negative_cross_pairs=((0, 3),),
        )
    )
    assert wg_folded.is_watertight
    assert wg_folded.metadata["negative_cross_pairs"] == [[0, 3]]
    probe = next(p for p in wg_folded.parts if p.id == "wg_cross_cap_probe_1_4")
    assert probe.cutaway_hide is False

    # 2. Inline rectangular WG dowels seated flush against flange outer faces (zero 0.02 mm gap)
    wg_in = build_waveguide_iris_model(
        WaveguideIris3DParams(
            order=3,
            a_mm=22.86,
            b_mm=10.16,
            cavity_lengths_mm=(16.0, 16.5, 16.0),
            iris_widths_mm=(10.2, 8.0, 8.0, 10.2),
        )
    )
    assert wg_in.is_watertight
    by_wg = {p.id: p for p in wg_in.parts}
    fl1_x0 = by_wg["wg_port1_flange_top"].bounds_mm[0][0]
    fl2_x1 = by_wg["wg_port2_flange_top"].bounds_mm[1][0]
    assert by_wg["wg_port1_dowel"].bounds_mm[1][0] == pytest.approx(fl1_x0, abs=1e-9)
    assert by_wg["wg_port2_dowel"].bounds_mm[0][0] == pytest.approx(fl2_x1, abs=1e-9)

    # 3. Circular WG dual-mode: split tuners clear barrel [r_in, r_out], flush bolts & cradle
    r_in = 11.5
    tw = 2.0
    r_out = r_in + tw
    cwg = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=3,
            radius_mm=r_in,
            cavity_lengths_mm=(18.0, 18.5, 18.0),
            iris_diameters_mm=(10.5, 8.2, 8.2, 10.5),
            wall_thickness_mm=tw,
            dual_mode=True,
        )
    )
    assert cwg.is_watertight
    by_c = {p.id: p for p in cwg.parts}

    # Concave 36-gon cradle saddle wraps lower barrel arc (-r_out at nadir, rising symmetrically along outer barrel)
    cradle_b = by_c["wg_circ_cradle_base"].bounds_mm
    assert cradle_b[0][2] < -r_out
    assert -r_out < cradle_b[1][2] < 0.0

    # Port 1 & Port 2 bolts seated flush on flange outer faces
    cfl1_x0 = by_c["wg_circ_port1_flange"].bounds_mm[0][0]
    cfl2_x1 = by_c["wg_circ_port2_flange"].bounds_mm[1][0]
    for b_idx in range(1, 5):
        assert by_c[f"wg_circ_port1_bolt_{b_idx}"].bounds_mm[1][0] == pytest.approx(cfl1_x0, abs=1e-9)
        assert by_c[f"wg_circ_port2_bolt_{b_idx}"].bounds_mm[0][0] == pytest.approx(cfl2_x1, abs=1e-9)

    # Every tuner_v and tuner_h is split cleanly into inner (< r_in) and outer (>= r_out) cylinders
    r_in_poly = r_in * math.cos(math.pi / 36.0)
    for k in range(1, 4):
        for suffix, ax in (("v", "z"), ("h", "y")):
            tuner = by_c[f"wg_circ_cav_{k}_tuner_{suffix}"]
            assert len(tuner.primitives) == 2
            p_in, p_out = tuner.primitives
            assert isinstance(p_in, CylinderPrimitive3D) and isinstance(p_out, CylinderPrimitive3D)
            assert p_in.axis == ax and p_out.axis == ax
            ax_i = 2 if ax == "z" else 1
            in_end = p_in.center_start[ax_i] + p_in.length
            # Rim of inner cylinder stays strictly inside 36-gon barrel inner wall
            assert math.hypot(in_end, p_in.radius) <= r_in_poly + 1e-7
            # Base of outer cylinder sits flush on r_out (every off-axis point >= r_out)
            assert p_out.center_start[ax_i] == pytest.approx(r_out, abs=1e-9)


def test_coaxial_fasteners_flush_seated_realistic_heads_and_zero_air_gap() -> None:
    """Deliverable 3: Coaxial lid bolts have 0.0 mm air gap and realistic cap heads (>= 0.35 mm, not 0.035 mm)."""
    mdl = build_coaxial_cavity_model(
        CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=22.0,
            cavity_height_mm=26.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=(19.0, 19.2, 19.2, 19.0),
            iris_widths_mm=(9.0, 7.0, 9.0),
            wall_thickness_mm=4.0,
            tuning_screw_depths_mm=(0.0, 0.0, 0.0, 0.0),
            tap_heights_mm=(7.5, 7.5),
        )
    )
    assert mdl.is_watertight
    lid_top_z = 26.0 + 4.0
    bolts = [p for p in mdl.parts if p.id.startswith("lid_bolt_")]
    assert len(bolts) >= 6
    for b_part in bolts:
        bmin, bmax = b_part.bounds_mm
        # Zero 2 um floating gap: seated 100% flush on lid outer top surface z = 30.0
        assert bmin[2] == pytest.approx(lid_top_z, abs=1e-9)
        # Realistic socket/button cap head height (no longer 0.035 mm wafer!)
        assert (bmax[2] - bmin[2]) >= 0.45
    # Core RF/housing bounding box remains exact without fastener inflation
    assert mdl.bounding_box_mm[1][2] == pytest.approx(lid_top_z, abs=1e-6)


def test_standalone_bridge_schema_sync_all_filter_kinds_and_siw_layouts() -> None:
    """Deliverable 4: FilterKind & standalone bridge_em.server support waveguide_circular, bandstop_notch, box_grid, cul_de_sac."""
    all_kinds = set(get_args(FilterKind))
    for expected in (
        "coaxial_cavity",
        "siw_cavity",
        "waveguide_iris",
        "waveguide_circular",
        "bandstop_notch",
        "dielectric_resonator",
        "diplexer_manifold",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
    ):
        assert expected in all_kinds

    # Validate Pydantic schemas accept new filter kinds & SIW layouts
    req_cwg = GeometryBuildRequest(filter_kind="waveguide_circular", order=3)
    assert req_cwg.filter_kind == "waveguide_circular"
    req_siw_bg = GeometryBuildRequest(filter_kind="siw_cavity", siw_layout="box_grid", order=4)
    assert req_siw_bg.siw_layout == "box_grid"
    req_siw_cds = GeometryBuildRequest(filter_kind="siw_cavity", siw_layout="cul_de_sac", order=4)
    assert req_siw_cds.siw_layout == "cul_de_sac"
    sim_bs = SimulateJobRequest(filter_kind="bandstop_notch", solver="surrogate")
    assert sim_bs.filter_kind == "bandstop_notch"

    # Exercise standalone bridge_em FastAPI endpoints end-to-end
    b_client = TestClient(bridge_app)
    r_cwg = b_client.post(
        "/geometry/build",
        json={"filter_kind": "waveguide_circular", "order": 3, "radius_mm": 11.5, "dual_mode": True},
    )
    assert r_cwg.status_code == 200, r_cwg.text
    assert r_cwg.json()["filter_kind"] == "waveguide_circular"
    assert r_cwg.json()["watertight"] is True
    # Confirm coaxial wall_thickness_mm=4.0 default did NOT overwrite circular WG default (2.0 mm)!
    assert r_cwg.json()["metadata"]["wall_thickness_mm"] == pytest.approx(2.0)

    r_bs = b_client.post(
        "/geometry/build",
        json={"filter_kind": "bandstop_notch", "order": 3, "style": "microstrip_stub"},
    )
    assert r_bs.status_code == 200, r_bs.text
    assert r_bs.json()["filter_kind"] == "bandstop_notch"
    assert r_bs.json()["watertight"] is True
    assert r_bs.json()["metadata"]["substrate_er"] == pytest.approx(3.55)

    r_siw = b_client.post(
        "/geometry/build",
        json={"filter_kind": "siw_cavity", "order": 4, "siw_layout": "box_grid"},
    )
    assert r_siw.status_code == 200, r_siw.text
    assert r_siw.json()["metadata"]["layout"] == "box_grid"
