"""Comprehensive regression tests for all 15 Carbon 3D Calculation Audit fixes (4 P0 + 7 P1 + 4 P2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.core.coax_loading import TopDielectricRingSpec
from app.core.dimension import recommend_coaxial_screw_adjustment
from app.core.opt import build_initial_physical_design, run_em_calibration_wizard, run_space_mapping
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.services.em_bridge_client import generate_solver_scripts
from app.services.geometry_resolver import resolve_geometry_payload
from app.services.hfss_auto_asm import build_asm_variable_plan
from app.schemas import Geometry3DRequest
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.coax_params import CoaxialCavity3DParams
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
from bridge_em.geometry_3d import build_coaxial_cavity_model
from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script
from bridge_em.hfss_scripts import build_openems_palace_bundle, build_pyaedt_hfss_script
from bridge_em.microstrip_3d import Microstrip3DParams, build_microstrip_filter_model
from bridge_em.opensource_runner import launch_opensource_em_job, prepare_openems_palace_bundle
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from bridge_em.waveguide_3d import (
    WaveguideIris3DParams,
    build_native_waveguide_hfss_script,
    build_waveguide_iris_model,
)


# ---------------------------------------------------------------------------
# P0-1: Waveguide HFSS bootstrap/routing + Palace WavePort + openEMS RectWGPort + pyAEDT
# ---------------------------------------------------------------------------


def test_p0_1_waveguide_ports_across_hfss_palace_openems_and_pyaedt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "wg_os"))
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    wg_synth = synthesize_waveguide_iris_filter(cm, center_freq_mhz=10000.0, bandwidth_mhz=300.0)
    wg_params = WaveguideIris3DParams(
        order=4,
        a_mm=float(wg_synth["a_mm"]),
        b_mm=float(wg_synth["b_mm"]),
        cavity_lengths_mm=tuple(float(v) for v in wg_synth["cavity_lengths_mm"]),
        iris_widths_mm=tuple(float(v) for v in wg_synth["iris_widths_mm"]),
        iris_thickness_mm=float(wg_synth["iris_thickness_mm"]),
    )
    mdl = build_waveguide_iris_model(wg_params)
    assert mdl.is_watertight
    assert len(mdl.metadata["port_specs"]) == 2
    assert mdl.metadata["port_specs"][0]["kind"] == "waveguide_rect"

    # Native waveguide HFSS script has standalone ScriptEnv + COM attach + status writer
    native_py = build_native_waveguide_hfss_script(
        wg_params,
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        status_path="hfss_status.json",
    )
    assert 'ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")' in native_py
    assert "_write_status" in native_py
    compile(native_py, "<wg_native_hfss>", "exec")

    # Open-source EM launch (Palace WavePort + openEMS AddRectWaveGuidePort)
    res = launch_opensource_em_job(
        solver="palace",
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        geometry_payload={
            "filter_kind": "waveguide_iris",
            "order": 4,
            "a_mm": float(wg_synth["a_mm"]),
            "b_mm": float(wg_synth["b_mm"]),
            "cavity_lengths_mm": [float(v) for v in wg_synth["cavity_lengths_mm"]],
            "iris_widths_mm": [float(v) for v in wg_synth["iris_widths_mm"]],
            "iris_thickness_mm": float(wg_synth["iris_thickness_mm"]),
        },
        dry_run_export_only=True,
    )
    job_dir = Path(res["workdir"])
    pal = json.loads((job_dir / "palace_config.json").read_text(encoding="utf-8"))
    assert "WavePort" in pal["Boundaries"]
    assert "LumpedPort" not in pal["Boundaries"]
    assert [p["Mode"] for p in pal["Boundaries"]["WavePort"]] == [1, 1]
    oems_py = (job_dir / "run_openems.py").read_text(encoding="utf-8")
    assert "AddRectWaveGuidePort" in oems_py
    assert '"TE10"' in oems_py
    compile(oems_py, "<wg_openems_py>", "exec")

    # pyAEDT script creates rectangular WavePorts for waveguide_iris
    pyaedt_wg = build_pyaedt_hfss_script(
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        design_dict={"a_mm": float(wg_synth["a_mm"]), "b_mm": float(wg_synth["b_mm"])},
    )
    assert 'FILTER_KIND == "waveguide_iris"' in pyaedt_wg
    assert "AssignWavePort" in pyaedt_wg


# ---------------------------------------------------------------------------
# P0-2: SIW coax_probe bottom -Z coaxial launch in 3D CAD, Palace, and openEMS
# ---------------------------------------------------------------------------


def test_p0_2_siw_coax_probe_opensource_em_coax_ports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "siw_probe_os"))
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    siw = synthesize_siw_filter(
        cm,
        center_freq_mhz=10000.0,
        bandwidth_mhz=500.0,
        substrate_preset="rogers_5880",
        feed_type="coax_probe",
    )
    mdl = build_siw_filter_model(siw_params_from_synth(siw))
    assert mdl.is_watertight
    pids = {p.id for p in mdl.parts}
    assert "port1_coax_ptfe" in pids and "port1_coax_barrel" in pids
    assert mdl.metadata["port_specs"][0]["kind"] == "coax_probe"
    assert mdl.metadata["port_specs"][0]["axis"] == "z"

    bundle, *_ = prepare_openems_palace_bundle(
        filter_kind="siw_cavity",
        center_freq_mhz=10000.0,
        bandwidth_mhz=500.0,
        geometry_payload={
            "filter_kind": "siw_cavity",
            "matrix": cm.matrix.tolist(),
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 500.0,
            "substrate_preset": "rogers_5880",
            "siw_feed_type": "coax_probe",
        },
    )
    pal = json.loads(bundle["palace_json"])
    # Bottom coax probe MUST use coaxial "+R" LumpedPort, NOT planar "+Z" inside the probe!
    assert pal["Boundaries"]["LumpedPort"][0]["Direction"] == "+R"
    assert pal["Boundaries"]["LumpedPort"][1]["Direction"] == "+R"
    # Must NOT create bogus interior p1_rect planar microstrip sheet!
    assert "p1_rect = news;" not in bundle["gmsh_geo"]
    # openEMS radial excitation perpendicular to Z-axis coax probe -> exc_dir = 'x'
    assert "'x'" in bundle["openems_py"]
    compile(bundle["openems_py"], "<siw_coax_probe_oems>", "exec")


# ---------------------------------------------------------------------------
# P0-3: Diplexer T-branch BooleanUnion air domain, DR trim, & per-port multi-axis
# ---------------------------------------------------------------------------


def test_p0_3_diplexer_t_union_domain_dr_trim_and_multiaxis_ports() -> None:
    dip_params = Diplexer3DParams(
        low_order=4,
        high_order=3,
        low_freq_mhz=1950.0,
        high_freq_mhz=2140.0,
        low_cavity_width_mm=20.0,
        high_cavity_width_mm=18.0,
        cavity_height_mm=26.0,
        low_rod_diameter_mm=5.5,
        high_rod_diameter_mm=5.0,
        low_rod_lengths_mm=(21.0, 21.0, 21.0, 21.0),
        high_rod_lengths_mm=(19.0, 19.0, 19.0),
        low_iris_widths_mm=(8.0, 7.0, 8.0),
        high_iris_widths_mm=(7.5, 7.5),
    )
    dip_mdl = build_diplexer_manifold_model(dip_params)
    assert dip_mdl.is_watertight
    assert len(dip_mdl.metadata["domain_boxes_mm"]) == 3

    bundle_dip, _, _, m_parts, d_grps, _ = prepare_openems_palace_bundle(
        filter_kind="diplexer_manifold",
        center_freq_mhz=2045.0,
        bandwidth_mhz=250.0,
        geometry_payload={
            "filter_kind": "diplexer_manifold",
            "low_order": 4,
            "high_order": 3,
            "low_freq_mhz": 1950.0,
            "high_freq_mhz": 2140.0,
            "low_bw_mhz": 60.0,
            "high_bw_mhz": 60.0,
        },
    )
    # Non-convex T-junction uses 3-box BooleanUnion so Port 3 sits strictly on exterior boundary!
    assert "BooleanUnion" in bundle_dip["gmsh_geo"]
    assert "air_box_0" in bundle_dip["gmsh_geo"] and "air_box_2" in bundle_dip["gmsh_geo"]
    # External overhanging SMA barrels are stripped
    assert not any("barrel" in p.id.lower() for p in m_parts)

    # Multi-axis ports (Port 1 along X, Port 2 along Y, Port 3 along Z): each keeps its own excitation axis!
    multi_ax = build_openems_palace_bundle(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        port_specs=[
            {"center_mm": [-20.0, 0.0, 10.0], "axis": "x", "sign": -1.0, "diel_radius_mm": 2.0, "pin_radius_mm": 0.6},
            {"center_mm": [0.0, 15.0, 10.0], "axis": "y", "sign": 1.0, "diel_radius_mm": 2.0, "pin_radius_mm": 0.6},
            {"center_mm": [10.0, 0.0, 0.0], "axis": "z", "sign": -1.0, "diel_radius_mm": 2.0, "pin_radius_mm": 0.6},
        ],
    )
    assert "'z'" in multi_ax["openems_py"] and "'x'" in multi_ax["openems_py"]
    assert 'Name="port_resist_1"' in multi_ax["openems_xml"]
    assert 'Name="port_resist_3"' in multi_ax["openems_xml"]
    # Port 3 (axis=z) gets Direction="0" (x-radial), while Port 1 (axis=x) gets Direction="2" (z-radial)
    assert 'Name="port_resist_1" R="50" Direction="2"' in multi_ax["openems_xml"]
    assert 'Name="port_resist_3" R="50" Direction="0"' in multi_ax["openems_xml"]


# ---------------------------------------------------------------------------
# P0-4, P1-1, P1-2, P1-4: Top-Dielectric Stage 3 Auto-ASM, Cal/SM, CME Screw, & Bridge
# ---------------------------------------------------------------------------


def test_p0_4_auto_asm_bounds_respect_top_dielectric_thickness_and_bore() -> None:
    # design_screwless: cav_h=15.0, top_diel_t=2.0 -> rod_hi MUST stay <= 15.0 - 2.0 - 0.12 = 12.88 mm!
    plan_design = build_asm_variable_plan(
        order=3,
        cavity_w=16.0,
        cavity_h=15.0,
        rod_d=4.5,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[11.0, 11.0, 11.0],
        screw_depths=[0.0, 0.0, 0.0],
        iris_widths=[6.0, 6.0],
        iris_screw_depths=[0.0, 0.0],
        tap_heights=(4.0, 4.0),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=False,
        top_diel_enabled=True,
        top_diel_thickness_mm=2.0,
        top_diel_id_mm=0.0,
    )
    rod_vars = [v for v in plan_design if v.kind == "rod"]
    assert rod_vars
    for rv in rod_vars:
        assert rv.hi <= 15.0 - 2.0 - 0.12 + 1e-6

    # screw_tune with SOLID disk (id_mm = 0.0): max_sd MUST stop above ceramic top (15 - 11 - 2 = 2 mm)!
    plan_screw = build_asm_variable_plan(
        order=3,
        cavity_w=16.0,
        cavity_h=15.0,
        rod_d=4.5,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[11.0, 11.0, 11.0],
        screw_depths=[0.5, 0.5, 0.5],
        iris_widths=[6.0, 6.0],
        iris_screw_depths=[0.0, 0.0],
        tap_heights=(4.0, 4.0),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="screw_tune",
        half_symmetry=False,
        top_diel_enabled=True,
        top_diel_thickness_mm=2.0,
        top_diel_id_mm=0.0,
    )
    screw_vars = [v for v in plan_screw if v.kind == "screw"]
    assert screw_vars
    for sv in screw_vars:
        assert sv.hi <= 15.0 - 11.0 - 2.0 - 0.35 + 1e-6


def test_p1_1_p1_2_top_diel_calibration_space_mapping_resolver_and_cme_screw() -> None:
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    td = TopDielectricRingSpec(enabled=True, preset="zst_36", er=36.0, tan_d=0.0005, thickness_mm=2.5, inner_diameter_mm=0.0)

    # Compact cavity height (35.35 mm at 1800 MHz) that WOULD fail under pure-air solver (rod > 35.35 mm)
    des = build_initial_physical_design(
        cm,
        center_freq_mhz=1800.0,
        bandwidth_mhz=80.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=35.35,
        top_diel=td,
    )
    assert max(des.resonator_lengths_mm) + td.thickness_mm < 35.35 - 0.12

    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=1800.0,
        bandwidth_mhz=80.0,
        filter_kind="coaxial_cavity",
        cavity_width_mm=24.0,
        cavity_height_mm=35.35,
        top_diel=td,
    )
    assert cal.estimated_qu > 100.0
    sm = run_space_mapping(
        cm,
        center_freq_mhz=1800.0,
        bandwidth_mhz=80.0,
        filter_kind="coaxial_cavity",
        max_iterations=2,
        cavity_width_mm=24.0,
        cavity_height_mm=35.35,
        top_diel=td,
    )
    assert max(sm.final_design.resonator_lengths_mm) + td.thickness_mm < 35.35

    # Geometry resolver matrix-only path honors top_diel
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        matrix=cm.matrix.tolist(),
        center_freq_mhz=1800.0,
        bandwidth_mhz=80.0,
        cavity_width_mm=24.0,
        cavity_height_mm=35.35,
        top_diel_enabled=True,
        top_diel_preset="zst_36",
        top_diel_er=36.0,
        top_diel_tan_d=0.0005,
        top_diel_thickness_mm=2.5,
        top_diel_id_mm=0.0,
    )
    resolved_pl = resolve_geometry_payload(req)
    assert max(resolved_pl["rod_lengths_mm"]) + 2.5 < 35.35

    # P1-2: Solid ceramic disk clamps CME screw recommendation strictly above ceramic top!
    rec = recommend_coaxial_screw_adjustment(
        delta_freq_mhz=150.0,
        outer_diameter_mm=20.0,
        inner_diameter_mm=5.6,
        rod_length_mm=16.0,
        cavity_height_mm=19.3,  # base_gap = 3.3 mm, td_t = 2.5 mm -> residual air gap = 0.80 mm!
        current_screw_depth_mm=0.2,
        tuning_screw_diameter_mm=2.5,
        top_diel=td,
    )
    assert rec.max_depth_mm <= 3.3 - 2.5 - 0.15 + 1e-4
    assert rec.recommended_depth_mm <= rec.max_depth_mm + 1e-6


def test_p1_4_inline_cross_bridge_clears_top_dielectric_rings() -> None:
    # Order 5 with cross_iris=(0, 3) stays inline and generates an inline CrossBridge spanning cavities 1..4
    params = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=5.6,
        rod_lengths_mm=(18.5, 18.5, 18.5, 18.5, 18.5),
        iris_widths_mm=(8.0, 7.5, 7.5, 8.0),
        tap_heights_mm=(5.0, 5.0),
        cross_iris=((0, 3, 4.0),),
        cross_coupling_style="capacitive_probe",
        top_diel_enabled=True,
        top_diel_er=9.8,
        top_diel_tan_d=0.0002,
        top_diel_od_mm=7.6,
        top_diel_id_mm=3.6,
        top_diel_thickness_mm=2.0,
    )
    spec = extract_native_coax_hfss_spec(params)
    bridges = spec["cross_bridges"]
    assert len(bridges) == 1
    # Inline 1-4 bridge must shift laterally off y=0 so it clears intermediate cavities 2 & 3 ceramic rings!
    assert abs(float(bridges[0]["my"])) > 3.0
    mdl = build_coaxial_cavity_model(params)
    assert mdl.is_watertight


# ---------------------------------------------------------------------------
# P1-5, P1-6, P1-7, P2-1, P2-3, P2-4
# ---------------------------------------------------------------------------


def test_p1_5_p1_6_p2_1_p2_3_p2_4_scripts_shield_dr_and_planar_hfss() -> None:
    # P1-5: generate_solver_scripts binds REAL 3D geometry & dielectrics (not dummy -25..25 box!)
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    scripts_out = generate_solver_scripts(
        solver="palace",
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5000.0,
        bandwidth_mhz=350.0,
        design_dict={
            "filter_kind": "microstrip_hairpin",
            "matrix": cm.matrix.tolist(),
            "substrate_preset": "rogers_4350b",
            "shield_enabled": True,
            "shield_air_height_mm": 6.0,
        },
    )
    art = scripts_out["artifacts"]
    pal = json.loads(art["palace_json"])
    assert len(pal["Domains"]["Materials"]) >= 2  # Real substrate dielectric present!
    # P1-6: Shielded microstrip must NOT have Absorbing BC in Palace!
    assert "Absorbing" not in pal["Boundaries"]
    assert "AbsorbingWalls" not in art["gmsh_geo"]

    # P1-6: Folded microstrip with both ports on -X builds closing +X shield wall (shield_wall_east)
    ms_folded = build_microstrip_filter_model(
        Microstrip3DParams(
            order=4,
            style="open_loop",
            strip_widths_mm=(1.1, 1.1, 1.1, 1.1),
            strip_lengths_mm=(20.0, 20.0, 20.0, 20.0),
            gaps_mm=(0.5, 0.5, 0.5),
            cross_coupling_gap_mm=0.6,
            shield_enabled=True,
            shield_air_height_mm=6.0,
        )
    )
    assert ms_folded.is_watertight
    assert any(p.id == "shield_wall_east" for p in ms_folded.parts)

    # P2-3: Open-air native planar HFSS script pads AirTop laterally and subtracts Substrate
    ms_open = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="hairpin",
            strip_widths_mm=(1.1, 1.1, 1.1),
            strip_lengths_mm=(20.0, 20.0, 20.0),
            gaps_mm=(0.5, 0.5),
            shield_enabled=False,
        )
    )
    planar_hfss = build_native_planar_or_siw_hfss_script(
        ms_open,
        project_path="ms.aedt",
        s2p_out_path="ms.s2p",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
    )
    assert 'pad_lat = float(CFG.get("air_pad_xy_mm") or max(4.0 * sub_h' in planar_hfss
    assert '"Tool Parts:=", "Substrate"' in planar_hfss

    # P2-4: Standalone pyAEDT script handles planar/SIW ports (not 0 ports!)
    pyaedt_ms = build_pyaedt_hfss_script(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        design_dict={"z0_ohm": 50.0, "substrate_height_mm": 0.508},
    )
    assert "AssignLumpedPort" in pyaedt_ms

    # P1-7: DR & Diplexer coaxial port ratio strictly hits 50.0 Ohm + DR tuner gets screw_material
    dr_mdl = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=3,
            puck_diameter_mm=18.0,
            puck_height_mm=8.0,
            support_diameter_mm=10.0,
            support_height_mm=5.0,
            cavity_width_mm=34.0,
            cavity_height_mm=22.0,
            iris_widths_mm=(9.0, 9.0),
        )
    )
    assert dr_mdl.is_watertight
    ft_dr = dr_mdl.metadata["coax_feedthroughs"][0]
    z0_dr = (59.9584916 / math.sqrt(2.1)) * math.log(ft_dr["r_ptfe_mm"] / ft_dr["r_pin_mm"])
    assert z0_dr == pytest.approx(50.0, abs=0.2)

    dip_small = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=2,
            high_order=2,
            low_freq_mhz=10000.0,
            high_freq_mhz=12000.0,
            low_cavity_width_mm=6.0,
            high_cavity_width_mm=5.2,
            cavity_height_mm=4.5,
            low_rod_diameter_mm=1.8,
            high_rod_diameter_mm=1.6,
            low_rod_lengths_mm=(3.4, 3.4),
            high_rod_lengths_mm=(3.0, 3.0),
            low_iris_widths_mm=(2.2,),
            high_iris_widths_mm=(2.0,),
        )
    )
    assert dip_small.is_watertight
    ft_dip = dip_small.metadata["coax_feedthroughs"][0]
    z0_dip = (59.9584916 / math.sqrt(2.1)) * math.log(ft_dip["r_ptfe_mm"] / ft_dip["r_pin_mm"])
    assert z0_dip == pytest.approx(50.0, abs=0.2)

    univ_py = build_universal_aedt_script(
        filter_kind="dielectric_resonator",
        order=3,
        center_freq_mhz=3500.0,
        bandwidth_mhz=80.0,
        step_path="dr.step",
        project_path="dr.aedt",
        s2p_path="dr.s2p",
        status_path="status.json",
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
        port_planes=[],
    )
    assert "'tuner_' in low" in univ_py

    # P2-1: Gmsh AbsorbingWalls attr ID tracks pec_attr_id + 1 & nested dielectric exclusion
    b_nest = build_openems_palace_bundle(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        dielectric_groups=[
            {"key": "outer_sub", "er": 3.55, "tan_d": 0.002, "part_bboxes": [[-20, -10, 0, 20, 10, 1.0]]},
            {"key": "inner_puck", "er": 36.0, "tan_d": 0.0001, "part_bboxes": [[-2, -2, 0.1, 2, 2, 0.9]]},
        ],
    )
    geo_n = b_nest["gmsh_geo"]
    assert "diel_claimed() = {};" in geo_n
    # Inner puck (smaller volume) must be claimed BEFORE outer_sub
    assert geo_n.index("post_diel_inner_puck()") < geo_n.index("post_diel_outer_sub()")
    assert 'Physical Surface("AbsorbingWalls", 4)' in geo_n


def test_round2_p0_2_p0_3_p0_5_top_diel_end_to_end() -> None:
    """Round-2 E2E: SM preserves top_diel, mmW height check parity, Auto-ASM/resolver screw clamp."""
    from app.core.coax_loading import resolve_top_dielectric_loading
    from app.services.geometry_resolver import clamp_screw_depths_for_top_diel
    from bridge_em.coax_dielectric import resolve_coax_top_dielectric
    from bridge_em.coax_params import CoaxialCavity3DParams

    # P0-2: run_space_mapping retains top_diel on final_design across iterations
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    td = TopDielectricRingSpec(
        enabled=True,
        preset="zst_36",
        er=36.0,
        tan_d=0.0005,
        thickness_mm=2.5,
        inner_diameter_mm=0.0,
    )
    sm = run_space_mapping(
        cm,
        center_freq_mhz=1800.0,
        bandwidth_mhz=80.0,
        filter_kind="coaxial_cavity",
        max_iterations=2,
        cavity_width_mm=24.0,
        cavity_height_mm=35.35,
        top_diel=td,
    )
    assert sm.final_design.top_diel is not None
    assert sm.final_design.top_diel.enabled is True
    assert sm.final_design.top_diel.er == pytest.approx(36.0)

    # P0-3: short cavity (width=6.0, height=4.2 < 5.0) triggers mmWave tolerances (0.08mm air gap)
    resolved_mmw = resolve_top_dielectric_loading(
        cavity_width_mm=6.0,
        cavity_height_mm=4.2,
        rod_diameter_mm=2.0,
        top_gap_mm=0.70,
        spec=TopDielectricRingSpec(enabled=True, er=9.8, thickness_mm=0.60, inner_diameter_mm=0.0),
    )
    assert resolved_mmw.residual_air_gap_mm == pytest.approx(0.10, abs=1e-4)

    # P0-5: solid ceramic with 0.50mm air gap clamps default 0.50mm screw depth so bridge_em never raises 422
    clamped = clamp_screw_depths_for_top_diel(
        [0.5, 0.5, 0.5],
        cavity_width_mm=20.0,
        cavity_height_mm=18.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[16.0, 16.0, 16.0],
        tuning_screw_diameter_mm=3.0,
        top_diel_enabled=True,
        top_diel_id_mm=0.0,
        top_diel_thickness_mm=1.5,
    )
    assert all(d <= 0.35 + 1e-6 for d in clamped)
    # Must validate cleanly in bridge_em without raising ValueError
    td_bridge = resolve_coax_top_dielectric(
        CoaxialCavity3DParams(
            order=3,
            cavity_width_mm=20.0,
            cavity_height_mm=18.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[16.0, 16.0, 16.0],
            iris_widths_mm=[8.0, 8.0],
            tuning_screw_diameter_mm=3.0,
            tuning_screw_depths_mm=clamped,
            top_diel_enabled=True,
            top_diel_er=9.8,
            top_diel_od_mm=6.0,
            top_diel_id_mm=0.0,
            top_diel_thickness_mm=1.5,
        )
    )
    assert td_bridge is not None and td_bridge.enabled


def test_round2_p0_4_p1_1_p1_2_p1_3_p1_4_em_and_dxf_regressions() -> None:
    """Round-2 E2E: WG Port 2 inward dir, SIW air slots excluded, pyAEDT ports/rad, shielded X clamp, DXF ceramic."""
    from bridge_em.dxf_canvas import _DXF_LAYERS
    from bridge_em.dxf_export import _NON_METAL_MATERIALS, _is_purchased_nonmetal_part
    from bridge_em.hfss_scripts import build_pyaedt_hfss_script
    from bridge_em.opensource_runner import _partition_model_materials, prepare_openems_palace_bundle

    # P0-4: Waveguide openEMS Port 2 propagates inward (-X: start[0] > stop[0]) + PML sleeve + XML TE10 weight
    wg_bundle, wg, *_ = prepare_openems_palace_bundle(
        filter_kind="waveguide_iris",
        center_freq_mhz=10_000.0,
        bandwidth_mhz=400.0,
        geometry_payload={
            "order": 2,
            "a_mm": 22.86,
            "b_mm": 10.16,
            "cavity_lengths_mm": [16.0, 16.0],
            "iris_widths_mm": [10.5, 8.2, 10.5],
            "iris_thickness_mm": 2.0,
        },
    )
    assert wg is not None
    oems_py = wg_bundle["openems_py"]
    assert "WaveguidePMLExtension" in oems_py
    # Port 2 (sgn > 0) must keep start[0] > stop[0] (no min/max flipping)
    assert "if sgn_k > 0" in oems_py or "PORT_DEFS" in oems_py
    # Extract PORT_DEFS block and confirm Port 2 start_x > stop_x
    import ast
    import re

    m_defs = re.search(r"PORT_DEFS\s*=\s*(\[[\s\S]*?\n\])", oems_py)
    assert m_defs is not None
    port_defs = ast.literal_eval(m_defs.group(1))
    assert len(port_defs) == 2
    assert port_defs[0][1][0] < port_defs[0][2][0]  # Port 1 -> +X inward
    assert port_defs[1][1][0] > port_defs[1][2][0]  # Port 2 -> -X inward
    assert "sin(" in wg_bundle["openems_xml"]

    # P1-1: SIW CQ cross slots cut out of top copper and NEVER classified as PEC metal_parts
    cm_cq = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        topology="cq",
        transmission_zeros=[-1.6j, 1.6j],
    ).matrix
    siw_synth = synthesize_siw_filter(
        cm_cq,
        center_freq_mhz=10_000.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_5880",
    )
    siw = build_siw_filter_model(siw_params_from_synth(siw_synth))
    assert siw.is_watertight
    metals, *_rest = _partition_model_materials(siw, None)
    assert all(p.material != "air" and "cross_slot" not in p.id.lower() for p in metals)

    # P1-2: pyAEDT script matches port_1/port_2 and assigns Radiation boundary for open-air microstrip
    pyaedt_ms = build_pyaedt_hfss_script(
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2400.0,
        bandwidth_mhz=200.0,
        design_dict={"order": 5, "substrate_height_mm": 0.508, "shield_enabled": False},
    )
    assert '"port_1"' in pyaedt_ms and '"port_2"' in pyaedt_ms
    assert "assign_radiation_boundary_to_objects" in pyaedt_ms

    # P1-3: Shielded microstrip Gmsh air_x0/air_x1 clamped to board_x_bounds_mm (no ±wt overhang)
    sh_bundle, ms_sh, *_ = prepare_openems_palace_bundle(
        filter_kind="microstrip_coupled_line",
        center_freq_mhz=2400.0,
        bandwidth_mhz=150.0,
        geometry_payload={
            "order": 3,
            "substrate_er": 3.66,
            "substrate_height_mm": 0.508,
            "strip_widths_mm": [1.0, 1.1, 1.1, 1.0],
            "strip_lengths_mm": [18.0, 18.0, 18.0, 18.0],
            "gaps_mm": [0.25, 0.45, 0.45, 0.25],
            "shield_enabled": True,
            "shield_air_height_mm": 6.0,
        },
    )
    assert ms_sh is not None
    bx0, bx1 = ms_sh.metadata["board_x_bounds_mm"]
    assert f"Box(air_box) = {{{bx0:.4f}," in sh_bundle["gmsh_geo"]
    assert f", {bx1 - bx0:.4f}," in sh_bundle["gmsh_geo"]

    from types import SimpleNamespace

    # P1-4: top_load_ceramic excluded from CNC machining views & DIELECTRIC layer registered
    assert "top_load_ceramic" in _NON_METAL_MATERIALS
    assert _is_purchased_nonmetal_part(SimpleNamespace(id="top_load_ceramic_1", material="top_load_ceramic"))
    assert any(name == "DIELECTRIC" for name, _, _ in _DXF_LAYERS)


def test_round2_p1_10_p2_1_p2_9_api_cancel_schemas_and_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-2 E2E: HFSS single-job cancel endpoint, EmScriptRequest filter kinds, workspace round-trip."""
    from fastapi.testclient import TestClient

    from app.main import app
    from app.schemas import EmScriptRequest
    from app.services.project_workspace import load_managed_project, save_managed_project

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))

    # P1-10: POST /api/v1/em/hfss/jobs/{job_id}/cancel route exists (unknown id returns structured 404/ok:false)
    client = TestClient(app)
    r_cancel = client.post("/api/v1/em/hfss/jobs/nonexistent_job_xyz/cancel")
    assert r_cancel.status_code in (200, 404)
    if r_cancel.status_code == 404:
        # Must come from our handler ("未找到" / job_id message), NOT FastAPI default "Not Found"
        assert r_cancel.json().get("detail") != "Not Found"

    # P2-1: EmScriptRequest accepts dielectric_resonator & diplexer_manifold
    for fk in ("dielectric_resonator", "diplexer_manifold"):
        req = EmScriptRequest(filter_kind=fk, center_freq_mhz=2400.0, bandwidth_mhz=100.0, order=4)
        assert req.filter_kind == fk

    # P2-9: Workspace save/load persists predistort_qu and diplexer_config
    dip_cfg = {
        "ch1F0Mhz": 1950,
        "ch1BwMhz": 60,
        "ch2F0Mhz": 2140,
        "ch2BwMhz": 60,
        "order": 4,
        "optJunction": True,
    }
    save_managed_project(
        "round2_ws_test",
        {
            "schema_version": 5,
            "name": "Round2 Test",
            "structure": {
                "spec": {"name": "Round2 Test", "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
                "predistort_qu": 2500.0,
                "diplexer_config": dip_cfg,
                "cavity_config": {"filterKind": "coaxial_cavity"},
            },
            "data": {},
        },
    )
    loaded = load_managed_project("round2_ws_test")
    assert loaded["predistort_qu"] == pytest.approx(2500.0)
    assert loaded["diplexer_config"] == dip_cfg
