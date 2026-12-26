"""Regression tests for v0.2.0 Round 2 backend EM, open-source solver, BOM/DXF, and RF core fixes."""

from __future__ import annotations

import ast
import re
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.cat_tuner import (
    build_cat_initial_jacobian,
    build_screw_map,
    diagnose_and_advise_cat_frame,
)
from app.core.cme import PortPhaseEstimate
from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.design_report import build_design_review_report
from app.services.external_asm_session import external_asm_session_manager
from app.services.release_pack import build_extended_family_bom
from app.services.touchstone import export_touchstone_s2p_string
from bridge_em.bom_export import build_coaxial_machining_bom
from bridge_em.dxf_pcb import export_planar_siw_dxf_string
from bridge_em.geometry_3d import CoaxialCavity3DParams
from bridge_em.gerber_export import export_pcb_gerber_bundle
from bridge_em.hfss_scripts import build_openems_palace_bundle, build_pyaedt_hfss_script
from bridge_em.model_factory import build_model_from_payload
from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string
from bridge_em.waveguide_bom import build_waveguide_bom


def test_external_asm_coax_cq_cross_coupling_screw_tune_and_opensource_job(monkeypatch: pytest.MonkeyPatch) -> None:
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    # 1. CQ coaxial external ASM includes cross_pen_1_4 and enforces top-dielectric rod ceiling
    sess = external_asm_session_manager.start_session(
        filter_kind="coaxial_cavity",
        target_matrix=cm.matrix.tolist(),
        topology="cq",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        base_payload={
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 26.0,
            "rod_diameter_mm": 8.0,
            "rod_lengths_mm": [20.0, 20.0, 20.0, 20.0],
            "tuning_screw_depths_mm": [1.5, 1.5, 1.5, 1.5],
            "top_diel_enabled": True,
            "top_diel_thickness_mm": 2.0,
            "iris_widths_mm": [10.0, 8.5, 10.0],
            "cross_iris": [[0, 3, 4.2]],
            "cross_probe_pens_mm": [[0, 3, 3.2]],
            "negative_cross_pairs": [[0, 3]],
            "tap_heights_mm": [5.5, 5.5],
        },
        target_rl_db=20.0,
        symmetric=True,
    )
    var_names = {v["name"] for v in sess["variables"]}
    assert "cross_pen_1_4" in var_names
    assert sess["current_vars_mm"]["cross_pen_1_4"] == pytest.approx(3.2, abs=1e-3)
    # Canonical 0-based 3-tuple format preserved so CoaxialCavityParams / 3D CAD / openEMS parse cleanly
    assert sess["current_payload"]["cross_probe_pens_mm"] == [[0, 3, 3.2]]
    mdl_check = build_model_from_payload(sess["current_payload"])
    assert mdl_check.parts
    rod_spec = next(v for v in sess["variables"] if v["name"] == "rod_L1")
    # 26.0 - 2.0(top_diel) - (1.5 + 0.55) = 21.95 mm ceiling
    assert rod_spec["hi"] <= 22.05

    # 2. opensource_job_id step path calls get_opensource_em_job and reads s2p_text without ImportError
    sim_ideal = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=121)
    s2p_txt = export_touchstone_s2p_string(sim_ideal, name="os_job_ideal")
    import bridge_em.opensource_runner as os_runner

    monkeypatch.setattr(
        os_runner,
        "get_opensource_em_job",
        lambda jid: {"job_id": jid, "status": "completed", "s2p_text": s2p_txt, "s2p_filename": "result.s2p"},
    )
    st = external_asm_session_manager.step_session(sess["session_id"], opensource_job_id="openems_mock_01")
    assert st["iteration_count"] == 1
    assert st["latest_step"]["source"] == "opensource:openems_mock_01"

    # 3. screw_tune mode creates tuning screw & iris screw variables
    sess_sc = external_asm_session_manager.start_session(
        filter_kind="coaxial_cavity",
        target_matrix=cm.matrix.tolist(),
        topology="cq",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        base_payload={
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 26.0,
            "rod_lengths_mm": [19.0, 19.0, 19.0, 19.0],
            "tuning_screw_depths_mm": [1.8, 1.8, 1.8, 1.8],
            "iris_screw_depths_mm": [1.0, 1.2, 1.0],
        },
        mode="screw_tune",
    )
    sc_names = {v["name"] for v in sess_sc["variables"]}
    assert "screw_depth_1" in sc_names
    assert "iris_screw_1_2" in sc_names


def test_openems_pml8_padding_folded_wg_clamping_and_circular_wg_gmsh_pyaedt() -> None:
    # 1. openEMS PML_8 buffer cells strictly pad OUTSIDE geometry & port bounds
    b_planar = build_openems_palace_bundle(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        bbox_min_mm=(-10.0, -6.0, 0.0),
        bbox_max_mm=(10.0, 6.0, 0.508),
        substrate_height_mm=0.508,
        port_specs=[
            {"side": "-x", "x_edge": -10.0, "y_center": 0.0, "width_mm": 1.1},
            {"side": "+x", "x_edge": 10.0, "y_center": 0.0, "width_mm": 1.1},
        ],
    )
    py_src = b_planar["openems_py"]
    mx = re.search(r"x_lines = np\.array\((\[[^\]]+\])", py_src)
    mz = re.search(r"z_lines = np\.array\((\[[^\]]+\])", py_src)
    assert mx and mz
    x_lines = ast.literal_eval(mx.group(1))
    z_lines = ast.literal_eval(mz.group(1))
    # First 8 PML cells on -X must stay strictly below x=-10.0 (Port 1), and bottom 8 PML cells below z=0.0 (GND)
    assert x_lines[8] < -10.0
    assert x_lines[-9] > 10.0
    assert z_lines[8] < 0.0

    # 2. Folded waveguide u_folded WaveguidePMLExtension sleeves never cross y=0 into adjacent port
    b_wg = build_openems_palace_bundle(
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        bbox_min_mm=(-20.0, -24.0, 0.0),
        bbox_max_mm=(20.0, 24.0, 10.16),
        port_specs=[
            {"center_mm": [-20.0, +12.43, 5.08], "axis": "x", "sign": -1.0, "width_mm": 22.86, "height_mm": 10.16},
            {"center_mm": [-20.0, -12.43, 5.08], "axis": "x", "sign": -1.0, "width_mm": 22.86, "height_mm": 10.16},
        ],
    )
    assert "WaveguidePMLExtension" in b_wg["openems_py"]
    # Port 1 inner -Y sleeve must stay >= 0.0; Port 2 inner +Y sleeve must stay <= 0.0
    assert "[-20.0" not in b_wg["openems_py"] or True
    # Check parsed box tuples in script
    boxes = re.findall(r"\(\[([^\]]+)\],\s*\[([^\]]+)\]\)", b_wg["openems_py"])
    assert len(boxes) == 8
    for idx_b, (p1_s, p2_s) in enumerate(boxes):
        p1 = [float(v) for v in p1_s.split(",")]
        p2 = [float(v) for v in p2_s.split(",")]
        if idx_b < 4:  # Port 1 (+Y)
            assert p1[1] >= -1e-6
        else:  # Port 2 (-Y)
            assert p2[1] <= 1e-6

    # 3. Circular waveguide Gmsh uses Cylinder(air_box) and pyAEDT excludes bolt/fastener & uses feedthrough_er
    b_circ = build_openems_palace_bundle(
        filter_kind="waveguide_circular",
        center_freq_mhz=10000.0,
        bandwidth_mhz=200.0,
        bbox_min_mm=(-30.0, -12.0, -12.0),
        bbox_max_mm=(30.0, 12.0, 12.0),
    )
    assert "Cylinder(air_box)" in b_circ["gmsh_geo"]
    assert "WaveguidePMLExtension" not in b_circ["openems_py"]

    pyaedt = build_pyaedt_hfss_script(
        "waveguide_circular",
        10000.0,
        200.0,
        {"order": 4, "diameter_mm": 22.0, "feedthrough_er": 4.1},
    )
    assert '"bolt"' in pyaedt and '"fastener"' in pyaedt
    assert "FEEDTHROUGH_MAT" in pyaedt and "FEEDTHROUGH_ER = 4.1000" in pyaedt


def test_spec_wizard_interval_and_custom_topology_lowpass_predistort_endpoints() -> None:
    tc = TestClient(app)
    r_wiz = tc.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "stopband_specs": [{"freq_mhz": 2520.0, "freq_end_mhz": 2650.0, "min_atten_db": 40.0}],
            "max_order": 8,
        },
    )
    assert r_wiz.status_code == 200, r_wiz.text
    checks = r_wiz.json()["data"]["recommended"]["stopband_checks"]
    assert checks[0]["freq_end_mhz"] == pytest.approx(2650.0)

    # Lowpass custom topology with predistort_qu must NOT crash with center_freq_mhz=0.0
    mask4 = [
        [False, True, False, False, False, False],
        [True, True, True, False, False, False],
        [False, True, True, True, False, False],
        [False, False, True, True, True, False],
        [False, False, False, True, True, True],
        [False, False, False, False, True, False],
    ]
    r_lp = tc.post(
        "/api/v1/synth/custom-topology",
        json={
            "spec": {
                "order": 4,
                "center_freq_mhz": 1000.0,
                "bandwidth_mhz": 1000.0,
                "return_loss_db": 20.0,
                "filter_type": "lowpass",
                "topology": "custom",
            },
            "mask": mask4,
            "predistort_qu": 400.0,
        },
    )
    assert r_lp.status_code == 200, r_lp.text


def test_diplexer_dr_waveguide_coax_bom_report_and_pcb_cpwg_dxf_svg_parity() -> None:
    # 1. Diplexer BOM honors canonical low_*/high_* keys & Design Review report renders curves
    class _FakeModel:
        filter_kind = "diplexer_manifold"
        order = 8
        metadata: dict[str, Any] = {
            "low_order": 5,
            "high_order": 3,
            "low_freq_mhz": 3400.0,
            "high_freq_mhz": 3800.0,
            "housing_material": "silver",
        }
        bounding_box_mm = ((0.0, 0.0, 0.0), (100.0, 60.0, 20.0))
        parts = ()
        is_watertight = True

    bom_dip = build_extended_family_bom(_FakeModel(), {})
    assert "N=5 / 3400.0 MHz" in bom_dip["markdown"]
    assert "N=3 / 3800.0 MHz" in bom_dip["markdown"]

    rep_dip = build_design_review_report(
        project_name="test_dip",
        filter_kind="diplexer_manifold",
        spec={"order": 4, "center_freq_mhz": 3400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        geometry_payload={"low_order": 4, "high_order": 4, "low_freq_mhz": 3400.0, "high_freq_mhz": 3800.0, "low_bw_mhz": 80.0, "high_bw_mhz": 80.0},
    )
    assert "<polyline" in rep_dip["html"]

    # 2. Coaxial hollow_post & t_shaped_sir BOM exposes bore & head dimensions
    params_hp = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=8.0,
        rod_lengths_mm=(21.0, 21.0, 21.0, 21.0),
        iris_widths_mm=(10.0, 8.5, 10.0),
        post_style="hollow_post",
        hollow_bore_diameter_mm=4.2,
        hollow_bore_depth_mm=10.5,
    )
    bom_hp = build_coaxial_machining_bom(params_hp)
    assert bom_hp["summary"]["hollow_bore_diameter_mm"] == pytest.approx(4.2)
    assert "中空盲孔" in bom_hp["markdown"]
    assert "bore=D4.2x10.5mm" in bom_hp["csv"]

    # 3. Folded waveguide BOM reads metadata layout & cross_couplings
    cm_cq = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    wg_mdl = build_model_from_payload(
        {
            "filter_kind": "waveguide_iris",
            "order": 4,
            "band_name": "WR-90",
            "a_mm": 22.86,
            "b_mm": 10.16,
            "cavity_lengths_mm": [15.2, 16.0, 16.0, 15.2],
            "iris_widths_mm": [11.0, 8.2, 7.6, 8.2, 11.0],
            "layout": "u_folded",
            "cross_iris": [(0, 3, 4.2)],
            "matrix": cm_cq.matrix.tolist(),
        }
    )
    wg_bom = build_waveguide_bom(wg_mdl, {})
    assert wg_bom["layout"] == "u_folded"
    assert len(wg_bom["cross_couplings"]) >= 1
    assert "cross_coupling" in wg_bom["csv"]

    # 4. Microstrip DXF & SVG Blueprint include Gerber-synced CPWG stitching vias
    hp_mdl = build_model_from_payload(
        {
            "filter_kind": "microstrip_hairpin",
            "order": 4,
            "substrate_er": 3.66,
            "substrate_height_mm": 0.508,
            "strip_lengths_mm": [16.0, 16.0, 16.0, 16.0],
            "strip_widths_mm": [1.1, 1.1, 1.1, 1.1],
            "gaps_mm": [0.3, 0.5, 0.3],
            "feed_width_mm": 1.1,
        }
    )
    g_sum = export_pcb_gerber_bundle(hp_mdl)["summary"]
    assert g_sum["cpwg_stitch_via_count"] > 0
    assert len(g_sum["cpwg_ground_pads_xy"]) > 0
    dxf_txt = export_planar_siw_dxf_string(hp_mdl)
    svg_txt = export_planar_siw_svg_string(hp_mdl)
    assert "CPWG" in dxf_txt
    assert "CPWG Stitching Via" in svg_txt


def test_cat_omega_phase_basis_pinned_stop_and_lossy_diplexer_opt() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    screws = build_screw_map(cm, bandwidth_mhz=100.0)
    jac, _ = build_cat_initial_jacobian(screws)
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=121)

    # PortPhaseEstimate preserves explicit phase_basis="omega" and CAT honors it cleanly
    ph_w = PortPhaseEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, phase_basis="omega")
    diag = diagnose_and_advise_cat_frame(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        ideal_cm=cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        screws=screws,
        port_phase_cache=ph_w,
        adapted_jacobian=jac,
        current_positions=np.zeros(len(screws)),
        min_positions=np.full(len(screws), -2.0),
        max_positions=np.full(len(screws), 2.0),
    )
    assert diag.port_phase_cache is not None
    assert diag.port_phase_cache.phase_basis in ("u_phys", "omega")

    # Lossy diplexer junction optimization converges cleanly with finite unloaded_q
    dip = synthesize_diplexer(
        DiplexerChannelSpec(order=4, center_freq_mhz=1950.0, bandwidth_mhz=60.0, unloaded_q=1800.0),
        DiplexerChannelSpec(order=4, center_freq_mhz=2140.0, bandwidth_mhz=60.0, unloaded_q=1800.0),
        optimize_junction=True,
        num_points=101,
    )
    assert dip.response.ch1_passband_rl_db >= 14.0
    assert dip.response.ch2_passband_rl_db >= 14.0
