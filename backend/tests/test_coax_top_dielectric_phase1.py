"""Phase 1 unit & integration tests for coaxial top-end localized dielectric loading."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.coax_loading import (
    TopDielectricRingSpec,
    compute_analytic_participation_pe,
    compute_straight_rod_top_capacitance_f,
    resolve_top_dielectric_loading,
)
from app.core.dimension import (
    simulate_single_resonator_unit,
    solve_coaxial_miniaturized_unit,
)
from app.main import app
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.bom_export import build_coaxial_machining_bom
from bridge_em.coax_dielectric import format_top_load_diel_material_name, is_top_load_dielectric_name
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.coax_params import CoaxialCavity3DParams
from bridge_em.dfm_rules import evaluate_coax_dfm_rules
from bridge_em.geometry_3d import (
    build_coaxial_cavity_model,
    export_step_string,
    model_to_three_mesh_dict,
)
from bridge_em.hfss_scripts import build_pyaedt_hfss_script
from bridge_em.model_factory import build_coax_params_from_payload
from bridge_em.opensource_runner import _classify_dielectric_bucket, _is_dielectric_part

_FORBIDDEN_CORE_IMPORTS = {"os", "pathlib", "logging", "bridge_em", "skrf", "subprocess", "fastapi"}


def test_coax_loading_module_is_strictly_zero_io() -> None:
    src_path = Path(__file__).resolve().parents[1] / "app" / "core" / "coax_loading.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    assert found.isdisjoint(_FORBIDDEN_CORE_IMPORTS), f"Forbidden core imports: {found & _FORBIDDEN_CORE_IMPORTS}"


def test_disabled_and_er1_degenerate_exactly_to_air_cavity() -> None:
    base = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.5,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
    )
    disabled = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.5,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=TopDielectricRingSpec(enabled=False, er=36.0, tan_d=0.01, thickness_mm=1.5),
    )
    assert disabled.f_res_mhz == pytest.approx(base.f_res_mhz, rel=0.0, abs=1e-12)
    assert disabled.unloaded_q == pytest.approx(base.unloaded_q, rel=0.0, abs=1e-12)
    assert disabled.dielectric_pe == 0.0

    # Degeneration when er_d == 1.0 (vacuum ceramic -> exact match with baseline air cavity)
    er1 = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.5,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=TopDielectricRingSpec(
            enabled=True,
            preset="custom",
            er=1.0,
            tan_d=0.0,
            outer_diameter_mm=8.0,
            inner_diameter_mm=4.0,
            thickness_mm=1.5,
        ),
    )
    assert er1.f_res_mhz == pytest.approx(base.f_res_mhz, rel=1e-6, abs=1e-3)
    assert er1.unloaded_q == pytest.approx(base.unloaded_q, rel=1e-6)
    assert er1.q_dielectric is None


def test_dielectric_loading_lowers_freq_computes_pe_and_combines_qd_rigorously() -> None:
    air = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.0,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
    )
    lossless_spec = TopDielectricRingSpec(
        enabled=True,
        preset="alumina_996",
        er=9.8,
        tan_d=0.0,
        outer_diameter_mm=8.0,
        inner_diameter_mm=4.0,
        thickness_mm=1.5,
    )
    lossless = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.0,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=lossless_spec,
    )
    assert lossless.f_res_mhz < air.f_res_mhz - 150.0
    assert 0.0 < lossless.dielectric_pe < 1.0
    assert lossless.q_dielectric is None
    assert lossless.unloaded_q == pytest.approx(lossless.q_conductor, rel=1e-9)
    assert lossless.air_gap_sensitivity_mhz_per_0p02mm is not None
    assert lossless.air_gap_sensitivity_mhz_per_0p02mm > 0.5

    lossy_spec = TopDielectricRingSpec(
        enabled=True,
        preset="alumina_996",
        er=9.8,
        tan_d=0.001,
        outer_diameter_mm=8.0,
        inner_diameter_mm=4.0,
        thickness_mm=1.5,
    )
    lossy = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=24.0,
        cavity_height_mm=26.0,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=lossy_spec,
    )
    assert lossy.q_dielectric is not None
    assert lossy.q_conductor is not None
    expected_qu = 1.0 / ((1.0 / lossy.q_conductor) + lossy.dielectric_pe * 0.001)
    assert lossy.unloaded_q == pytest.approx(expected_qu, rel=1e-9)
    assert lossy.unloaded_q < lossy.q_conductor

    # Cross-check closed-form participation factor against variational p_e
    resolved = resolve_top_dielectric_loading(
        lossy_spec,
        cavity_width_mm=24.0,
        rod_diameter_mm=8.0,
        top_gap_mm=2.0,
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
    )
    c_top, c_diel_br, eta_diel = compute_straight_rod_top_capacitance_f(
        rod_diameter_mm=8.0,
        gap_mm=2.0,
        er_bg=1.0,
        resolved_diel=resolved,
    )
    theta_rad = 2.0 * math.pi * (lossy.f_res_mhz * 1e6) * 0.024 / 299_792_458.0
    pe_analytic = compute_analytic_participation_pe(
        theta_rad=theta_rad,
        c_diel_branch_f=c_diel_br,
        c_total_load_f=c_top,
        eta_diel_in_branch=eta_diel,
    )
    assert lossy.dielectric_pe == pytest.approx(pe_analytic, rel=0.12)


def test_fixed_gap_miniaturize_actually_shrinks_cavity_height_and_hits_target_f0() -> None:
    diel = TopDielectricRingSpec(
        enabled=True,
        preset="alumina_996",
        er=10.0,
        tan_d=0.0002,
        outer_diameter_mm=8.0,
        inner_diameter_mm=4.0,
        thickness_mm=1.5,
    )
    fixed_h = solve_coaxial_miniaturized_unit(
        2400.0,
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        cavity_height_mm=27.46,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=diel,
        solve_mode="fixed_height",
    )
    assert abs(fixed_h.achieved_f0_mhz - 2400.0) / 2400.0 < 1e-4
    assert fixed_h.height_reduction_mm == pytest.approx(0.0, abs=1e-6)

    mini = solve_coaxial_miniaturized_unit(
        2400.0,
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        cavity_height_mm=27.46,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=diel,
        solve_mode="fixed_gap_miniaturize",
        target_residual_air_gap_mm=0.5,
    )
    assert abs(mini.achieved_f0_mhz - 2400.0) / 2400.0 < 1e-4
    assert mini.top_gap_mm == pytest.approx(2.0, abs=1e-6)
    assert mini.residual_air_gap_mm == pytest.approx(0.5, abs=1e-6)
    assert mini.cavity_height_mm < mini.baseline_air_cavity_height_mm - 3.5
    assert mini.height_reduction_pct > 15.0
    assert mini.volume_reduction_pct == pytest.approx(mini.height_reduction_pct, rel=1e-6)

    # Re-simulate solved geometry and confirm <= 0.01% frequency consistency
    check = simulate_single_resonator_unit(
        "coaxial",
        outer_diameter_mm=24.0,
        inner_diameter_mm=8.0,
        rod_length_mm=mini.rod_length_mm,
        cavity_height_mm=mini.cavity_height_mm,
        cross_section="circular",
        post_cross_section="circular",
        post_style="straight_rod",
        tuning_screw_diameter_mm=3.0,
        tuning_screw_depth_mm=0.0,
        top_diel=diel,
    )
    assert abs(check.f_res_mhz - 2400.0) / 2400.0 < 1e-4


def test_top_dielectric_rejects_unsupported_post_and_screw_collision() -> None:
    diel = TopDielectricRingSpec(enabled=True, er=9.8, tan_d=0.0002, thickness_mm=1.5)
    with pytest.raises(ValueError, match="straight_rod"):
        simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=24.0,
            inner_diameter_mm=6.68,
            rod_length_mm=20.0,
            cavity_height_mm=24.0,
            post_style="top_hat_disk",
            top_diel=diel,
        )
    # Screw deeper than residual air gap (1.0 mm) with ID=2.8 mm < screw D=3.0 mm must raise
    with pytest.raises(ValueError, match="interferes"):
        simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=24.0,
            inner_diameter_mm=8.0,
            rod_length_mm=20.0,
            cavity_height_mm=22.5,
            post_style="straight_rod",
            tuning_screw_diameter_mm=3.0,
            tuning_screw_depth_mm=1.5,
            top_diel=TopDielectricRingSpec(
                enabled=True,
                er=9.8,
                tan_d=0.0002,
                outer_diameter_mm=8.0,
                inner_diameter_mm=2.8,
                thickness_mm=1.5,
            ),
        )


def test_3d_watertight_cad_bom_dfm_and_all_four_em_material_paths() -> None:
    params = build_coax_params_from_payload(
        {
            "order": 4,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 21.0,
            "rod_diameter_mm": 8.0,
            "rod_lengths_mm": [18.5, 18.6, 18.6, 18.5],
            "iris_widths_mm": [10.0, 8.5, 10.0],
            "tuning_screw_diameter_mm": 3.0,
            "tuning_screw_depths_mm": [0.8, 0.8, 0.8, 0.8],
            "tap_heights_mm": [6.0, 6.0],
            "post_style": "straight_rod",
            "post_cross_section": "circular",
            "top_diel_enabled": True,
            "top_diel_preset": "alumina_996",
            "top_diel_er": 9.8,
            "top_diel_tan_d": 0.0002,
            "top_diel_od_mm": 8.0,
            "top_diel_id_mm": 4.0,
            "top_diel_thickness_mm": 1.5,
        }
    )
    assert isinstance(params, CoaxialCavity3DParams)
    model = build_coaxial_cavity_model(params)
    diel_parts = [p for p in model.parts if is_top_load_dielectric_name(p.id)]
    assert len(diel_parts) == 4
    assert model.metadata["top_diel_enabled"] is True
    assert model.metadata["top_diel_er"] == pytest.approx(9.8)

    mesh_dict = model_to_three_mesh_dict(model, verify_watertight=True)
    assert mesh_dict["watertight"] is True

    step_txt = export_step_string(model)
    assert "top_load_ceramic_1" in step_txt

    bom = build_coaxial_machining_bom(params, center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    assert bom["summary"]["top_dielectric"]["enabled"] is True
    assert bom["summary"]["top_dielectric"]["quantity"] == 4
    assert len(bom["top_dielectric_bom"]) == 1
    assert "Top_Load_Ceramic_Ring" in bom["csv"]
    assert "谐振杆顶端加载陶瓷环" in bom["markdown"]

    dfm = evaluate_coax_dfm_rules(params)
    rule_ids = {r["rule_id"] for r in dfm["rules"]}
    assert {"DFM-DIEL-01", "DFM-DIEL-02", "DFM-DIEL-03"}.issubset(rule_ids)

    expected_mat = format_top_load_diel_material_name(9.8, 0.0002)
    assert expected_mat == "TopLoad_Diel_er9p80_td0p000200"

    # Path 1 & Path 2: HFSS Native + STEP import in universal AEDT template
    spec = extract_native_coax_hfss_spec(params, half_symmetry=True)
    assert spec["top_dielectric"]["enabled"] is True
    assert spec["top_dielectric"]["material_name"] == expected_mat
    aedt_script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="C:/tmp/test.step",
        project_path="C:/tmp/test.aedt",
        s2p_path="C:/tmp/test.s2p",
        status_path="C:/tmp/status.json",
        bbox_min_mm=model.bounding_box_mm[0],
        bbox_max_mm=model.bounding_box_mm[1],
        port_planes=[],
        native_coax_spec=spec,
        top_diel_er=9.8,
        top_diel_tan_d=0.0002,
    )
    assert expected_mat in aedt_script
    assert "TopLoad_Ceramic_%d" in aedt_script
    assert "list(top_diels)" in aedt_script
    assert "TopLoadDielMesh" in aedt_script
    # STEP import path must classify top_load_ceramic BEFORE dr_puck/ceramic/metal
    assert aedt_script.index("'top_load_ceramic' in low") < aedt_script.index("elif 'dr_puck' in low")

    # Path 3: Standalone PyAEDT script must assign TOP_LOAD_DIEL_MAT before "diel"->PTFE
    pyaedt = build_pyaedt_hfss_script(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        design_dict={"order": 4, "top_diel_er": 9.8, "top_diel_tan_d": 0.0002},
    )
    assert "TOP_LOAD_DIEL_MAT" in pyaedt
    assert "TOP_LOAD_DIEL_ER = 9.8000" in pyaedt
    assert pyaedt.index('"top_load_ceramic" in low') < pyaedt.index('"diel" in low')

    # Path 4: OpenSource EM runner bucket classification
    p0 = diel_parts[0]
    assert _is_dielectric_part(p0) is True
    bucket, er_b, td_b = _classify_dielectric_bucket(p0, model.metadata, None)
    assert bucket == "top_load_ceramic"
    assert er_b == pytest.approx(9.8)
    assert td_b == pytest.approx(0.0002)


def test_api_unit_sim_solve_rod_and_geometry_preview_endpoints() -> None:
    client = TestClient(app)
    sim_resp = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 8.0,
            "rod_length_mm": 18.5,
            "cavity_height_mm": 20.5,
            "cross_section": "circular",
            "post_cross_section": "circular",
            "post_style": "straight_rod",
            "tuning_screw_diameter_mm": 3.0,
            "tuning_screw_depth_mm": 0.5,
            "top_diel_enabled": True,
            "top_diel_preset": "alumina_996",
            "top_diel_er": 9.8,
            "top_diel_tan_d": 0.0002,
            "top_diel_od_mm": 8.0,
            "top_diel_id_mm": 4.0,
            "top_diel_thickness_mm": 1.5,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()["data"]
    assert sim_data["q_conductor"] > sim_data["unloaded_q"] > 0.0
    assert sim_data["q_dielectric"] > 0.0
    assert 0.0 < sim_data["dielectric_pe"] < 1.0
    assert sim_data["residual_air_gap_mm"] == pytest.approx(0.5, abs=1e-4)

    solve_resp = client.post(
        "/api/v1/dimension/solve-rod",
        json={
            "target_f0_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 8.0,
            "cavity_height_mm": 27.5,
            "cross_section": "circular",
            "post_cross_section": "circular",
            "post_style": "straight_rod",
            "tuning_screw_diameter_mm": 3.0,
            "tuning_screw_depth_mm": 0.0,
            "top_diel_enabled": True,
            "top_diel_preset": "alumina_996",
            "top_diel_er": 9.8,
            "top_diel_tan_d": 0.0002,
            "top_diel_od_mm": 8.0,
            "top_diel_id_mm": 4.0,
            "top_diel_thickness_mm": 1.5,
            "solve_mode": "fixed_gap_miniaturize",
            "target_residual_air_gap_mm": 0.5,
        },
    )
    assert solve_resp.status_code == 200
    s_data = solve_resp.json()["data"]
    assert s_data["solve_mode"] == "fixed_gap_miniaturize"
    assert s_data["height_reduction_pct"] > 15.0
    assert s_data["cavity_height_mm"] < 23.0

    geom_resp = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "filter_kind": "coaxial_cavity",
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "cavity_width_mm": 24.0,
            "cavity_height_mm": s_data["cavity_height_mm"],
            "rod_diameter_mm": 8.0,
            "rod_lengths_mm": [s_data["rod_length_mm"]] * 4,
            "iris_widths_mm": [10.0, 8.5, 10.0],
            "tuning_screw_diameter_mm": 3.0,
            "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
            "tap_heights_mm": [6.0, 6.0],
            "post_style": "straight_rod",
            "post_cross_section": "circular",
            "top_diel_enabled": True,
            "top_diel_preset": "alumina_996",
            "top_diel_er": 9.8,
            "top_diel_tan_d": 0.0002,
            "top_diel_od_mm": 8.0,
            "top_diel_id_mm": 4.0,
            "top_diel_thickness_mm": 1.5,
        },
    )
    assert geom_resp.status_code == 200
    parts = geom_resp.json()["data"]["parts"]
    top_diel_ids = [p["id"] for p in parts if is_top_load_dielectric_name(p["id"])]
    assert len(top_diel_ids) == 4
