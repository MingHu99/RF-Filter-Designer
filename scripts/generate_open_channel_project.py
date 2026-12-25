"""Regenerate the completed 47.2-52.2 GHz N=9 Open-Channel Interdigital Square-SIR project bundle
using the real FastAPI endpoints so all 5 stages (Structure + Data) hydrate with zero blank screens.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.services.project_workspace import save_managed_project  # noqa: E402

client = TestClient(app)


def post_ok(url: str, payload: dict) -> dict:
    resp = client.post(url, json=payload)
    assert resp.status_code == 200, f"{url} -> {resp.status_code}: {resp.text[:400]}"
    body = resp.json()
    assert body.get("ok") is True, f"{url} not ok: {body}"
    return body["data"]


def main() -> None:
    spec = {
        "name": "47.2-52.2GHz N=9 Open-Channel Interdigital T-Shaped SIR",
        "order": 9,
        "center_freq_mhz": 49640.0,
        "bandwidth_mhz": 5900.0,
        "return_loss_db": 22.0,
        "topology": "inline",
        "transmission_zeros": [],
        "unloaded_q": 1450.0,
        "ripple_db": None,
        "prototype": "chebyshev",
        "filter_type": "bandpass",
    }
    masks = [
        {"id": "pb_il", "label": "通带插损 ≤ 2.2 dB", "parameter": "s21", "comparator": "ge", "f_start_mhz": 47200.0, "f_stop_mhz": 52200.0, "limit_db": -2.2},
        {"id": "pb_rl", "label": "通带回波 ≥ 18 dB", "parameter": "s11", "comparator": "le", "f_start_mhz": 47200.0, "f_stop_mhz": 52200.0, "limit_db": -18.0},
        {"id": "sb_lo", "label": "低端阻带 ≥ 45 dB", "parameter": "s21", "comparator": "le", "f_start_mhz": 40000.0, "f_stop_mhz": 45000.0, "limit_db": -45.0},
        {"id": "sb_hi", "label": "高端阻带 ≥ 45 dB", "parameter": "s21", "comparator": "le", "f_start_mhz": 54500.0, "f_stop_mhz": 60000.0, "limit_db": -45.0},
    ]

    # 1. Stage 1 Synthesis (verifying ALL-POSITIVE M[S,1] and M[9,L])
    synth_data = post_ok("/api/v1/synth/matrix", {
        "spec": spec,
        "span_factor": 3.0,
        "num_points": 401,
    })
    golden = synth_data["matrix"]
    matrix = golden["matrix"]
    assert matrix[0][1] > 0 and matrix[9][10] > 0, f"Expected positive ports, got {matrix[0][1]}, {matrix[9][10]}"

    # ZX-split Wire-EDM compliant geometry constants (open-channel interdigital T-shaped SIR)
    # Engineering per-face wall thicknesses:
    # - wall_t = 2.00 mm: resonator-supporting top/bottom walls (M1.0 tuning screw engagement >= 1.5*1.0 = 1.50 mm)
    # - cover_t = 1.20 mm: smooth flat ZX side cover plate (1.0 - 1.5 mm standard)
    # - side_wall_t = 1.50 mm: compact non-port back wall for mmWave test fixture
    # - port_wall_t = 1.60 mm: matched to conn_185_ptfe_030 67 GHz feedthrough insulator length
    cav_w = 1.90
    cav_h = 1.80
    rod_d = 0.52
    hat_d = 0.80
    hat_t = 0.40
    corner_r = 0.25
    wall_t = 2.00
    cover_t = 1.20
    side_wall_t = 1.50
    port_wall_t = 1.60
    screw_d = 1.00
    screw_depth = 0.15
    s_end = 1.08
    tap_wall_clr = 0.52
    pin_protrusion = 0.65

    # Solve exact rod length for 49640 MHz with nominal M1.0 tuning screw mid-travel protrusion (0.15 mm)
    rod_solve = post_ok("/api/v1/dimension/solve-rod", {
        "target_f0_mhz": spec["center_freq_mhz"],
        "material": "silver",
        "resonator_material": "silver",
        "er": 1.0,
        "outer_diameter_mm": cav_w,
        "inner_diameter_mm": rod_d,
        "cavity_height_mm": cav_h,
        "tuning_screw_depth_mm": screw_depth,
        "cross_section": "square",
        "cavity_corner_radius_mm": corner_r,
        "post_cross_section": "square",
        "post_style": "t_shaped_sir",
        "top_hat_diameter_mm": hat_d,
        "top_hat_thickness_mm": hat_t,
        "tuning_screw_diameter_mm": screw_d,
    })
    rod_l = round(float(rod_solve["rod_length_mm"]), 4)

    # 2. Single-cavity unit sim
    unit_sim = post_ok("/api/v1/dimension/unit-sim", {
        "kind": "coaxial",
        "material": "silver",
        "resonator_material": "silver",
        "er": 1.0,
        "outer_diameter_mm": cav_w,
        "inner_diameter_mm": rod_d,
        "rod_length_mm": rod_l,
        "cavity_height_mm": cav_h,
        "tuning_screw_depth_mm": screw_depth,
        "cross_section": "square",
        "cavity_corner_radius_mm": corner_r,
        "post_cross_section": "square",
        "post_style": "t_shaped_sir",
        "top_hat_diameter_mm": hat_d,
        "top_hat_thickness_mm": hat_t,
        "tuning_screw_diameter_mm": screw_d,
    })

    # 3. Tap Qe sweep with 67 GHz bead flange (0.675 mm half-height -> ZERO SMA flange warnings!)
    fbw = spec["bandwidth_mhz"] / spec["center_freq_mhz"]
    qe_target = round(1.0 / (fbw * (matrix[0][1] ** 2)), 4)
    tap_sweep = post_ok("/api/v1/dimension/tap-qe-sweep", {
        "tap_style": "direct_tap",
        "port_face": "end_wall",
        "center_freq_mhz": spec["center_freq_mhz"],
        "outer_diameter_mm": cav_w,
        "inner_diameter_mm": rod_d,
        "post_cross_section": "square",
        "rod_length_mm": rod_l,
        "cavity_height_mm": cav_h,
        "port_height_in_mm": 0.90,
        "port_height_out_mm": 0.90,
        "insulator_radius_mm": 0.495,
        "flange_half_height_mm": 0.675,
        "tap_connection_style": "integral_arm",
        "tap_arm_width_mm": 0.42,
        "tap_arm_thickness_mm": 0.25,
        "tap_wall_clearance_mm": tap_wall_clr,
        "target_qe_in": qe_target,
        "target_qe_out": qe_target,
    })
    assert not tap_sweep.get("clearance_warnings"), f"Unexpected warnings: {tap_sweep.get('clearance_warnings')}"

    # 4. Open-channel calibration
    cal_data = post_ok("/api/v1/em/calibration", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "filter_kind": "coaxial_cavity",
        "cavity_width_mm": cav_w,
        "cavity_height_mm": cav_h,
        "rod_diameter_mm": rod_d,
        "post_style": "t_shaped_sir",
        "post_cross_section": "square",
        "top_hat_diameter_mm": hat_d,
        "top_hat_thickness_mm": hat_t,
        "iris_thickness_mm": 0.0,
        "iris_coupling_screw_depth_mm": 0.0,
        "cross_coupling_style": "interdigital_inline",
        "channel_mode": "open_channel",
        "end_wall_clearances_mm": [s_end, s_end],
    })
    init_dims = cal_data["initial_dimensions"]
    init_spacings = init_dims["post_spacings_mm"]
    init_taps = init_dims["port_dims_mm"]

    # 5. Converged Open-Channel Space Mapping (ASM)
    sm_data = post_ok("/api/v1/em/space-mapping", {
        "matrix": matrix,
        "topology": "inline",
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "filter_kind": "coaxial_cavity",
        "target_rl_db": 22.0,
        "max_iterations": 8,
        "cavity_width_mm": cav_w,
        "cavity_height_mm": cav_h,
        "rod_diameter_mm": rod_d,
        "rod_lengths_mm": init_dims["resonator_lengths_mm"],
        "post_style": "t_shaped_sir",
        "post_cross_section": "square",
        "top_hat_diameter_mm": hat_d,
        "top_hat_thickness_mm": hat_t,
        "cross_coupling_style": "interdigital_inline",
        "channel_mode": "open_channel",
        "iris_thickness_mm": 0.0,
        "post_spacings_mm": init_spacings,
        "end_wall_clearances_mm": [s_end, s_end],
        "tap_heights_mm": init_taps,
    })
    assert sm_data["converged"], f"ASM did not converge: RL={sm_data['final_rl_db']}"
    final_d = sm_data["final_design"]
    final_rods = final_d["resonator_lengths_mm"]
    final_spacings = final_d["post_spacings_mm"]
    final_taps = final_d["port_dims_mm"]

    # 6. Full 3D Scene, STEP, HFSS Script, BOM
    geom_payload = {
        "filter_kind": "coaxial_cavity",
        "order": 9,
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "fmt": "step",
        "cavity_width_mm": cav_w,
        "cavity_height_mm": cav_h,
        "rod_diameter_mm": rod_d,
        "rod_lengths_mm": final_rods,
        "iris_widths_mm": [cav_w] * 8,
        "post_spacings_mm": final_spacings,
        "end_wall_clearances_mm": [s_end, s_end],
        "channel_mode": "open_channel",
        "tap_heights_mm": final_taps,
        "port_heights_mm": [0.90, 0.90],
        "cross_section": "square",
        "cavity_corner_radius_mm": corner_r,
        "post_cross_section": "square",
        "post_style": "t_shaped_sir",
        "top_hat_diameter_mm": hat_d,
        "top_hat_thickness_mm": hat_t,
        "tuning_screw_diameter_mm": screw_d,
        "tuning_screw_depths_mm": [screw_depth] * 9,
        "wall_thickness_mm": wall_t,
        "cover_thickness_mm": cover_t,
        "side_wall_thickness_mm": side_wall_t,
        "port_wall_thickness_mm": port_wall_t,
        "iris_thickness_mm": 0.0,
        "iris_thicknesses_mm": [0.0] * 8,
        "iris_screw_depths_mm": [0.0] * 8,
        "iris_coupling_screw_depth_mm": 0.0,
        "tap_style": "direct_tap",
        "port_face": "end_wall",
        "probe_gap_mm": 0.25,
        "loop_area_mm2": 1.0,
        "cross_coupling_style": "interdigital_inline",
        "housing_material": "silver",
        "resonator_material": "silver",
        "screw_material": "silver",
        "waveport_deembed": True,
        "feedthrough_preset": "conn_185_ptfe_030",
        "feedthrough_dielectric": "ptfe",
        "feedthrough_er": 2.05,
        "feedthrough_tand": 0.0002,
        "feedthrough_pin_diameter_mm": 0.30,
        "feedthrough_diel_diameter_mm": 0.99,
        "feedthrough_sleeve_diameter_mm": 1.35,
        "feedthrough_pin_protrusion_mm": pin_protrusion,
        "tap_connection_style": "integral_arm",
        "tap_arm_width_mm": 0.42,
        "tap_arm_thickness_mm": 0.25,
        "tap_wall_clearance_mm": tap_wall_clr,
    }
    scene_data = post_ok("/api/v1/em/geometry/preview", geom_payload)
    meta = scene_data["metadata"]
    assert meta.get("channel_mode") == "open_channel", f"Unexpected meta: {meta}"
    assert not any(p["id"].startswith("iris_wall_") for p in scene_data["parts"]), "Open channel must have 0 iris_wall parts!"
    assert all(p.get("watertight", True) for p in scene_data["parts"]), "Non-watertight part found!"

    step_data = post_ok("/api/v1/em/geometry/export", geom_payload)
    step_text = step_data["content"]

    dxf_data = post_ok("/api/v1/em/geometry/export", {**geom_payload, "fmt": "dxf"})
    dxf_text = dxf_data["content"]
    assert "FRONT SECTION VIEW (XZ)" in dxf_text and "LEFT VIEW (YZ) - ZX SPLIT COVER" in dxf_text
    assert "SPLIT_LINE" in dxf_text

    from bridge_em import geometry_3d as b_geom, server as b_srv, solvers as b_solv

    coax_req = b_srv.GeometryBuildRequest.model_validate(geom_payload)
    coax_params = b_srv.build_coax_params_from_req(coax_req)
    coax_mdl = b_geom.build_coaxial_cavity_model(coax_params)
    native_spec = b_solv.extract_native_coax_hfss_spec(coax_params, half_symmetry=True)
    assert native_spec.get("symmetry_mode") == "longitudinal_h", f"Expected longitudinal_h, got {native_spec}"
    hfss_script = b_solv.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=9,
        center_freq_mhz=spec["center_freq_mhz"],
        bandwidth_mhz=spec["bandwidth_mhz"],
        step_path="step_47p2_52p2ghz_n9_interdigital_sir.step",
        project_path="filter_47p2_52p2ghz_n9_open_channel.aedt",
        s2p_path="filter_47p2_52p2ghz_n9_open_channel.s2p",
        status_path="hfss_status.json",
        bbox_min_mm=coax_mdl.bounding_box_mm[0],
        bbox_max_mm=coax_mdl.bounding_box_mm[1],
        port_planes=b_solv.extract_coaxial_port_planes(coax_mdl),
        housing_material="silver",
        resonator_material="silver",
        screw_material="silver",
        waveport_deembed=True,
        study_type="driven_modal",
        run_simulation=False,
        native_coax_spec=native_spec,
    )
    assert '"channel_mode": "open_channel"' in hfss_script
    assert '"post_style": "t_shaped_sir"' in hfss_script
    assert "_Half_H" in hfss_script
    assert "pitch_%d_%d" in hfss_script and "s_end_in" in hfss_script
    assert "'rod_d', 'hat_d'" in hfss_script
    by_id_mdl = {pt.id: pt for pt in coax_mdl.parts}
    for r_i in range(1, 10):
        hb_min, hb_max = by_id_mdl[f"resonator_{r_i}_sir_step"].bounds_mm
        assert abs((hb_max[0] - hb_min[0]) - rod_d) < 1e-5, f"R{r_i} dx != rod_d: {hb_max[0] - hb_min[0]}"
        assert abs((hb_max[1] - hb_min[1]) - hat_d) < 1e-5, f"R{r_i} dy != hat_d: {hb_max[1] - hb_min[1]}"
        assert f"tuning_screw_{r_i}" in by_id_mdl, f"Missing active M1.0 tuning_screw_{r_i}"
    # Verify per-face wall thicknesses & crevice-free port tap-arm floor clearance (>= 0.40 mm)
    lid_b0, lid_b1 = by_id_mdl["housing_lid_side_zx"].bounds_mm
    assert abs((lid_b1[1] - lid_b0[1]) - cover_t) < 1e-5
    back_b0, back_b1 = by_id_mdl["housing_wall_back"].bounds_mm
    assert abs((back_b1[1] - back_b0[1]) - side_wall_t) < 1e-5
    for p_tag in ("port1_tap_arm_root", "port2_tap_arm_root"):
        tb0, tb1 = by_id_mdl[p_tag].bounds_mm
        assert tb0[2] >= 0.40 - 1e-5, f"{p_tag} floor gap < 0.40 mm: {tb0[2]}"
        assert (cav_h - tb1[2]) >= 0.40 - 1e-5, f"{p_tag} ceiling gap < 0.40 mm: {cav_h - tb1[2]}"
    assert "THREAD_MINOR" in dxf_text and "M1-6H" in dxf_text
    assert "port_wall_t" in hfss_script

    bom_data = post_ok("/api/v1/em/geometry/bom", geom_payload)
    bom_md = bom_data.get("markdown") or bom_data.get("content") or ""
    dfm_report = bom_data.get("dfm_report") or {}
    assert dfm_report.get("status") == "pass", f"Expected DFM pass, got: {dfm_report}"
    assert dfm_report.get("prohibited_count") == 0, f"Unexpected prohibited DFM rules: {dfm_report}"
    assert dfm_report.get("restricted_count") == 0, f"Unexpected restricted DFM rules: {dfm_report}"
    assert dfm_report.get("min_edm_gap_mm", 0.0) >= 0.40, f"Wire-EDM gap < 0.40 mm: {dfm_report}"

    # 7. CNC Tolerance (±0.005 mm precision mmWave CNC)
    cnc_tol = post_ok("/api/v1/analyze/cnc-tolerance", {
        "matrix": matrix,
        "topology": "inline",
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "rod_lengths_mm": final_rods,
        "cavity_height_mm": cav_h,
        "tuning_screw_diameters_mm": [screw_d] * 9,
        "tuning_screw_depths_mm": [screw_depth] * 9,
        "iris_widths_mm": final_spacings,
        "channel_mode": "open_channel",
        "cavity_width_mm": cav_w,
        "rod_tol_mm": 0.005,
        "iris_tol_mm": 0.005,
        "target_rl_db": 18.0,
        "num_samples": 300,
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
    })

    # 8. Stage 4 Bench CAT Session (run auto-tune until converged!) + CME Diagnostics on Touchstone S2P
    cat_devs = client.get("/api/v1/cat/devices").json()["data"]
    cat_dev_res = cat_devs[0]["resource"] if cat_devs else "VIRTUAL::VNA::0"
    cat_session = post_ok("/api/v1/cat/session/start", {
        "matrix": matrix,
        "topology": "inline",
        "device_resource": cat_dev_res,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "target_rl_db": 20.0,
        "strategy": "grouped_benefit",
        "detune_severity_pct": 1.8,
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "noise_db": -65.0,
        "seed": 2026,
        "tuning_screw_diameters_mm": [screw_d] * 9,
        "iris_screw_diameters_mm": [screw_d] * 8,
    })
    cat_session = post_ok(f"/api/v1/cat/session/{cat_session['session_id']}/auto-tune", {
        "max_steps": 12,
        "damping": 0.72,
    })

    s2p_data = post_ok("/api/v1/export/touchstone", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "span_factor": 2.4,
        "num_points": 241,
    })
    s2p_text = s2p_data["content"]
    cme_result = post_ok("/api/v1/extract/matrix", {
        "s2p_text": s2p_text,
        "order": 9,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "topology": "inline",
        "ideal_matrix": matrix,
        "remove_phase_loading": True,
        "loss_mode": "uniform",
        "smoothing_window": 0,
        "enable_parasitic_diag": False,
    })

    # 9. Stage 5 Reliability (TDR, Monte Carlo, Power Handling, Thermal Drift)
    time_domain = post_ok("/api/v1/analyze/time-domain", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "window": "hann",
    })
    monte_carlo = post_ok("/api/v1/analyze/monte-carlo", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "num_samples": 200,
        "freq_tol_mhz": 8.0,
        "coupling_tol_pct": 1.0,
        "masks": masks,
        "seed": 42,
    })
    power_handling = post_ok("/api/v1/analyze/power", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "input_power_watts": 10.0,
        "gap_mm": round(cav_h - max(final_rods), 3),
        "pressure_kpa": 101.3,
    })
    thermal_drift = post_ok("/api/v1/analyze/thermal", {
        "matrix": matrix,
        "center_freq_mhz": spec["center_freq_mhz"],
        "bandwidth_mhz": spec["bandwidth_mhz"],
        "unloaded_q": round(float(unit_sim["unloaded_q"]), 1),
        "cte_ppm_per_c": 23.6,
        "delta_t_c": 50.0,
        "tcr_per_c": 0.0038,
        "include_tcr_loss": True,
    })

    # Assemble complete v5 project bundle (Structure + Data strictly separated!)
    post_spacings_by_pair = {
        f"{i + 1}-{i + 2}": round(float(final_spacings[i]), 4)
        for i in range(len(final_spacings))
    }
    cavity_config = {
        "filterKind": "coaxial_cavity",
        "material": "silver",
        "resonatorMaterial": "silver",
        "screwMaterial": "silver",
        "crossSection": "square",
        "cavityCornerRadiusMm": corner_r,
        "postCrossSection": "square",
        "postStyle": "t_shaped_sir",
        "cavityWidthMm": cav_w,
        "cavityHeightMm": cav_h,
        "rodDiameterMm": rod_d,
        "rodLengthMm": rod_l,
        "topHatDiameterMm": hat_d,
        "topHatThicknessMm": hat_t,
        "hollowBoreDiameterMm": 0.25,
        "hollowBoreDepthMm": 0.25,
        "tuningScrewDiameterMm": screw_d,
        "tuningScrewDiametersByCavity": {},
        "irisScrewDiameterMm": screw_d,
        "irisScrewDiametersByPair": {},
        "tuningScrewDepthMm": screw_depth,
        "wallThicknessMm": wall_t,
        "coverThicknessMm": cover_t,
        "sideWallThicknessMm": side_wall_t,
        "portWallThicknessMm": port_wall_t,
        "irisThicknessMm": 0.0,
        "irisThicknessesByPair": {},
        "irisCouplingScrewDepthMm": 0.0,
        "irisScrewDepthsByPair": {},
        "channelMode": "open_channel",
        "endWallClearanceMm": s_end,
        "postSpacingsByPair": post_spacings_by_pair,
        "tapStyle": "direct_tap",
        "portFace": "end_wall",
        "tapHeightInMm": round(float(final_taps[0]), 4),
        "tapHeightOutMm": round(float(final_taps[1]), 4),
        "portHeightInMm": 0.90,
        "portHeightOutMm": 0.90,
        "probeGapMm": 0.25,
        "loopAreaMm2": 1.0,
        "crossCouplingStyle": "interdigital_inline",
        "irisWidthsByPair": {},
        "crossProbePensByPair": {},
        "waveportDeembed": True,
        "feedthroughPreset": "conn_185_ptfe_030",
        "feedthroughDielectric": "ptfe",
        "feedthroughEr": 2.05,
        "feedthroughTand": 0.0002,
        "feedthroughPinDiameterMm": 0.30,
        "feedthroughDielDiameterMm": 0.99,
        "feedthroughSleeveDiameterMm": 1.35,
        "feedthroughPinProtrusionMm": pin_protrusion,
        "tapConnectionStyle": "integral_arm",
        "tapArmWidthMm": 0.42,
        "tapArmThicknessMm": 0.25,
        "tapWallClearanceMm": tap_wall_clr,
    }

    v5_bundle = {
        "schema_version": 5,
        "app": "RF-FilterDesigner",
        "name": spec["name"],
        "project_id": "mmwave_49p64ghz_n9_interdigital_sir",
        "structure": {
            "spec": spec,
            "masks": masks,
            "span_factor": 3.0,
            "num_points": 401,
            "active_matrix": matrix,
            "topology_node_positions": {},
            "geometry_builder_version": 5,
            "cavity_config": cavity_config,
            "em_live_tune_overrides": {
                "perScrewDepths": None,
                "perRodLengths": None,
                "perIrisWidths": None,
                "perIrisThicknesses": None,
                "perIrisScrewDepths": None,
                "overrideTapHeights": None,
                "perCrossPens": None,
            },
            "tuning_timeline": [],
            "active_timeline_id": None,
            "sym_tune_lock": True,
            "hfss_half_symmetry": True,
            "em_wizard_step": 1,
            "em_target_rl": 22.0,
            "em_max_iters": 8,
            "active_stage": "em",
            "active_tab": "em",
            "reliability_sub_mode": "thermal",
        },
        "data": {
            "synthesized_baseline": synth_data,
            "golden_result": golden,
            "polynomials": synth_data.get("polynomials"),
            "response": synth_data.get("response"),
            "diagnostics": synth_data.get("diagnostics"),
            "snapshots": [],
            "plot_markers": [],
            "em_unit_sim": unit_sim,
            "em_tap_sweep": tap_sweep,
            "em_calibration": cal_data,
            "em_space_mapping": sm_data,
            "em_scene_data": scene_data,
            "em_cnc_tol": cnc_tol,
            "cat_session": cat_session,
            "cme_s2p_text": s2p_text,
            "cme_source_label": "47.2-52.2GHz N=9 Open-Channel Interdigital (Golden S2P)",
            "cme_result": cme_result,
            "time_domain": time_domain,
            "monte_carlo": monte_carlo,
            "power_handling": power_handling,
            "thermal_drift": thermal_drift,
        },
    }

    # Save into managed per-project workspace: projects/mmwave_49p64ghz_n9_interdigital_sir/{structure,data}/
    manifest = save_managed_project(
        "mmwave_49p64ghz_n9_interdigital_sir",
        v5_bundle,
        artifacts={
            "model_3d.step": step_text,
            "drawing_2d.dxf": dxf_text,
            "hfss_model.py": hfss_script,
            "bom.md": bom_md,
        },
    )

    # Also write exports/ deliverables for direct file import / external EDA handoff
    exp_dir = ROOT / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "filter_47p2_52p2ghz_n9_interdigital_sir.rfproj.json").write_text(
        json.dumps(v5_bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (exp_dir / "step_47p2_52p2ghz_n9_interdigital_sir.step").write_text(step_text, encoding="utf-8")
    (exp_dir / "filter_47p2_52p2ghz_n9_interdigital_sir.dxf").write_text(dxf_text, encoding="utf-8")
    (exp_dir / "hfss_47p2_52p2ghz_n9_interdigital_sir.py").write_text(hfss_script, encoding="utf-8")
    (exp_dir / "bom_47p2_52p2ghz_n9_interdigital_sir.md").write_text(bom_md, encoding="utf-8")

    print("SUCCESS:")
    print(f"  Project ID         : {manifest['project_id']}")
    print(f"  Structure files    : {manifest['structure_files']}")
    print(f"  Data files         : {manifest['data_files']}")
    print(f"  DFM Status         : {dfm_report.get('status')} (prohibited={dfm_report.get('prohibited_count')}, min_edm_gap={dfm_report.get('min_edm_gap_mm')} mm)")
    print(f"  Matrix M[S,1],M[9,L]: +{matrix[0][1]:.4f}, +{matrix[9][10]:.4f}")
    bbox_size = scene_data.get("bounding_box", {}).get("size") or meta.get("outer_envelope_mm")
    cat_rl = cat_session.get("passband_rl_db") or cat_session.get("latest_rl_db") or (
        cat_session.get("history", [{}])[-1].get("passband_rl_db", 0.0) if cat_session.get("history") else 0.0
    )
    print(f"  3D Envelope (mm)   : {bbox_size} (channel_mode={meta.get('channel_mode')}, iris_walls=0)")
    print(f"  ASM Converged      : {sm_data['converged']} | RL={sm_data['final_rl_db']:.2f} dB in {sm_data['iterations_used']} iters")
    print(f"  CAT Converged      : {cat_session.get('converged')} | RL={float(cat_rl):.2f} dB in {cat_session.get('iteration', len(cat_session.get('history', [])))} steps")
    print(f"  CNC Tol Yield      : {cnc_tol['as_machined_yield_pct']:.1f}% | worst 3sigma={cnc_tol['worst_3sigma_df_mhz']:.1f} MHz")


if __name__ == "__main__":
    main()
