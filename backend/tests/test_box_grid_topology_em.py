"""End-to-end EM calibration, Space Mapping ASM, 3D CAD, HFSS spec, DXF & DFM tests
for non-backbone coaxial topologies: Box, Extended Box (2xM box_grid) and Cul-de-Sac.
"""

from __future__ import annotations

import pytest

from app.core.opt import (
    is_box_grid_matrix,
    is_cul_de_sac_matrix,
    run_em_calibration_wizard,
    run_space_mapping,
)
from app.core.synth import synthesize_coupling_matrix
from app.schemas import Geometry3DRequest
from app.services.geometry_resolver import resolve_geometry_payload
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.dfm_rules import evaluate_coax_dfm_rules
from bridge_em.dxf_export import export_dxf_string
from bridge_em.hfss_symmetry import resolve_coax_half_symmetry
from bridge_em.model_factory import build_coax_params_from_payload, build_coaxial_cavity_model


@pytest.mark.parametrize(
    ("topology", "order", "tzs", "expected_layout"),
    [
        ("box", 4, [1.5j], "box_grid"),
        ("box", 6, [1.5j], "box_grid"),
        ("extended_box", 6, [1.5j, -1.5j], "box_grid"),
        ("extended_box", 8, [1.5j, -1.5j, 2.2j], "box_grid"),
        ("cul_de_sac", 4, [1.5j, -1.5j], "cul_de_sac"),
        ("cul_de_sac", 6, [1.5j, -1.5j], "cul_de_sac"),
    ],
)
def test_non_backbone_topology_calibration_asm_and_3d_pipeline(
    topology: str,
    order: int,
    tzs: list[complex],
    expected_layout: str,
) -> None:
    synth = synthesize_coupling_matrix(
        order=order,
        return_loss_db=20.0,
        transmission_zeros=tzs,
        topology=topology,
    )
    cm = synth.matrix
    assert is_box_grid_matrix(cm) is (expected_layout == "box_grid")
    assert is_cul_de_sac_matrix(cm) is (expected_layout == "cul_de_sac")

    # 1. Single-cavity / Port Qe / Dual-cavity k_ij calibration wizard
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
    )
    init = cal.initial_dimensions
    assert init["layout_kind"] == expected_layout
    assert len(init["resonator_lengths_mm"]) == order
    assert len(init["coupling_dims_mm"]) == order - 1
    # Inactive sequential walls (M[i, i+1] == 0) must remain 0.0 mm
    for idx in range(order - 1):
        if abs(float(cm.matrix[idx + 1, idx + 2])) <= 1e-6:
            assert init["coupling_dims_mm"][idx] == 0.0
        else:
            assert init["coupling_dims_mm"][idx] > 1.0

    # 2. Space Mapping ASM convergence with live CME extraction
    sm = run_space_mapping(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        max_iterations=8,
        target_rl_db=19.0,
    )
    assert sm.final_design is not None
    assert sm.final_rl_db >= 18.5
    assert len(sm.history) >= 1
    for idx in range(order - 1):
        if abs(float(cm.matrix[idx + 1, idx + 2])) <= 1e-6:
            assert sm.final_design.coupling_dims_mm[idx] == 0.0

    # 3. 3D CAD, native HFSS spec, DXF & DFM
    cross_list = [
        (int(pair[0]) - 1, int(pair[1]) - 1, float(dim))
        for pair, dim in zip(init.get("cross_pairs") or [], init.get("cross_dims_mm") or [])
    ]
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=order,
        matrix=cm.matrix.tolist(),
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        cross_iris=cross_list,
        port_face="end_wall",
        cross_coupling_style="capacitive_probe",
    )
    resolved = resolve_geometry_payload(req)
    coax_params = build_coax_params_from_payload(resolved)
    model = build_coaxial_cavity_model(coax_params)
    spec = extract_native_coax_hfss_spec(coax_params)
    dxf = export_dxf_string(model)
    dfm = evaluate_coax_dfm_rules(coax_params)
    sym_ok, sym_mode, _ = resolve_coax_half_symmetry(coax_params)

    assert model.metadata.get("layout") == expected_layout
    assert spec["layout"] == expected_layout
    assert len(model.parts) >= 40
    assert len(dxf) > 20_000
    assert int(dfm["prohibited_count"]) == 0
    if expected_layout == "box_grid":
        assert sym_ok is False
        assert sym_mode == "none"
        # Extended/Box grid has both positive X-rails (open_cross_irises) and negative probes
        assert len(spec["open_cross_irises"]) >= 1
        assert len(spec["cross_probes"]) >= 1
        assert any(cp.get("axis") == "X" for cp in spec["cross_probes"])
        # Verify PTFE probe bushing is bored (bored panel has >36 triangle indices, never a single solid 12-tri box)
        ptfe_bushings = [p for p in model.parts if p.id.startswith("cross_bushing_")]
        assert len(ptfe_bushings) >= 1
        assert all(len(p.indices) > 36 for p in ptfe_bushings)
    elif expected_layout == "cul_de_sac":
        assert sym_ok is False
        assert sym_mode == "none"
        # Textbook staggered 3-row Cul-de-Sac uses orthogonal shared walls with zero diagonal bridges
        assert len(spec["cross_bridges"]) == 0
        assert len(spec["cross_probes"]) >= 1


@pytest.mark.parametrize("port_face", ["end_wall", "side_wall", "bottom_floor"])
@pytest.mark.parametrize(
    "cross_style",
    ["capacitive_probe", "inductive_iris", "reversed_post", "coupling_screw_window"],
)
def test_extended_box_n6_all_port_faces_and_cross_styles(
    port_face: str,
    cross_style: str,
) -> None:
    cm = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="extended_box",
    ).matrix
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cross_coupling_style=cross_style,
    )
    init = cal.initial_dimensions
    cross_list = [
        (int(pair[0]) - 1, int(pair[1]) - 1, float(dim))
        for pair, dim in zip(init.get("cross_pairs") or [], init.get("cross_dims_mm") or [])
    ]
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        matrix=cm.matrix.tolist(),
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        cross_iris=cross_list,
        port_face=port_face,
        cross_coupling_style=cross_style,
    )
    resolved = resolve_geometry_payload(req)
    coax_params = build_coax_params_from_payload(resolved)
    model = build_coaxial_cavity_model(coax_params)
    spec = extract_native_coax_hfss_spec(coax_params)

    assert model.metadata.get("layout") == "box_grid"
    assert spec["layout"] == "box_grid"
    assert len(spec["ports"]) == 2
    if port_face == "end_wall":
        assert spec["ports"][0]["axis"] == "X" and spec["ports"][0]["sign"] == -1.0
        assert spec["ports"][1]["axis"] == "X" and spec["ports"][1]["sign"] == 1.0
    elif port_face == "side_wall":
        assert spec["ports"][0]["axis"] == "Y" and spec["ports"][0]["sign"] == 1.0
        assert spec["ports"][1]["axis"] == "Y" and spec["ports"][1]["sign"] == -1.0
    else:
        assert spec["ports"][0]["axis"] == "Z" and spec["ports"][1]["axis"] == "Z"


def test_extended_box_n6_bom_hfss_auto_asm_plan_bridge_schema_and_cnc_yield() -> None:
    """Regression coverage for CNC BOM labels, HFSS Auto-ASM variable plan,
    bridge_em GeometryBuildRequest negative_cross_pairs, and CNC tolerance yield.
    """
    from app.core.analysis import run_cnc_tolerance_analysis
    from app.services.hfss_auto_asm import build_asm_variable_plan
    from bridge_em.bom_export import build_coaxial_machining_bom
    from bridge_em.server import GeometryBuildRequest, build_coax_params_from_req

    cm = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="extended_box",
    ).matrix
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cross_coupling_style="capacitive_probe",
    )
    init = cal.initial_dimensions
    cross_list = [
        (int(pair[0]) - 1, int(pair[1]) - 1, float(dim))
        for pair, dim in zip(init.get("cross_pairs") or [], init.get("cross_dims_mm") or [])
    ]
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        matrix=cm.matrix.tolist(),
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        cross_iris=cross_list,
        port_face="end_wall",
        cross_coupling_style="capacitive_probe",
    )
    resolved = resolve_geometry_payload(req)

    # Derive expected negative/positive X-rail pairs from the synthesized extended_box matrix
    # (N=6 extended_box has a continuous similarity family of valid solutions; verify both kinds exist)
    expected_neg_pairs = sorted(
        (i - 1, j - 1)
        for i in range(1, 7)
        for j in range(i + 2, 7)
        if float(cm.matrix[i, j]) < -1e-6
    )
    expected_pos_pairs = sorted(
        (i - 1, j - 1)
        for i in range(1, 7)
        for j in range(i + 2, 7)
        if float(cm.matrix[i, j]) > 1e-6
    )
    assert len(expected_neg_pairs) >= 1 and len(expected_pos_pairs) >= 2

    # 1. bridge_em GeometryBuildRequest must preserve negative_cross_pairs without dropping it
    breq = GeometryBuildRequest.model_validate(resolved)
    assert breq.negative_cross_pairs == expected_neg_pairs
    p_obj = build_coax_params_from_req(breq)
    assert p_obj.negative_cross_pairs == tuple(expected_neg_pairs)

    # 2. CNC BOM must label active rung windows by true slot (M1,2 / M3,4 / M5,6), not M1,2 / M2,3 / M3,4
    bom = build_coaxial_machining_bom(p_obj)
    assert [r["window"] for r in bom["irises"]] == ["M1,2", "M3,4", "M5,6"]
    cross_pairs_bom = {r["pair"]: r["kind"] for r in bom["cross_couplings"]}
    for a0, b0 in expected_pos_pairs:
        lbl = f"M{a0 + 1},{b0 + 1}"
        assert lbl in cross_pairs_bom and "盒型感性耦合纵窗" in cross_pairs_bom[lbl]
    for a0, b0 in expected_neg_pairs:
        lbl = f"M{a0 + 1},{b0 + 1}"
        assert lbl in cross_pairs_bom and "capacitive_probe" in cross_pairs_bom[lbl]

    # 3. HFSS Auto-ASM variable plan must skip closed walls (iris_w_2_3/4_5) and optimize BOTH
    #    positive rail irises (cross_w_*) and negative capacitive probes (cross_pen_*)
    spec_init = extract_native_coax_hfss_spec(p_obj)
    active_slots = {int(ir.get("slot", idx)) for idx, ir in enumerate(spec_init["main_irises"])}
    active_probes = {
        (min(int(cp["ci"]), int(cp["cj"])), max(int(cp["ci"]), int(cp["cj"])))
        for cp in spec_init["cross_probes"]
    }
    active_cross_irises = {
        (min(int(ir["ci"]), int(ir["cj"])), max(int(ir["ci"]), int(ir["cj"])))
        for ir in spec_init["open_cross_irises"]
    }
    vp = build_asm_variable_plan(
        order=6,
        cavity_w=float(p_obj.cavity_width_mm),
        cavity_h=float(p_obj.cavity_height_mm),
        rod_d=float(p_obj.rod_diameter_mm),
        hat_d=p_obj.top_hat_diameter_mm,
        post_style=str(p_obj.post_style),
        rod_lengths=list(p_obj.rod_lengths_mm),
        screw_depths=list(p_obj.tuning_screw_depths_mm),
        iris_widths=list(p_obj.iris_widths_mm),
        iris_screw_depths=[0.0] * 5,
        tap_heights=(float(p_obj.tap_heights_mm[0]), float(p_obj.tap_heights_mm[1])),
        cross_pairs=[(int(a), int(b)) for a, b, _ in p_obj.cross_iris],
        cross_style="capacitive_probe",
        cross_widths={(min(int(a), int(b)), max(int(a), int(b))): float(w) for a, b, w in p_obj.cross_iris},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=False,
        active_cross_probe_pairs=active_probes,
        active_cross_iris_pairs=active_cross_irises,
        active_main_iris_slots=active_slots,
    )
    var_names = [v.name for v in vp]
    assert "iris_w_2_3" not in var_names and "iris_w_4_5" not in var_names
    expected_vars = [
        "iris_w_1_2",
        "iris_w_3_4",
        "iris_w_5_6",
        *(f"cross_pen_{a0 + 1}_{b0 + 1}" for a0, b0 in expected_neg_pairs),
        *(f"cross_w_{a0 + 1}_{b0 + 1}" for a0, b0 in expected_pos_pairs),
    ]
    for expected_var in expected_vars:
        assert expected_var in var_names, f"Missing {expected_var} in {var_names}"

    # 4. CNC tolerance yield must ignore 0.0 mm closed solid walls instead of clamping them to 0.25 mm
    cnc_y = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        rod_lengths_mm=init["resonator_lengths_mm"],
        cavity_height_mm=28.0,
        tuning_screw_diameters_mm=[3.0] * 6,
        tuning_screw_depths_mm=[0.5] * 6,
        iris_widths_mm=init["coupling_dims_mm"],
        num_samples=200,
    )
    assert cnc_y.derived_coupling_tol_pct < 0.15
    assert cnc_y.tunable_margin_ok is True
    # Must match the coupling sigma computed strictly from active positive iris widths
    cnc_y_active_only = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        rod_lengths_mm=init["resonator_lengths_mm"],
        cavity_height_mm=28.0,
        tuning_screw_diameters_mm=[3.0] * 6,
        tuning_screw_depths_mm=[0.5] * 6,
        iris_widths_mm=[w for w in init["coupling_dims_mm"] if w > 0.0],
        num_samples=200,
    )
    assert abs(cnc_y.derived_coupling_tol_pct - cnc_y_active_only.derived_coupling_tol_pct) < 1e-3


@pytest.mark.parametrize("port_face", ["end_wall", "side_wall", "bottom_floor"])
@pytest.mark.parametrize(
    "cross_style",
    ["capacitive_probe", "inductive_iris", "reversed_post", "coupling_screw_window"],
)
def test_cul_de_sac_n6_staggered_all_port_faces_and_cross_styles(
    port_face: str,
    cross_style: str,
) -> None:
    cm = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="cul_de_sac",
    ).matrix
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cross_coupling_style=cross_style,
    )
    init = cal.initial_dimensions
    cross_list = [
        (int(pair[0]) - 1, int(pair[1]) - 1, float(dim))
        for pair, dim in zip(init.get("cross_pairs") or [], init.get("cross_dims_mm") or [])
    ]
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        matrix=cm.matrix.tolist(),
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        cross_iris=cross_list,
        port_face=port_face,
        cross_coupling_style=cross_style,
    )
    resolved = resolve_geometry_payload(req)
    coax_params = build_coax_params_from_payload(resolved)
    model = build_coaxial_cavity_model(coax_params)
    spec = extract_native_coax_hfss_spec(coax_params)
    dfm = evaluate_coax_dfm_rules(coax_params)

    assert model.metadata.get("layout") == "cul_de_sac"
    assert spec["layout"] == "cul_de_sac"
    assert len(spec["cross_bridges"]) == 0
    assert len(spec["ports"]) == 2
    assert int(dfm["prohibited_count"]) == 0


def test_screw_tune_negative_jacobian_workspace_sync_and_dfm_rf_02() -> None:
    """Regression coverage for Carbon audit fixes:
    - screw_tune mode skips closed walls (iris_screw_2_3 / iris_screw_4_5)
    - build_asm_variable_plan flips initial Jacobian sign for negative cross_w pairs
    - workspace_sync preserves cross_pairs and cross_dims_mm on writeback
    - non-uniform iris_thicknesses_mm accepted on box_grid
    - DFM-RF-02 emits warning for reversed_post on box_grid
    """
    from app.services.hfss_auto_asm import build_asm_variable_plan
    from app.services.workspace_sync import _build_frontend_design_obj

    cm = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="extended_box",
    ).matrix
    cal = run_em_calibration_wizard(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        cross_coupling_style="capacitive_probe",
    )
    init = cal.initial_dimensions
    cross_list = [
        (int(pair[0]) - 1, int(pair[1]) - 1, float(dim))
        for pair, dim in zip(init.get("cross_pairs") or [], init.get("cross_dims_mm") or [])
    ]
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        matrix=cm.matrix.tolist(),
        rod_lengths_mm=init["resonator_lengths_mm"],
        iris_widths_mm=init["coupling_dims_mm"],
        iris_thicknesses_mm=[2.5, 2.0, 2.0, 2.0, 2.0],
        cross_iris=cross_list,
        port_face="end_wall",
        cross_coupling_style="reversed_post",
    )
    resolved = resolve_geometry_payload(req)
    p_rev = build_coax_params_from_payload(resolved)
    dfm_rev = evaluate_coax_dfm_rules(p_rev)
    assert any(r.get("rule_id") == "DFM-RF-02" for r in dfm_rev.get("rules", []))

    # screw_tune must skip closed slots (iris_screw_2_3 and iris_screw_4_5)
    vp_screw = build_asm_variable_plan(
        order=6,
        cavity_w=float(p_rev.cavity_width_mm),
        cavity_h=float(p_rev.cavity_height_mm),
        rod_d=float(p_rev.rod_diameter_mm),
        hat_d=p_rev.top_hat_diameter_mm,
        post_style=str(p_rev.post_style),
        rod_lengths=list(p_rev.rod_lengths_mm),
        screw_depths=[0.5] * 6,
        iris_widths=list(p_rev.iris_widths_mm),
        iris_screw_depths=[1.0, 0.0, 1.0, 0.0, 1.0],
        tap_heights=(float(p_rev.tap_heights_mm[0]), float(p_rev.tap_heights_mm[1])),
        cross_pairs=[(int(a), int(b)) for a, b, _ in p_rev.cross_iris],
        cross_style="inductive_iris",
        cross_widths={(min(int(a), int(b)), max(int(a), int(b))): float(w) for a, b, w in p_rev.cross_iris},
        cross_pens={},
        mode="screw_tune",
        half_symmetry=False,
        active_main_iris_slots={0, 2, 4},
        negative_pairs={(0, 2), (3, 5)},
    )
    screw_names = [v.name for v in vp_screw]
    assert "iris_screw_2_3" not in screw_names and "iris_screw_4_5" not in screw_names
    assert "iris_screw_1_2" in screw_names and "iris_screw_3_4" in screw_names and "iris_screw_5_6" in screw_names

    # Negative cross_w must get negative initial Jacobian diagonal sensitivity
    vp_neg = build_asm_variable_plan(
        order=6,
        cavity_w=float(p_rev.cavity_width_mm),
        cavity_h=float(p_rev.cavity_height_mm),
        rod_d=float(p_rev.rod_diameter_mm),
        hat_d=p_rev.top_hat_diameter_mm,
        post_style=str(p_rev.post_style),
        rod_lengths=list(p_rev.rod_lengths_mm),
        screw_depths=[0.5] * 6,
        iris_widths=list(p_rev.iris_widths_mm),
        iris_screw_depths=[0.0] * 5,
        tap_heights=(float(p_rev.tap_heights_mm[0]), float(p_rev.tap_heights_mm[1])),
        cross_pairs=[(int(a), int(b)) for a, b, _ in p_rev.cross_iris],
        cross_style="coupling_screw_window",
        cross_widths={(min(int(a), int(b)), max(int(a), int(b))): float(w) for a, b, w in p_rev.cross_iris},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=False,
        active_cross_iris_pairs={(0, 2), (1, 3), (2, 4), (3, 5)},
        active_main_iris_slots={0, 2, 4},
        negative_pairs={(0, 2), (3, 5)},
    )
    by_name = {v.name: v for v in vp_neg}
    assert by_name["cross_w_1_3"].init_diag_sens < 0.0
    assert by_name["cross_w_2_4"].init_diag_sens > 0.0

    # workspace_sync writeback must preserve cross_pairs & cross_dims_mm
    fe_design = _build_frontend_design_obj(resolved, filter_kind="coaxial_cavity", order=6)
    assert fe_design["cross_pairs"] == [[1, 3], [2, 4], [3, 5], [4, 6]]
    assert len(fe_design["cross_dims_mm"]) == 4


def test_extended_box_n6_balanced_gauge_and_weak_rung_asm_stability() -> None:
    """Regression guard for cross-platform (Linux OpenBLAS vs Windows) Extended-Box N=6 stability:
    1) synthesize_coupling_matrix must prefer a well-conditioned gauge slice (min |M_offdiag| >= 0.16)
       instead of stopping on a collapsed-rung corner of the 1D similarity manifold.
    2) Even when given a manually-selected weak-rung extended_box-6 matrix (|M[3,4]| ~ 0.074),
       Space Mapping ASM must damp weak-coupling CME artifacts during coarse centering and converge.
    """
    import numpy as np
    from scipy.optimize import least_squares

    from app.core.matrix import CouplingMatrix, canonicalize_signs
    from app.core.polynomials import synthesize_polynomials
    from app.core.response import solve_port_columns_schur_eigh
    from app.core.topology_opt import _build_probe_frequencies, extended_box_mask

    # 1. Default synthesis across multiple seeds must avoid collapsed active couplings
    for seed in (0, 7, 42, 99):
        cm = synthesize_coupling_matrix(
            order=6,
            return_loss_db=20.0,
            transmission_zeros=[1.5j, -1.5j],
            topology="extended_box",
            seed=seed,
        ).matrix
        active_off = [
            abs(float(cm.matrix[i, j]))
            for i in range(8)
            for j in range(i + 1, 8)
            if abs(float(cm.matrix[i, j])) > 1e-5
        ]
        assert min(active_off) >= 0.15, f"seed={seed} collapsed coupling {min(active_off):.4f}"

    # 2. Weak-rung gauge branch (|M[3,4]| ~ 0.074) must still converge cleanly in ASM
    poly = synthesize_polynomials(6, 20.0, [1.5j, -1.5j])
    mask = extended_box_mask(6)
    free_rows, free_cols = np.where(np.triu(mask))
    w_probe = _build_probe_frequencies(poly)
    s_probe = 1j * w_probe
    e_val = np.polyval(poly.e_coeffs, s_probe)
    f_val = np.polyval(poly.f_coeffs, s_probe)
    p_val = np.polyval(poly.p_coeffs, s_probe)
    s11_t = -f_val / (poly.eps_r * e_val)
    s21_t = p_val / (poly.eps * e_val)
    is_diag = free_rows == free_cols

    def _fun(x: np.ndarray) -> np.ndarray:
        m = np.zeros((8, 8))
        m[free_rows, free_cols] = x
        m[free_cols, free_rows] = x
        vs, vl = solve_port_columns_schur_eigh(m, w_probe, sigma=0.0)
        e11 = (1.0 + 2j * vs[:, 0]) - s11_t
        e21 = (-2j * vl[:, 0]) - s21_t
        return np.concatenate([e11.real, e11.imag, e21.real, e21.imag])

    rng = np.random.default_rng(113)
    x0 = np.where(
        is_diag,
        rng.normal(0.0, 0.1, len(is_diag)),
        rng.uniform(0.3, 1.0, len(is_diag)) * rng.choice([-1.0, 1.0], len(is_diag)),
    )
    res = least_squares(_fun, x0, method="lm", max_nfev=2000)
    assert res.cost < 1e-8
    m_weak = np.zeros((8, 8))
    m_weak[free_rows, free_cols] = res.x
    m_weak[free_cols, free_rows] = res.x
    cm_weak = canonicalize_signs(CouplingMatrix.from_array(m_weak, "extended_box"))
    assert abs(float(cm_weak.matrix[3, 4])) < 0.10

    sm = run_space_mapping(
        cm_weak,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        max_iterations=8,
        target_rl_db=19.0,
    )
    assert sm.converged is True
    assert sm.final_rl_db >= 19.0



