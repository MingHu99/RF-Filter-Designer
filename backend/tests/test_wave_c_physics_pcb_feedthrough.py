"""Wave C regression tests: Planar M_ii sign, SIW CT, dual I/O taps, Diplexer/DR feedthroughs & ceramic HFSS, 7-layer Gerber, WS req_epoch."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.dr_bandstop_synth import synthesize_dr_filter
from app.core.matrix import CouplingMatrix
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.main import app
from app.services.planar_asm import apply_planar_asm_vector, build_planar_asm_var_plan
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
from bridge_em.gerber_export import export_pcb_gerber_bundle
from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script
from bridge_em.hfss_scripts import build_pyaedt_hfss_script
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.model_factory import build_model_from_payload
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from bridge_em.solvers import build_universal_aedt_script, extract_coaxial_port_planes


def _make_asymmetric_ct_matrix() -> CouplingMatrix:
    """3rd-order asymmetric triplet (CT) matrix with non-zero M_ii and asymmetric M_S1 != M_NL."""
    m = np.zeros((5, 5), dtype=np.float64)
    m[0, 1] = m[1, 0] = 1.15  # stronger input coupling
    m[3, 4] = m[4, 3] = 0.85  # weaker output coupling
    m[1, 2] = m[2, 1] = 0.88
    m[2, 3] = m[3, 2] = 0.88
    m[1, 3] = m[3, 1] = -0.45  # cross-coupling for finite TZ
    # Cameron A(Omega) = M + Omega*U: positive M_11 -> lower f1 -> longer L1; negative M_33 -> higher f3 -> shorter L3
    m[1, 1] = +0.65
    m[2, 2] = +0.0
    m[3, 3] = -0.65
    return CouplingMatrix.from_array(m, "custom")


def test_c1_microstrip_mii_sign_and_independent_io_taps() -> None:
    cm = _make_asymmetric_ct_matrix()
    for kind in ("microstrip_hairpin", "microstrip_open_loop", "microstrip_interdigital"):
        res = synthesize_microstrip_filter(
            cm,
            filter_kind=kind,  # type: ignore[arg-type]
            center_freq_mhz=5000.0,
            bandwidth_mhz=400.0,
            substrate_preset="rogers_4350b",
        )
        # Positive M_11 > 0 lowers f_1 -> resonator 1 MUST be strictly longer than nominal R2 and detuned R3!
        assert res.resonator_lengths_mm[0] > res.resonator_lengths_mm[1] > res.resonator_lengths_mm[2], (
            f"{kind} M_ii sign inverted: {res.resonator_lengths_mm}"
        )
        # Asymmetric M_S1 (1.15) != M_NL (0.85) -> distinct input & output tap offsets
        assert res.tap_offset_in_mm is not None and res.tap_offset_out_mm is not None
        assert abs(res.tap_offset_in_mm - res.tap_offset_out_mm) > 0.05

        params = microstrip_params_from_synth(res)
        assert params.tap_offset_in_mm == res.tap_offset_in_mm
        assert params.tap_offset_out_mm == res.tap_offset_out_mm
        model = build_microstrip_filter_model(params)
        p_in = next(p for p in model.parts if p.id == "port_in")
        p_out = next(p for p in model.parts if p.id == "port_out")
        assert p_in.primitives and p_out.primitives

        if kind == "microstrip_open_loop":
            # Individual open-loop resonators must preserve distinct detuned sides (not flattened to scalar side_nom!)
            ol_parts = [p for p in model.parts if p.id.startswith("open_loop_")]
            assert len(ol_parts) == 3
            names = [p.name for p in ol_parts]
            assert len(set(names)) == 3


def test_c1_siw_mii_detuning_and_rectangular_ct_layout() -> None:
    cm = _make_asymmetric_ct_matrix()
    m_zero = cm.matrix.copy()
    m_zero[1, 1] = 0.0
    m_zero[2, 2] = 0.0
    m_zero[3, 3] = 0.0
    cm_zero = CouplingMatrix.from_array(m_zero, "custom")

    for shape in ("rectangular", "circular", "hexagonal"):
        res = synthesize_siw_filter(
            cm,
            center_freq_mhz=10000.0,
            bandwidth_mhz=600.0,
            cavity_shape=shape,  # type: ignore[arg-type]
            substrate_preset="rogers_5880",
        )
        res_zero = synthesize_siw_filter(
            cm_zero,
            center_freq_mhz=10000.0,
            bandwidth_mhz=600.0,
            cavity_shape=shape,  # type: ignore[arg-type]
            substrate_preset="rogers_5880",
        )
        assert res.layout == "triplet_ct"
        assert len(res.cavities) == 3
        # Positive M_11 > 0 lowers f1 -> strictly LARGER cavity 1 vs M_ii=0 baseline;
        # Negative M_33 < 0 raises f3 -> strictly SMALLER cavity 3 vs M_ii=0 baseline!
        if shape == "rectangular":
            assert res.cavities[0].length_siw_mm > res_zero.cavities[0].length_siw_mm + 0.1
            assert abs(res.cavities[1].length_siw_mm - res_zero.cavities[1].length_siw_mm) < 1e-6
            assert res.cavities[2].length_siw_mm < res_zero.cavities[2].length_siw_mm - 0.1
            # Triangular CT placement: Cav 1 & Cav 3 share a wall at -Y while Cav 2 sits above at +Y
            assert res.cavities[0].center_y_mm < 0.0 and res.cavities[2].center_y_mm < 0.0
            assert res.cavities[1].center_y_mm > 0.0
        else:
            assert res.cavities[0].width_siw_mm > res_zero.cavities[0].width_siw_mm + 0.1
            assert abs(res.cavities[1].width_siw_mm - res_zero.cavities[1].width_siw_mm) < 1e-6
            assert res.cavities[2].width_siw_mm < res_zero.cavities[2].width_siw_mm - 0.1

        model = build_siw_filter_model(siw_params_from_synth(res))
        assert len(model.parts) >= 4


def test_c2_diplexer_and_dr_coax_feedthroughs_and_hfss_ceramic_material() -> None:
    dip = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=3,
            high_order=3,
            low_cavity_width_mm=24.0,
            high_cavity_width_mm=20.0,
            cavity_height_mm=28.0,
            low_rod_diameter_mm=6.5,
            high_rod_diameter_mm=5.5,
            low_rod_lengths_mm=(22.0, 22.0, 22.0),
            high_rod_lengths_mm=(19.0, 19.0, 19.0),
            low_iris_widths_mm=(9.0, 9.0),
            high_iris_widths_mm=(8.0, 8.0),
        )
    )
    dip_by_id = {p.id: p for p in dip.parts}
    assert dip.is_watertight is True
    # All 3 port endwalls must be perforated panels with circular coaxial through-holes (never a single solid slab)
    for w_prefix in ("diplexer_wall_x_neg", "diplexer_wall_x_pos_low", "diplexer_wall_x_pos_high"):
        wall_parts = [p for p in dip.parts if p.id.startswith(w_prefix)]
        assert len(wall_parts) >= 1
        assert any(
            type(pr).__name__ == "PerforatedPlatePrimitive3D" or len(wall_parts) >= 2
            for p in wall_parts
            for pr in p.primitives
        ), f"{w_prefix} lacks circular coaxial bore!"
    # All 3 ports must have hollow annular outer barrels, full-length annular PTFE & continuous feed pins
    for b_id in (
        "diplexer_port1_common_barrel",
        "diplexer_port2_low_barrel",
        "diplexer_port3_high_barrel",
    ):
        assert b_id in dip_by_id
        assert type(dip_by_id[b_id].primitives[0]).__name__ == "AnnularCylinderPrimitive3D"
    for ptfe_id in (
        "diplexer_port1_ptfe_insulator",
        "diplexer_port2_low_ptfe_insulator",
        "diplexer_port3_high_ptfe_insulator",
    ):
        assert ptfe_id in dip_by_id
        assert dip_by_id[ptfe_id].material == "ptfe"
    for pin_id in (
        "diplexer_port1_feed_pin",
        "diplexer_port2_low_feed_pin",
        "diplexer_port3_high_feed_pin",
    ):
        assert pin_id in dip_by_id
    # Output tap pin butt-joins zero-overlap ArcRootArmPrimitive3D saddle mating flush onto the last resonator rod
    low_res3 = dip_by_id["diplexer_low_res_3"].primitives[0]
    low_arm = dip_by_id["diplexer_port2_low_tap_arm"]
    low_pin = dip_by_id["diplexer_port2_low_feed_pin"].primitives[0]
    assert low_pin.center_start[0] == pytest.approx(low_arm.bounds_mm[1][0], abs=1e-5)
    assert low_arm.bounds_mm[0][0] <= low_res3.center_start[0] + low_res3.radius + 1e-5
    assert low_pin.center_start[0] >= low_res3.center_start[0] + low_res3.radius - 1e-6
    assert len(dip.metadata["coax_feedthroughs"]) == 3
    # extract_coaxial_port_planes must find all 3 Wave Ports on the stepped diplexer with exact X-axis normals!
    dip_ports = extract_coaxial_port_planes(dip)
    assert len(dip_ports) == 3
    assert dip_ports[0]["axis"] == "X" and dip_ports[0]["sign"] == -1.0
    assert dip_ports[1]["axis"] == "X" and dip_ports[1]["sign"] == +1.0
    assert dip_ports[2]["axis"] == "X" and dip_ports[2]["sign"] == +1.0
    # 3-port diplexer pyAEDT script must use .s3p Touchstone extension and have zero undefined `pref` variable!
    dip_pyaedt = build_pyaedt_hfss_script(
        filter_kind="diplexer_manifold",
        center_freq_mhz=2000.0,
        bandwidth_mhz=200.0,
        design_dict={"order": 6},
    )
    assert "_hfss.s3p" in dip_pyaedt
    assert "if pref in" not in dip_pyaedt

    dr = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=3,
            puck_diameter_mm=18.0,
            puck_height_mm=8.0,
            support_diameter_mm=10.0,
            support_height_mm=5.0,
            cavity_width_mm=30.0,
            cavity_height_mm=22.0,
            iris_widths_mm=(12.0, 12.0),
            ceramic_er=37.5,
            ceramic_tan_d=0.00008,
        )
    )
    dr_by_id = {p.id: p for p in dr.parts}
    assert dr.is_watertight is True
    for w_prefix in ("dr_housing_wall_x_neg", "dr_housing_wall_x_pos"):
        wall_parts = [p for p in dr.parts if p.id.startswith(w_prefix)]
        assert len(wall_parts) >= 1
        assert any(
            type(pr).__name__ == "PerforatedPlatePrimitive3D" or len(wall_parts) >= 2
            for p in wall_parts
            for pr in p.primitives
        ), f"{w_prefix} lacks circular coaxial bore!"
    for idx in (1, 2):
        assert type(dr_by_id[f"dr_port{idx}_barrel"].primitives[0]).__name__ == "AnnularCylinderPrimitive3D"
        assert dr_by_id[f"dr_port{idx}_ptfe_insulator"].material == "ptfe"
        assert f"dr_port{idx}_feed_pin" in dr_by_id
        # Tangential Y-axis rectangular crossbar aligned with azimuthal E_phi of TE01δ mode (planar 2D contact!)
        arm_part = dr_by_id[f"dr_port{idx}_te01d_probe_arm"]
        arm_dx = arm_part.bounds_mm[1][0] - arm_part.bounds_mm[0][0]
        arm_dy = arm_part.bounds_mm[1][1] - arm_part.bounds_mm[0][1]
        arm_dz = arm_part.bounds_mm[1][2] - arm_part.bounds_mm[0][2]
        assert arm_dy > max(arm_dx, arm_dz)
    # extract_coaxial_port_planes must find both coaxial Wave Ports on the DR filter!
    dr_ports = extract_coaxial_port_planes(dr)
    assert len(dr_ports) == 2
    assert dr.metadata["ceramic_er"] == 37.5
    assert dr.metadata["ceramic_tan_d"] == 0.00008
    assert len(dr.metadata["coax_feedthroughs"]) == 2

    # Verify BOTH pyAEDT and native COM HFSS scripts encode BOTH er and tan_d into DR ceramic material name!
    pyaedt_src = build_pyaedt_hfss_script(
        filter_kind="dielectric_resonator",
        center_freq_mhz=3500.0,
        bandwidth_mhz=100.0,
        design_dict={"order": 3, "ceramic_er": 37.5, "ceramic_tan_d": 0.00008},
    )
    assert "DR_CERAMIC_ER = 37.5000" in pyaedt_src
    assert "DR_CERAMIC_TAND = 0.000080" in pyaedt_src
    assert "_td{" in pyaedt_src
    assert "if pref in" not in pyaedt_src
    assert "DR_Quartz_Support" in pyaedt_src
    assert 'if "dr_puck" in low or "ceramic" in low:' in pyaedt_src

    com_src = build_universal_aedt_script(
        filter_kind="dielectric_resonator",
        order=3,
        study_type="driven_modal",
        center_freq_mhz=3500.0,
        bandwidth_mhz=100.0,
        step_path="dr.step",
        project_path="dr.aedt",
        s2p_path="dr.s2p",
        status_path="status.json",
        bbox_min_mm=(-50.0, -20.0, -3.0),
        bbox_max_mm=(50.0, 20.0, 25.0),
        port_planes=dr_ports,
        native_coax_spec=None,
        ceramic_er=37.5,
        ceramic_tan_d=0.00008,
    )
    assert '"ceramic_er": 37.5' in com_src
    assert '"ceramic_tan_d": 8e-05' in com_src
    assert "DR_Ceramic_er%.2f_td%.6f" in com_src
    assert "DR_Quartz_Support" in com_src
    assert "'dr_puck' in low or 'ceramic' in low" in com_src

    # Verify synthesize_dr_filter computes & returns ceramic_tan_d from preset Qf/f0
    m_inline = _make_asymmetric_ct_matrix().matrix.copy()
    m_inline[1, 3] = m_inline[3, 1] = 0.0
    dr_synth = synthesize_dr_filter(
        CouplingMatrix.from_array(m_inline, "inline"),
        center_freq_mhz=3500.0,
        bandwidth_mhz=100.0,
        ceramic_preset="zst_36",
    )
    assert 0.0 < dr_synth["ceramic_tan_d"] < 0.001


def test_c4_production_7layer_gerber_soldermask_relief_and_edge_launch() -> None:
    cm = _make_asymmetric_ct_matrix()
    res = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        substrate_preset="rogers_4350b",
    )
    model = build_microstrip_filter_model(microstrip_params_from_synth(res))
    bundle = export_pcb_gerber_bundle(model)
    files = bundle["files"]
    expected_layers = {
        "top_copper.gtl",
        "bottom_ground.gbl",
        "top_soldermask.gts",
        "bottom_soldermask.gbs",
        "top_silkscreen.gto",
        "board_outline.gko",
        "drill_vias.drl",
    }
    assert set(files.keys()) == expected_layers
    for fname in (
        "top_copper.gtl",
        "bottom_ground.gbl",
        "top_soldermask.gts",
        "bottom_soldermask.gbs",
        "top_silkscreen.gto",
        "board_outline.gko",
    ):
        txt = files[fname]
        assert "%FSLAX35Y35*%" in txt
        assert "%MOMM*%" in txt
        assert "M02*" in txt
    # Top soldermask must open RF relief window (G36..G37 dark region)
    assert "G36*" in files["top_soldermask.gts"] and "G37*" in files["top_soldermask.gts"]
    # Bottom soldermask must open SMA edge-launch ground solder tabs
    assert "G36*" in files["bottom_soldermask.gbs"]
    # Edge-launch ports & CPWG ground stitching vias detected and emitted into Excellon drill file
    summary = bundle["summary"]
    assert summary["soldermask_relief_enabled"] is True
    assert summary["edge_launch_port_count"] == 2
    assert summary["cpwg_stitch_via_count"] >= 4
    assert summary["drill_hole_count"] >= summary["cpwg_stitch_via_count"]
    assert "T01C" in files["drill_vias.drl"]


def test_c5_ws_tune_echoes_req_epoch() -> None:
    cm = _make_asymmetric_ct_matrix()
    client = TestClient(app)
    with client.websocket_connect("/ws/tune") as ws:
        ws.send_json(
            {
                "type": "simulate",
                "client_ts": 123.45,
                "req_epoch": 42,
                "matrix": cm.matrix.tolist(),
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 51,
                "span_factor": 3.0,
                "unloaded_q": None,
                "filter_type": "bandpass",
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "response"
        assert msg["req_epoch"] == 42
        assert len(msg["data"]["freq_mhz"]) == 51


def test_round2_regressions_asm_tap_actuation_siw_ct_and_gerber_guard() -> None:
    """Lock in Carbon + Astra Wave C Round 1 findings (tap actuation, uniform open-loop Mii, SIW CT 10% FBW, Gerber guard)."""
    cm = _make_asymmetric_ct_matrix()

    # 1. Planar ASM tap_offset actuation MUST update tap_offset_in_mm / tap_offset_out_mm so 3D port Y moves!
    hp = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5000.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
    )
    base_pl = {
        "filter_kind": "microstrip_hairpin",
        "order": 3,
        "substrate_preset": "rogers_4350b",
        "substrate_er": hp.substrate["er"],
        "substrate_tan_d": hp.substrate["tan_d"],
        "substrate_height_mm": hp.substrate["height_mm"],
        "copper_thickness_mm": hp.substrate["copper_thickness_mm"],
        "feed_width_mm": hp.feed_width_mm,
        "feed_length_mm": hp.feed_length_mm,
        "strip_widths_mm": [hp.resonator_width_mm] * 3,
        "strip_lengths_mm": list(hp.resonator_lengths_mm),
        "gaps_mm": list(hp.coupling_gaps_mm),
        "tap_offset_mm": hp.tap_offset_mm,
        "tap_offset_in_mm": hp.tap_offset_in_mm,
        "tap_offset_out_mm": hp.tap_offset_out_mm,
    }
    plan_asym = build_planar_asm_var_plan(base_pl, cm.matrix, symmetric=False)
    names_asym = [v.name for v in plan_asym]
    assert "tap_offset_in" in names_asym and "tap_offset_out" in names_asym
    x0 = np.array([v.init_val for v in plan_asym], dtype=np.float64)
    x1 = x0.copy()
    x1[names_asym.index("tap_offset_in")] += 0.45
    x1[names_asym.index("tap_offset_out")] -= 0.30
    pl1, _ = apply_planar_asm_vector(base_pl, plan_asym, x1, snap_grid_mm=0.01)
    assert abs(pl1["tap_offset_in_mm"] - base_pl["tap_offset_in_mm"]) > 0.30
    assert abs(pl1["tap_offset_out_mm"] - base_pl["tap_offset_out_mm"]) > 0.20
    m0 = build_model_from_payload(base_pl)
    m1 = build_model_from_payload(pl1)
    p1_y0 = float(next(p for p in m0.parts if p.id == "port_in").vertices[:, 1].mean())
    p1_y1 = float(next(p for p in m1.parts if p.id == "port_in").vertices[:, 1].mean())
    assert abs(p1_y1 - p1_y0) > 0.25

    # Symmetric mode must ALSO propagate tap_offset to tap_offset_in_mm & tap_offset_out_mm
    plan_sym = build_planar_asm_var_plan(base_pl, cm.matrix, symmetric=True)
    names_sym = [v.name for v in plan_sym]
    assert "tap_offset" in names_sym
    xs = np.array([v.init_val for v in plan_sym], dtype=np.float64)
    xs[names_sym.index("tap_offset")] += 0.40
    pl_sym, _ = apply_planar_asm_vector(base_pl, plan_sym, xs, snap_grid_mm=0.01)
    assert pl_sym["tap_offset_in_mm"] == pl_sym["tap_offset_mm"]
    assert pl_sym["tap_offset_out_mm"] == pl_sym["tap_offset_mm"]

    # 2. Uniformly detuned open-loop (M_11 == M_22 == M_33 = +0.5) must enlarge open_loop_side_mm in 3D CAD
    m_uni = cm.matrix.copy()
    m_uni[1, 1] = m_uni[2, 2] = m_uni[3, 3] = +0.5
    m_nom = cm.matrix.copy()
    m_nom[1, 1] = m_nom[2, 2] = m_nom[3, 3] = 0.0
    ol_uni = synthesize_microstrip_filter(
        CouplingMatrix.from_array(m_uni, "custom"),
        filter_kind="microstrip_open_loop",
        center_freq_mhz=5000.0,
        bandwidth_mhz=400.0,
    )
    ol_nom = synthesize_microstrip_filter(
        CouplingMatrix.from_array(m_nom, "custom"),
        filter_kind="microstrip_open_loop",
        center_freq_mhz=5000.0,
        bandwidth_mhz=400.0,
    )
    assert ol_uni.open_loop_side_mm is not None and ol_nom.open_loop_side_mm is not None
    assert ol_uni.open_loop_side_mm > ol_nom.open_loop_side_mm + 0.05

    # 3. Rectangular SIW triplet_ct at 10% FBW preserves (0,0) T-junction via & uses orthogonal EqWall iris cuts
    siw_ct = synthesize_siw_filter(
        cm,
        center_freq_mhz=10000.0,
        bandwidth_mhz=1000.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
    )
    siw_mdl = build_siw_filter_model(siw_params_from_synth(siw_ct))
    vias_xy = [(float(x), float(y)) for x, y, _ in (siw_mdl.metadata.get("via_hits_xy_d_mm") or ())]
    assert any(abs(vx) < 0.25 and abs(vy) < 0.25 for vx, vy in vias_xy), "T-junction (0,0) via deleted!"
    eq_script = build_native_planar_or_siw_hfss_script(
        siw_mdl,
        project_path="siw_ct.aedt",
        s2p_out_path="siw_ct.s2p",
        center_freq_mhz=10000.0,
        bandwidth_mhz=1000.0,
    )
    assert "if shape == \"rectangular\":" in eq_script

    # 4. Gerber exporter rejects non-planar 3D cavity/DR/diplexer families
    dr_mdl = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=2,
            puck_diameter_mm=16.0,
            puck_height_mm=7.0,
            support_diameter_mm=9.0,
            support_height_mm=4.0,
            cavity_width_mm=28.0,
            cavity_height_mm=20.0,
            iris_widths_mm=(10.0,),
        )
    )
    with pytest.raises(ValueError, match="planar microstrip and SIW"):
        export_pcb_gerber_bundle(dr_mdl)
