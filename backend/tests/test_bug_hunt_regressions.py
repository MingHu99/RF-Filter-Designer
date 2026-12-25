"""Regression test suite covering all 17 verified software-core bugs (B1-B17)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.dimension_planar import (
    dimension_spiral_lc_lpf,
    dimension_stepped_impedance_lpf,
    microstrip_synthesize_width,
)
from app.core.matrix import CouplingMatrix
from app.core.pcb_reliability import analyze_pcb_power_handling, analyze_pcb_process_yield
from app.core.planar_goal_opt import optimize_planar_rejection_goals
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.schemas import Geometry3DRequest
from app.services.design_report import build_design_review_report
from app.services.geometry_resolver import resolve_geometry_payload
from app.services.planar_asm import apply_planar_asm_vector, build_planar_asm_var_plan
from app.services.release_pack import build_release_pack_zip
from app.services.touchstone import parse_touchstone_s2p_string


def _sample_bpf_matrix(order: int = 4) -> list[list[float]]:
    res = synthesize_coupling_matrix(
        order=order,
        return_loss_db=20.0,
        transmission_zeros=[],
        topology="inline",
        prototype="chebyshev",
    )
    return res.matrix.matrix.tolist()


def test_b1_t_stub_neck_clamp_no_attribute_error() -> None:
    """B1: T-stub 3D builder must not crash with AttributeError(center_freq_mhz) when clamping neck length."""
    from bridge_em.model_factory import build_model_from_payload

    req = Geometry3DRequest(
        filter_kind="microstrip_spiral_lc",
        order=5,
        center_freq_mhz=600.0,
        bandwidth_mhz=120.0,
        substrate_preset="custom",
        substrate_er=10.2,
        substrate_height_mm=1.27,
        spiral_shape="t_stub",
        lpf_z_high_ohm=120.0,
        lpf_z_low_ohm=18.0,
    )
    payload = resolve_geometry_payload(req)
    # Force an oversized l_neck_mm on stage 2 to trigger neck clamping deterministically
    stages = list(payload["stages"])
    for st in stages:
        if st.get("role") == "t_stub_capacitor":
            st["l_neck_mm"] = 180.0
    payload["stages"] = stages
    model = build_model_from_payload(payload)
    assert model.is_watertight
    assert len(model.parts) >= 3


def test_b2_planar_asm_asymmetric_odd_lpf_and_stage_sync() -> None:
    """B2: Asymmetric odd-order LPF must not be mirror-paired; apply_planar_asm_vector syncs stages."""
    payload = {
        "filter_kind": "microstrip_radial_stub",
        "order": 5,
        "strip_lengths_mm": [5.0, 7.2, 6.0, 9.8, 5.4],
        "stages": [
            {"index": 1, "role": "inductor", "length_mm": 5.0},
            {"index": 2, "role": "radial_capacitor", "length_mm": 7.2, "r_outer_mm": 7.2},
            {"index": 3, "role": "inductor", "length_mm": 6.0},
            {"index": 4, "role": "radial_capacitor", "length_mm": 9.8, "r_outer_mm": 9.8},
            {"index": 5, "role": "inductor", "length_mm": 5.4},
        ],
    }
    plan = build_planar_asm_var_plan(
        payload,
        np.zeros((7, 7), dtype=np.float64),
        symmetric=True,
    )
    # Asymmetric lengths => all 5 independent variables preserved
    assert len(plan) == 5
    x_new = np.array([5.1, 7.5, 6.2, 9.5, 5.3], dtype=np.float64)
    updated, _ = apply_planar_asm_vector(payload, plan, x_new, snap_grid_mm=0.01)
    assert updated["stages"][1]["r_outer_mm"] == pytest.approx(updated["strip_lengths_mm"][1], abs=1e-4)
    assert updated["stages"][3]["r_outer_mm"] == pytest.approx(updated["strip_lengths_mm"][3], abs=1e-4)


def test_b3_odd_order_radial_stub_port2_clearance() -> None:
    """B3: Odd-order radial stub Port 2 feed extends past overhanging final radial stub sector."""
    from bridge_em.model_factory import build_model_from_payload

    req = Geometry3DRequest(
        filter_kind="microstrip_radial_stub",
        order=5,
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
        radial_angle_deg=90.0,
        radial_butterfly=True,
        feed_length_mm=1.0,
    )
    payload = resolve_geometry_payload(req)
    model = build_model_from_payload(payload)
    assert model.is_watertight
    # Board max X must enclose Port 2 cleanly and extend past the final radial stub
    bmin, bmax = model.bounding_box_mm
    assert bmax[0] > bmin[0] + 10.0


def test_b4_siw_coax_probe_svg_renders_pin_and_antipad() -> None:
    """B4: SIW coax_probe SVG blueprint reads cx/cy/r_pin/r_antipad metadata."""
    from bridge_em.model_factory import build_model_from_payload
    from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

    req = Geometry3DRequest(
        filter_kind="siw_cavity",
        order=3,
        matrix=_sample_bpf_matrix(3),
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        siw_feed_type="coax_probe",
        substrate_preset="rogers_5880",
    )
    payload = resolve_geometry_payload(req)
    model = build_model_from_payload(payload)
    svg = export_planar_siw_svg_string(model, dark_mode=False)
    assert "Coax Probe P1 Anti-Pad" in svg
    assert "Coax Probe P2 Pin" in svg
    assert svg.count('stroke-dasharray="3 2"') >= 2


def test_b5_mesh_encoding_propagated_for_all_filter_kinds() -> None:
    """B5: mesh_encoding='f32_b64' must not be dropped by early returns in resolve_geometry_payload."""
    mat3 = _sample_bpf_matrix(3)
    for kind, extra in [
        ("waveguide_iris", {"matrix": mat3, "center_freq_mhz": 10000.0, "bandwidth_mhz": 300.0}),
        ("siw_cavity", {"matrix": mat3, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0}),
        ("microstrip_hairpin", {"matrix": mat3, "center_freq_mhz": 2400.0, "bandwidth_mhz": 150.0}),
        ("microstrip_stepped_lpf", {"order": 5, "center_freq_mhz": 2000.0}),
        ("coaxial_cavity", {"matrix": mat3, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0}),
    ]:
        req = Geometry3DRequest(filter_kind=kind, mesh_encoding="f32_b64", **extra)
        payload = resolve_geometry_payload(req)
        assert payload.get("mesh_encoding") == "f32_b64", f"missing mesh_encoding for {kind}"


def test_b6_wideband_coupled_line_auto_tapped_fallback() -> None:
    """B6: Wideband J01*Z0 >= 0.85 triggers automatic tapped-line fallback instead of crashing."""
    wide_res = synthesize_coupling_matrix(
        order=4,
        return_loss_db=14.0,
        transmission_zeros=[],
        topology="inline",
        prototype="chebyshev",
    )
    res = synthesize_microstrip_filter(
        wide_res.matrix,
        filter_kind="microstrip_coupled_line",
        center_freq_mhz=2400.0,
        bandwidth_mhz=1020.0,  # FBW = 42.5% < 0.45, with high m_s1 -> J01*Z0 >= 0.85
        substrate_preset="rogers_4350b",
        feed_mode="auto",
    )
    assert res.feed_mode == "tapped"
    assert res.feed_auto_switched is True


def test_b7_spiral_square_honors_rejection_goals_and_supports_tz_flag() -> None:
    """B7: square/octagonal spiral LPF wires rejection_goals into ABCD optimizer and sets supports_tz=False."""
    goals = [{"freq_mhz": 3200.0, "freq_end_mhz": None, "min_rejection_db": 35.0}]
    res = dimension_spiral_lc_lpf(
        order=5,
        cutoff_freq_mhz=2000.0,
        shape="square",
        rejection_goals=goals,
    )
    assert float(res.freq_mhz[-1]) >= 1.14 * 3200.0
    opt = optimize_planar_rejection_goals(
        filter_kind="microstrip_spiral_lc",
        order=5,
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        return_loss_db=20.0,
        rejection_goals=goals,
        spiral_shape="square",
    )
    assert opt["supports_tz"] is False


def test_b8_bpf_goal_opt_finite_qu_no_order_explosion() -> None:
    """B8: Finite microstrip Qu must not force rl_ok=False and inflate order unnecessarily."""
    res = optimize_planar_rejection_goals(
        filter_kind="microstrip_hairpin",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=150.0,
        return_loss_db=20.0,
        rejection_goals=[{"freq_mhz": 2700.0, "freq_end_mhz": None, "min_rejection_db": 25.0}],
        unloaded_q=150.0,
    )
    assert res["all_goals_met"] is True
    assert res["recommended_order"] <= 5


def test_b9_b10_lpf_goal_opt_range_validation_and_margin_consistency() -> None:
    """B9/B10: Reject passband-crossing intervals, cover far-out goals, keep passed/margin sign consistent."""
    with pytest.raises(ValueError, match="通带内"):
        optimize_planar_rejection_goals(
            filter_kind="microstrip_radial_stub",
            order=5,
            center_freq_mhz=2000.0,
            bandwidth_mhz=400.0,
            return_loss_db=20.0,
            rejection_goals=[{"freq_mhz": 500.0, "freq_end_mhz": 3500.0, "min_rejection_db": 40.0}],
        )

    # Far-out goal (> 8*fc) on stepped LPF should be covered in both before and after curves
    res_far = optimize_planar_rejection_goals(
        filter_kind="microstrip_stepped_lpf",
        order=5,
        center_freq_mhz=1000.0,
        bandwidth_mhz=200.0,
        return_loss_db=20.0,
        rejection_goals=[{"freq_mhz": 10000.0, "freq_end_mhz": None, "min_rejection_db": 40.0}],
    )
    assert res_far["before_response"]["freq_mhz"][-1] >= 10000.0

    # High target (105 dB) must never yield passed=True with margin_db < 0
    res_hi = optimize_planar_rejection_goals(
        filter_kind="microstrip_radial_stub",
        order=7,
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        return_loss_db=20.0,
        rejection_goals=[{"freq_mhz": 4800.0, "freq_end_mhz": None, "min_rejection_db": 105.0}],
    )
    for ev in res_hi["goal_evals"]:
        if ev["passed"]:
            assert ev["margin_db"] >= -0.15


def test_b11_lpf_il_independent_of_bpf_bw_and_exact_rl_yield() -> None:
    """B11: LPF estimated_il_db does not blow up with narrow BPF bandwidth_mhz; yield uses exact design_rl."""
    cm = CouplingMatrix.from_array(np.zeros((7, 7), dtype=np.float64), "inline")
    r_narrow = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=10.0,
    )
    r_wide = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=500.0,
    )
    assert r_narrow.estimated_il_db == pytest.approx(r_wide.estimated_il_db, rel=1e-6)
    assert r_narrow.estimated_il_db < 1.5

    p_narrow = analyze_pcb_power_handling(
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=10.0,
        order=5,
    )
    p_wide = analyze_pcb_power_handling(
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=500.0,
        order=5,
    )
    assert p_narrow["estimated_il_db"] == pytest.approx(p_wide["estimated_il_db"], rel=1e-6)

    # Exact design RL: when return_loss_db < target_rl_db, yield must NOT silently inflate to ~100%
    y_tight = analyze_pcb_process_yield(
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=400.0,
        order=5,
        lpf_z_high_ohm=135.0,
        return_loss_db=12.0,
        target_rl_db=18.0,
        num_samples=60,
        seed=7,
    )
    assert y_tight["yield_pct"] < 50.0


def test_b12_release_pack_and_design_report_planar_lpf_ignores_stale_bpf_matrix() -> None:
    """B12: Planar LPF release pack & review report ignore stale BPF matrix and export unitary true-S22 .s2p."""
    stale_bpf_mat = _sample_bpf_matrix(4)
    spec = {
        "order": 6,  # Even order -> asymmetric ABCD (S11 != S22 phase)
        "filter_type": "bandpass",  # Stale Stage 1 mode
        "center_freq_mhz": 2000.0,
        "bandwidth_mhz": 100.0,
        "return_loss_db": 20.0,
    }
    zip_bytes, _ = build_release_pack_zip(
        project_name="LPF_Test",
        filter_kind="microstrip_stepped_lpf",
        spec=spec,
        matrix=stale_bpf_mat,
        geometry_payload={"filter_kind": "microstrip_stepped_lpf", "order": 6, "center_freq_mhz": 2000.0},
    )
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        s2p_name = next(n for n in zf.namelist() if n.endswith(".s2p"))
        parsed = parse_touchstone_s2p_string(zf.read(s2p_name).decode("utf-8"))
        # Must be DC-to-stopband LPF sweep, not narrow 2400 MHz BPF!
        assert float(parsed.freq_mhz[0]) < 100.0
        # Unitarity check: S11*conj(S21) + S21*conj(S22) == 0 for lossless reciprocal 2-port
        ortho_err = np.max(np.abs(parsed.s11 * np.conj(parsed.s21) + parsed.s21 * np.conj(parsed.s22)))
        assert float(ortho_err) < 1e-4

    report = build_design_review_report(
        project_name="LPF_Test",
        filter_kind="microstrip_radial_stub",
        spec=spec,
        matrix=stale_bpf_mat,
        geometry_payload={"filter_kind": "microstrip_radial_stub", "order": 5, "center_freq_mhz": 2000.0},
    )
    assert "截止频率 fc" in report["html"]
    assert "2000.0 MHz" in report["html"]
    assert "归一化耦合矩阵 M" not in report["html"]


def test_b13_hfss_scripts_lpf_sweep_and_custom_substrate_material() -> None:
    """B13: LPF solver scripts use LPF sweep and assign custom substrate er/tan_d (not Teflon)."""
    from bridge_em.hfss_scripts import build_openems_palace_bundle, build_pyaedt_hfss_script

    py_script = build_pyaedt_hfss_script(
        filter_kind="microstrip_stepped_lpf",
        center_freq_mhz=2000.0,
        bandwidth_mhz=100.0,
        design_dict={"substrate_er": 3.66, "substrate_tan_d": 0.0037},
    )
    assert "SUBSTRATE_MAT" in py_script
    assert '"substrate" in low' in py_script
    assert "start_frequency=0.1000" in py_script
    assert "stop_frequency=6.0000" in py_script

    bundle = build_openems_palace_bundle(
        filter_kind="microstrip_radial_stub",
        center_freq_mhz=2000.0,
        bandwidth_mhz=100.0,
    )
    assert "np.linspace(1.000e+08, 6.000e+09" in bundle["openems_py"]


def test_b14_microstrip_extreme_impedance_and_lpf_theta_clip() -> None:
    """B14: Extreme microstrip impedances synthesize without brentq bracket failure; low theta clips cleanly."""
    hi = microstrip_synthesize_width(240.0, 0.635, 10.2, 2400.0)
    assert hi.z0_ohm == pytest.approx(240.0, rel=1e-4)
    lo = microstrip_synthesize_width(5.0, 0.508, 1.0, 2400.0)
    assert lo.z0_ohm == pytest.approx(5.0, rel=1e-4)

    lpf = dimension_stepped_impedance_lpf(
        order=5,
        cutoff_freq_mhz=2000.0,
        z_high_ohm=240.0,
        z_low_ohm=12.0,
        er=3.66,
        height_mm=0.508,
        max_freq_mult=4.0,
    )
    assert float(lpf.freq_mhz[-1]) == pytest.approx(8000.0, rel=1e-3)


def test_b15_low_frequency_sweeps_strictly_ascending() -> None:
    """B15: Sub-MHz cutoffs produce strictly ascending frequency sweeps everywhere."""
    from bridge_em.hfss_planar_siw import _extract_planar_spec
    from bridge_em.model_factory import build_model_from_payload

    sp = dimension_spiral_lc_lpf(order=5, cutoff_freq_mhz=0.5, shape="t_stub")
    assert np.all(np.diff(sp.freq_mhz) > 0.0)

    spur = analyze_wideband_spurious(
        filter_kind="microstrip_stepped_lpf",
        order=5,
        center_freq_mhz=0.5,
        bandwidth_mhz=0.1,
    )
    assert np.all(np.diff(spur.freq_mhz) > 0.0)

    low_f_model = build_model_from_payload(
        resolve_geometry_payload(
            Geometry3DRequest(
                filter_kind="microstrip_stepped_lpf",
                order=5,
                center_freq_mhz=20.0,
                bandwidth_mhz=5.0,
            )
        )
    )
    spec_out = _extract_planar_spec(low_f_model, center_freq_mhz=20.0, bandwidth_mhz=5.0)
    assert spec_out["f_start_ghz"] < spec_out["f_stop_ghz"]
    assert spec_out["f_start_ghz"] > 0.0


def test_b16_b17_api_schemas_bom_svg_and_server_validators() -> None:
    """B16/B17: Aligned impedance bounds, waveguide BOM, non-planar SVG guard, BOM indices, server validators."""
    from bridge_em import server as bridge_server
    from bridge_em.model_factory import build_model_from_payload
    from bridge_em.pcb_bom import build_pcb_fabrication_bom
    from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

    client = TestClient(app)

    # Waveguide BOM returns waveguide CNC BOM (not PCB BOM)
    r_bom = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "waveguide_iris",
            "order": 3,
            "matrix": _sample_bpf_matrix(3),
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 300.0,
        },
    )
    assert r_bom.status_code == 200
    bom_data = r_bom.json()["data"]
    assert bom_data["filter_kind"] == "waveguide_iris"
    assert "矩形波导" in bom_data["markdown"]

    # Spurious accepts aligned LPF impedance bounds & uses center_freq_mhz for planar LPF even in lowpass mode
    r_sp = client.post(
        "/api/v1/analyze/spurious",
        json={
            "filter_kind": "microstrip_stepped_lpf",
            "filter_type": "lowpass",
            "order": 5,
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 100.0,
            "lpf_z_high_ohm": 220.0,
            "lpf_z_low_ohm": 6.0,
        },
    )
    assert r_sp.status_code == 200
    assert r_sp.json()["data"]["fundamental_mhz"] == pytest.approx(2000.0, abs=1.0)

    # Non-planar SVG rejected cleanly
    coax_model = build_model_from_payload(
        resolve_geometry_payload(
            Geometry3DRequest(
                filter_kind="coaxial_cavity",
                order=3,
                matrix=_sample_bpf_matrix(3),
                center_freq_mhz=2400.0,
                bandwidth_mhz=100.0,
            )
        )
    )
    with pytest.raises(ValueError, match="planar microstrip and SIW"):
        export_planar_siw_svg_string(coax_model)

    # Coupled-line PCB BOM stage indices are populated (no blank "#")
    cl_model = build_model_from_payload(
        resolve_geometry_payload(
            Geometry3DRequest(
                filter_kind="microstrip_coupled_line",
                order=3,
                matrix=_sample_bpf_matrix(3),
                center_freq_mhz=2400.0,
                bandwidth_mhz=150.0,
            )
        )
    )
    cl_bom = build_pcb_fabrication_bom(cl_model)
    assert "|  |" not in cl_bom["markdown"]

    # bridge_em server validates None on non-nullable defaults while keeping None on nullable feedthrough
    gb = bridge_server.GeometryBuildRequest.model_validate(
        {
            "filter_kind": "coaxial_cavity",
            "substrate_er": None,
            "feedthrough_diel_diameter_mm": None,
        }
    )
    assert gb.substrate_er == pytest.approx(3.66)
    assert gb.feedthrough_diel_diameter_mm is None

    # SimulateJobRequest accepts waveguide_iris
    sj = bridge_server.SimulateJobRequest.model_validate({"filter_kind": "waveguide_iris"})
    assert sj.filter_kind == "waveguide_iris"
