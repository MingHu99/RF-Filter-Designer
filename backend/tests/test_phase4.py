"""Phase 4 verification suite: Coupling Matrix Extraction & Diagnostics Engine (CME)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.cme import (
    extract_coupling_matrix,
    generate_synthetic_measured_s2p_data,
)
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.touchstone import export_raw_s2p_string, parse_touchstone_s2p_string

client = TestClient(app)


def test_phase4_cme_core_is_zero_io() -> None:
    """AST guard: backend/app/core/cme.py must remain strictly zero-IO."""
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os"}
    path = Path(__file__).resolve().parents[1] / "app" / "core" / "cme.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden IO import '{root}' in cme.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden IO import '{root}' in cme.py"


@pytest.mark.parametrize(
    ("name", "order", "tzs", "topology"),
    [
        ("4-2 CQ", 4, [complex(0.0, -1.5), complex(0.0, 1.5)], "cq"),
        ("4-1 CT", 4, [complex(0.0, 1.8)], "ct"),
        (
            "4-4 Fully Canonical",
            4,
            [complex(0.0, -2.1), complex(0.0, -1.35), complex(0.0, 1.35), complex(0.0, 2.1)],
            "folded",
        ),
        ("6-2 Folded", 6, [complex(0.0, -1.4), complex(0.0, 1.4)], "folded"),
        ("8-2 Folded", 8, [complex(0.0, -1.35), complex(0.0, 1.35)], "folded"),
    ],
)
def test_cme_blind_noise_free_roundtrip_under_1e_6(
    name: str, order: int, tzs: list[complex], topology: str
) -> None:
    """DoD 1: Blind M -> S -> CME -> M' round-trip matches rotation equivalence < 1e-6."""
    cm_true = synthesize_coupling_matrix(order, 20.0, tzs, topology=topology).matrix
    sim = simulate_coupling_matrix(cm_true, 2400.0, 100.0, num_points=201, span_factor=3.0)

    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=order,
        target_topology=topology,
        target_matrix=None,
        remove_port_phase=True,
        fit_loss="uniform",
    )
    assert res.converged, f"{name} failed to converge (rmse={res.complex_rmse})"
    assert res.complex_rmse < 1e-6, f"{name} complex RMSE too large: {res.complex_rmse}"
    assert cm_true.signature().is_rotation_equivalent(
        res.extracted_matrix.signature(), tol=1e-6
    ), f"{name} blind extracted matrix is not rotation-equivalent within 1e-6"


@pytest.mark.parametrize(
    ("seed", "order", "tzs", "topology"),
    [
        (101, 4, [complex(0.0, -1.5), complex(0.0, 1.5)], "cq"),
        (202, 6, [complex(0.0, -1.4), complex(0.0, 1.4)], "folded"),
        (303, 8, [complex(0.0, -1.35), complex(0.0, 1.35)], "folded"),
    ],
)
def test_cme_noisy_lossy_detuned_phase_loaded_closed_loop_4_6_8_order(
    seed: int, order: int, tzs: list[complex], topology: str
) -> None:
    """DoD 2: 4/6/8-order +/-15% detuned + Qu=2500 + random 0-360 deg phase + -60 dB noise via .s2p."""
    rng = np.random.default_rng(seed)
    ideal = synthesize_coupling_matrix(order, 20.0, tzs, topology=topology).matrix
    p1_deg = float(rng.uniform(0.0, 360.0))
    p2_deg = float(rng.uniform(0.0, 360.0))
    sl1 = float(rng.uniform(-0.35, 0.35))
    sl2 = float(rng.uniform(-0.35, 0.35))

    cm_true, f_mhz, s11, s21, s22 = generate_synthetic_measured_s2p_data(
        ideal_cm=ideal,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        detune_pct=15.0,
        unloaded_q=2500.0,
        port1_phase_deg=p1_deg,
        port2_phase_deg=p2_deg,
        port1_slope_rad=sl1,
        port2_slope_rad=sl2,
        noise_db=-60.0,
        num_points=251,
        span_factor=3.0,
        seed=seed,
    )

    # Round-trip through Touchstone .s2p text serialization & scikit-rf parsing
    s2p_text = export_raw_s2p_string(f_mhz, s11, s21, s22, name=f"noisy_{order}")
    parsed = parse_touchstone_s2p_string(s2p_text)

    res = extract_coupling_matrix(
        freq_mhz=parsed.freq_mhz,
        s11=parsed.s11,
        s21=parsed.s21,
        s22=parsed.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=order,
        target_topology=topology,
        target_matrix=ideal,
        remove_port_phase=True,
        fit_loss="uniform",
    )

    assert res.converged
    max_elem_err = float(np.max(np.abs(res.extracted_matrix.matrix - cm_true.matrix)))
    rel_elem_err_pct = 100.0 * max_elem_err / float(np.max(np.abs(cm_true.matrix)))
    assert rel_elem_err_pct < 1.5, f"Order {order} element error {rel_elem_err_pct:.2f}% >= 1.5%"
    assert res.passband_rmse_db < 0.2, f"Order {order} passband RMSE {res.passband_rmse_db:.3f} dB >= 0.2"
    assert res.mean_unloaded_q is not None
    assert abs(res.mean_unloaded_q - 2500.0) / 2500.0 < 0.05


def test_cme_nonuniform_qu_detuning_sign_cropping_and_smoothing() -> None:
    """Verify non-uniform Q_u extraction, physical df sign convention, cropping, and SG smoothing."""
    ideal = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    ).matrix
    m_detuned = ideal.matrix.copy()
    # Shift cavity 1 UP by +5 MHz => delta_M11 = -2*df/BW = -0.10
    # Shift cavity 2 DOWN by -8 MHz => delta_M22 = +0.16
    m_detuned[1, 1] -= 0.10
    m_detuned[2, 2] += 0.16
    cm_true = CouplingMatrix.from_array(m_detuned, "cq")

    true_qs = [1400.0, 3200.0, 1800.0, 3800.0]
    sim = simulate_coupling_matrix(
        cm_true,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_points=301,
        span_factor=4.0,
        unloaded_q=true_qs,
    )
    # Add mild port phase + -65 dB noise
    omega = sim.omega_norm
    phi1 = math.radians(42.0) - 0.12 * omega
    phi2 = math.radians(-115.0) - 0.09 * omega
    rng = np.random.default_rng(77)
    sig_n = (10.0 ** (-65.0 / 20.0)) / math.sqrt(2.0)
    s11 = sim.s11 * np.exp(2j * phi1) + sig_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))
    s21 = sim.s21 * np.exp(1j * (phi1 + phi2)) + sig_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))
    s22 = sim.s22 * np.exp(2j * phi2) + sig_n * (rng.standard_normal(len(omega)) + 1j * rng.standard_normal(len(omega)))

    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        target_topology="cq",
        target_matrix=ideal,
        remove_port_phase=True,
        fit_loss="nonuniform",
        crop_span_factor=3.0,
        smooth_window=5,
    )
    assert res.converged
    assert len(res.freq_mhz) < 301  # Cropped from span 4.0 to 3.0
    # Verify physical cavity frequency detuning signs and values
    df1 = res.resonator_detunings[0].delta_freq_mhz
    df2 = res.resonator_detunings[1].delta_freq_mhz
    assert abs(df1 - 5.0) < 0.35, f"Expected R1 detuning +5.0 MHz, got {df1:.3f}"
    assert abs(df2 - (-8.0)) < 0.35, f"Expected R2 detuning -8.0 MHz, got {df2:.3f}"
    # Verify non-uniform per-cavity Q_u ranking & accuracy
    for idx, q_true in enumerate(true_qs):
        q_est = res.estimated_unloaded_q[idx]
        assert q_est is not None
        assert abs(q_est - q_true) / q_true < 0.12, f"R{idx+1} Q_u={q_est:.0f} vs {q_true:.0f}"


def test_cme_rest_apis_touchstone_roundtrip_and_validation_guards() -> None:
    """Verify Phase 4 REST endpoints, SQLite persistence, and 422 adversarial guards."""
    ideal = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    ).matrix
    mat_list = ideal.matrix.tolist()

    # 1. Generate synthetic noisy .s2p via API
    r_syn = client.post(
        "/api/v1/extract/synthetic-s2p",
        json={
            "matrix": mat_list,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "detune_pct": 12.0,
            "unloaded_q": 2500.0,
            "noise_db": -60.0,
            "seed": 42,
        },
    )
    assert r_syn.status_code == 200, r_syn.text
    s2p_text = r_syn.json()["data"]["s2p_text"]
    perturbed_true = np.asarray(r_syn.json()["data"]["perturbed_matrix"])

    # 2. Run CME extraction via API with .s2p text
    r_ext = client.post(
        "/api/v1/extract/matrix",
        json={
            "s2p_text": s2p_text,
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "cq",
            "target_matrix": mat_list,
            "remove_port_phase": True,
            "fit_loss": "uniform",
        },
    )
    assert r_ext.status_code == 200, r_ext.text
    data = r_ext.json()["data"]
    assert data["converged"] is True
    assert data["passband_rmse_db"] < 0.2
    ext_mat = np.asarray(data["extracted_matrix"]["matrix"])
    assert np.max(np.abs(ext_mat - perturbed_true)) < 0.015

    # 3. Verify SQLite task persistence
    task_id = data["task_id"]
    r_task = client.get(f"/api/v1/tasks/{task_id}")
    assert r_task.status_code == 200
    assert r_task.json()["data"]["kind"] == "cme_extract"

    # 4. Explicit complex array input path
    parsed = parse_touchstone_s2p_string(s2p_text)
    r_arr = client.post(
        "/api/v1/extract/matrix",
        json={
            "freq_mhz": parsed.freq_mhz.tolist(),
            "s11_re": parsed.s11.real.tolist(),
            "s11_im": parsed.s11.imag.tolist(),
            "s21_re": parsed.s21.real.tolist(),
            "s21_im": parsed.s21.imag.tolist(),
            "s22_re": parsed.s22.real.tolist(),
            "s22_im": parsed.s22.imag.tolist(),
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "cq",
            "target_matrix": mat_list,
        },
    )
    assert r_arr.status_code == 200
    assert r_arr.json()["data"]["converged"] is True

    # 5. Adversarial validation guards -> clean HTTP 422 (no 500s)
    # 5a. Empty / malformed s2p
    assert (
        client.post(
            "/api/v1/extract/matrix",
            json={"s2p_text": "not valid touchstone", "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        ).status_code
        == 422
    )
    # 5b. Missing both s2p_text and arrays
    assert (
        client.post(
            "/api/v1/extract/matrix",
            json={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        ).status_code
        == 422
    )
    # 5c. Non-overlapping frequency sweep
    assert (
        client.post(
            "/api/v1/extract/matrix",
            json={"s2p_text": s2p_text, "order": 4, "center_freq_mhz": 8000.0, "bandwidth_mhz": 100.0},
        ).status_code
        == 422
    )
    # 5d. Even smooth_window
    assert (
        client.post(
            "/api/v1/extract/matrix",
            json={"s2p_text": s2p_text, "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "smooth_window": 4},
        ).status_code
        == 422
    )
    # 5e. Asymmetric sparsity_mask
    bad_mask = np.eye(6, dtype=bool)
    bad_mask[0, 1] = True
    assert (
        client.post(
            "/api/v1/extract/matrix",
            json={
                "s2p_text": s2p_text,
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "sparsity_mask": bad_mask.tolist(),
            },
        ).status_code
        == 422
    )
    # 5f. Non-convergent garbage S-data reports converged=False honestly (never false-positive!)
    f_bad = np.linspace(2200.0, 2600.0, 81)
    r_bad = client.post(
        "/api/v1/extract/matrix",
        json={
            "freq_mhz": f_bad.tolist(),
            "s11_re": np.zeros(81).tolist(),
            "s11_im": np.zeros(81).tolist(),
            "s21_re": np.zeros(81).tolist(),
            "s21_im": np.zeros(81).tolist(),
            "s22_re": np.zeros(81).tolist(),
            "s22_im": np.zeros(81).tolist(),
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "folded",
        },
    )
    assert r_bad.status_code == 200
    assert r_bad.json()["data"]["converged"] is False
    assert len(r_bad.json()["diagnostics"]["warnings"]) >= 1


def test_cme_blind_asymmetric_folded_with_arbitrary_port_phase_and_slopes() -> None:
    """Regression: blind extraction of asymmetric order-4 folded TZs with large port phase & slopes."""
    cm_true = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, 1.4), complex(0.0, -1.8)], topology="folded"
    ).matrix
    sim = simulate_coupling_matrix(cm_true, 2400.0, 100.0, num_points=201, span_factor=3.0)
    w = sim.omega_norm
    phi1 = math.radians(271.0) + 0.29 * w
    phi2 = math.radians(193.0) - 0.32 * w
    s11 = sim.s11 * np.exp(2j * phi1)
    s21 = sim.s21 * np.exp(1j * (phi1 + phi2))
    s22 = sim.s22 * np.exp(2j * phi2)

    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        target_topology="folded",
        target_matrix=None,
        remove_port_phase=True,
        fit_loss="uniform",
    )
    assert res.converged
    assert res.complex_rmse < 1e-8
    assert res.blind_port_sign_ambiguity is True
    assert any("180 deg" in w_msg for w_msg in res.warnings)
    # Canonical folded sparsity pattern (2, 4) is preserved and rotation-equivalent up to 180 deg port polarity
    assert cm_true.signature().is_rotation_equivalent(
        res.extracted_matrix.signature(), tol=1e-6, allow_port_polarity_flip=True
    )
    assert abs(abs(res.extracted_matrix.matrix[2, 4]) - abs(cm_true.matrix[2, 4])) < 1e-5


def test_cme_screw_depth_mm_recommendation() -> None:
    """Verify exact non-linear coaxial screw Δd (mm) recommendation & /api/v1/extract/matrix wiring."""
    from fastapi.testclient import TestClient

    from app.core.dimension import (
        recommend_coaxial_screw_adjustment,
        simulate_single_resonator_unit,
    )
    from app.main import app

    geom_kw = {
        "outer_diameter_mm": 20.0,
        "inner_diameter_mm": 6.0,
        "rod_length_mm": 16.2,
        "cavity_height_mm": 20.0,
        "tuning_screw_diameter_mm": 2.0,
        "cross_section": "square",
        "post_cross_section": "square",
        "post_style": "stepped_sir",
        "top_hat_diameter_mm": 11.0,
        "top_hat_thickness_mm": 3.0,
        "material": "silver",
    }
    d0 = 1.5
    f0 = simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=d0, num_points=41, **geom_kw).f_res_mhz

    # 0. Physical HFSS-calibrated shift check: Ø2 mm screw moved 1.33 -> 3.55 mm on 20x20x20 SIR
    # shifts resonance by ~-50 MHz (not unphysical -300..-500 MHz), and stays bounded across all solid-top styles.
    f_133 = simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=1.33, num_points=41, **geom_kw).f_res_mhz
    f_355 = simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=3.55, num_points=41, **geom_kw).f_res_mhz
    assert -85.0 < (f_355 - f_133) < -30.0
    for style, cav_h, rod_l in (
        ("straight_rod", 28.0, 24.0),
        ("top_hat_disk", 24.0, 20.0),
        ("stepped_sir", 24.0, 20.0),
    ):
        kw_s = {
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "rod_length_mm": rod_l,
            "cavity_height_mm": cav_h,
            "tuning_screw_diameter_mm": 2.0,
            "post_style": style,
            "num_points": 41,
        }
        df_s = (
            simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=3.55, **kw_s).f_res_mhz
            - simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=1.33, **kw_s).f_res_mhz
        )
        assert -110.0 < df_s < -20.0, f"{style} shift {df_s:.1f} MHz out of physical bounds"

    # 1. Frequency too high (+20 MHz) -> recommend screwing IN (+Δd) so f_res drops by 20 MHz
    rec_in = recommend_coaxial_screw_adjustment(delta_freq_mhz=20.0, current_screw_depth_mm=d0, **geom_kw)
    assert rec_in.recommended_delta_mm > 0.0
    assert rec_in.limit_hit is None
    # Physical localized screw-tip capacitance gives realistic MHz/mm at 2.3 mm tip clearance
    assert 1.0 < rec_in.sensitivity_mhz_per_mm < 40.0
    f_after_in = simulate_single_resonator_unit(
        "coaxial", tuning_screw_depth_mm=rec_in.recommended_depth_mm, num_points=41, **geom_kw
    ).f_res_mhz
    assert abs((f_after_in - f0) - (-20.0)) < 0.2

    # 2. Frequency too low (-10 MHz) -> recommend screwing OUT (-Δd) so f_res rises by 10 MHz
    rec_out = recommend_coaxial_screw_adjustment(delta_freq_mhz=-10.0, current_screw_depth_mm=2.8, **geom_kw)
    f_at_28 = simulate_single_resonator_unit("coaxial", tuning_screw_depth_mm=2.8, num_points=41, **geom_kw).f_res_mhz
    assert rec_out.recommended_delta_mm < 0.0
    assert rec_out.limit_hit is None
    f_after_out = simulate_single_resonator_unit(
        "coaxial", tuning_screw_depth_mm=rec_out.recommended_depth_mm, num_points=41, **geom_kw
    ).f_res_mhz
    assert abs((f_after_out - f_at_28) - 10.0) < 0.2

    # 3. Excessive +500 MHz detuning clamps cleanly at max_depth with positive residual MHz
    rec_lim = recommend_coaxial_screw_adjustment(delta_freq_mhz=500.0, current_screw_depth_mm=d0, **geom_kw)
    assert rec_lim.limit_hit == "max_depth"
    assert rec_lim.recommended_depth_mm == rec_lim.max_depth_mm
    assert rec_lim.remaining_freq_mhz > 0.0

    # 4. API /api/v1/extract/matrix honors per-cavity rod_lengths_mm & tuning_screw_depths_mm arrays
    client = TestClient(app)
    cm = synthesize_coupling_matrix(4, 20.0, [complex(0.0, 1.8), complex(0.0, -1.8)], topology="cq").matrix
    r_syn = client.post(
        "/api/v1/extract/synthetic-s2p",
        json={"matrix": cm.matrix.tolist(), "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "detune_pct": 10.0},
    )
    assert r_syn.status_code == 200
    per_screws = [3.55, 3.05, 3.05, 3.55]
    r_ext = client.post(
        "/api/v1/extract/matrix",
        json={
            "s2p_text": r_syn.json()["data"]["s2p_text"],
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "cq",
            "target_matrix": cm.matrix.tolist(),
            "cavity_geometry": {
                "cavity_width_mm": 20.0,
                "cavity_height_mm": 20.0,
                "rod_diameter_mm": 6.0,
                "rod_length_mm": 16.2,
                "rod_lengths_mm": [16.20, 16.22, 16.22, 16.20],
                "tuning_screw_diameter_mm": 2.0,
                "tuning_screw_depth_mm": 0.2,
                "tuning_screw_depths_mm": per_screws,
                "cross_section": "square",
                "post_cross_section": "square",
                "post_style": "stepped_sir",
                "top_hat_diameter_mm": 11.0,
                "top_hat_thickness_mm": 3.0,
                "material": "silver",
            },
        },
    )
    assert r_ext.status_code == 200, r_ext.text
    dets = r_ext.json()["data"]["resonator_detunings"]
    assert len(dets) == 4
    for idx, d in enumerate(dets):
        assert abs(d["current_screw_depth_mm"] - per_screws[idx]) < 0.05
        assert d["recommended_screw_delta_mm"] is not None
        assert d["recommended_screw_depth_mm"] is not None
        assert d["screw_sensitivity_mhz_per_mm"] > 1.0


def test_cme_corner_parasitics_probe_recovers_m24_m35() -> None:
    """Verify allow_corner_parasitics unlocks M24/M35/M16 on N=6 CQ and eliminates parasitic fit distortion."""
    from fastapi.testclient import TestClient

    from app.main import app

    cm_ideal = synthesize_coupling_matrix(
        6, 20.0, [complex(0.0, 1.5), complex(0.0, -1.5)], topology="cq"
    ).matrix
    m_par = cm_ideal.matrix.copy()
    m_par[2, 4] = m_par[4, 2] = 0.085
    m_par[3, 5] = m_par[5, 3] = 0.065
    cm_par = CouplingMatrix.from_array(m_par, "custom")
    sim = simulate_coupling_matrix(cm_par, 2400.0, 100.0, num_points=201, span_factor=3.0)

    res_locked = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        target_topology="cq",
        target_matrix=cm_ideal,
        remove_port_phase=False,
        fit_loss="none",
        allow_corner_parasitics=False,
    )
    res_probe = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        target_topology="cq",
        target_matrix=cm_ideal,
        remove_port_phase=False,
        fit_loss="none",
        allow_corner_parasitics=True,
    )
    assert res_probe.converged
    assert res_probe.complex_rmse < res_locked.complex_rmse * 0.25
    assert abs(res_probe.extracted_matrix.matrix[2, 4] - 0.085) < 5e-3
    assert abs(res_probe.extracted_matrix.matrix[3, 5] - 0.065) < 5e-3
    assert any("寄生耦合" in w for w in res_probe.warnings)

    # Verify API schema accepts allow_corner_parasitics=True
    client = TestClient(app)
    r_api = client.post(
        "/api/v1/extract/matrix",
        json={
            "freq_mhz": sim.freq_mhz.tolist(),
            "s11_re": sim.s11.real.tolist(),
            "s11_im": sim.s11.imag.tolist(),
            "s21_re": sim.s21.real.tolist(),
            "s21_im": sim.s21.imag.tolist(),
            "s22_re": sim.s22.real.tolist(),
            "s22_im": sim.s22.imag.tolist(),
            "order": 6,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_topology": "cq",
            "target_matrix": cm_ideal.matrix.tolist(),
            "remove_port_phase": False,
            "fit_loss": "none",
            "allow_corner_parasitics": True,
        },
    )
    assert r_api.status_code == 200, r_api.text
    ext_m = r_api.json()["data"]["extracted_matrix"]["matrix"]
    assert abs(ext_m[2][4] - 0.085) < 5e-3

    # Explicit sparsity_mask must also respect allow_corner_parasitics=True
    explicit_cq_mask = np.abs(cm_ideal.matrix) > 1e-6
    for i in range(1, 7):
        explicit_cq_mask[i, i] = True
    res_explicit = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=6,
        target_topology="cq",
        target_matrix=cm_ideal,
        sparsity_mask=explicit_cq_mask,
        remove_port_phase=False,
        fit_loss="none",
        allow_corner_parasitics=True,
    )
    assert abs(res_explicit.extracted_matrix.matrix[2, 4] - 0.085) < 5e-3
    assert abs(res_explicit.extracted_matrix.matrix[3, 5] - 0.065) < 5e-3

