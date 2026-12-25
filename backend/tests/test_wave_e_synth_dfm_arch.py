"""Wave E verification suite: Lossy Predistortion, N>=6 Multi-CQ, Marcuvitz Thick Iris, STEP/DXF GD&T, Field Breakdown."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.analysis import compute_power_handling
from app.core.response import simulate_coupling_matrix
from app.core.synth import is_cq_topology, synthesize_coupling_matrix
from app.core.waveguide_synth import _marcuvitz_thick_iris_k_and_phi, synthesize_waveguide_iris_filter
from app.main import app
from app.services.project_workspace import load_managed_project, save_managed_project
from bridge_em.dxf_export import export_dxf_string
from bridge_em.model_factory import build_model_from_payload
from bridge_em.step_export import export_step_string

client = TestClient(app)


# ---------------------------------------------------------------------------
# E1: Lossy Pole Predistortion, N>=6 Multi-CQ, Marcuvitz Thick-Iris T-Network
# ---------------------------------------------------------------------------


def test_e1_lossy_pole_predistortion_flattens_passband_and_clamps_extreme_loss() -> None:
    # 4th-order CQ filter at Qu=800: predistortion should dramatically reduce passband IL ripple
    f_pb = np.linspace(2355.0, 2445.0, 91, dtype=np.float64)
    nom = synthesize_coupling_matrix(4, 20.0, [1.8j, -1.8j], topology="cq")
    pre = synthesize_coupling_matrix(
        4,
        20.0,
        [1.8j, -1.8j],
        topology="folded",
        predistort_qu=800.0,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
    )
    sim_nom = simulate_coupling_matrix(nom.matrix, 2400.0, 100.0, freq_mhz=f_pb, unloaded_q=800.0)
    sim_pre = simulate_coupling_matrix(pre.matrix, 2400.0, 100.0, freq_mhz=f_pb, unloaded_q=800.0)
    ripple_nom = float(np.ptp(sim_nom.s21_db))
    ripple_pre = float(np.ptp(sim_pre.s21_db))
    assert ripple_pre < 0.35 * ripple_nom

    # Verify lossless passivity of predistorted matrix (|S11|^2 + |S21|^2 == 1)
    sim_lossless = simulate_coupling_matrix(pre.matrix, 2400.0, 100.0, freq_mhz=f_pb, unloaded_q=None)
    unitarity_err = float(np.max(np.abs(np.abs(sim_lossless.s11) ** 2 + np.abs(sim_lossless.s21) ** 2 - 1.0)))
    assert unitarity_err < 1e-10

    # Extreme low Qu (delta > min |Re(p)|) must clamp safely to Hurwitz LHP with a warning
    clamped = synthesize_coupling_matrix(
        4,
        20.0,
        (),
        topology="folded",
        predistort_qu=60.0,
        center_freq_mhz=2400.0,
        bandwidth_mhz=20.0,
    )
    assert all(p.real < 0.0 for p in clamped.polynomials.poles)
    assert len(clamped.warnings) >= 1

    # API endpoint /api/v1/synth/matrix accepts predistort_qu (bandpass + lowpass fbw=1.0)
    resp = client.post(
        "/api/v1/synth/matrix",
        json={
            "spec": {
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "return_loss_db": 20.0,
                "topology": "folded",
                "unloaded_q": 800.0,
            },
            "predistort_qu": 800.0,
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True

    resp_lp = client.post(
        "/api/v1/synth/matrix",
        json={
            "spec": {
                "order": 4,
                "filter_type": "lowpass",
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "return_loss_db": 20.0,
                "topology": "folded",
                "unloaded_q": 500.0,
            },
            "predistort_qu": 500.0,
        },
    )
    assert resp_lp.status_code == 200, resp_lp.text
    assert resp_lp.json()["ok"] is True


def test_e1_predistortion_high_order_close_tz_strict_passivity_and_poly_match() -> None:
    """High-order (N=10 & N=8 close-TZ) predistortion must never undersample narrow peaks or split Feldtkeller roots."""
    cases = [
        (10, (), 1500.0, 2400.0, 60.0),
        (8, [1.25j, -1.25j, 1.55j, -1.55j], 1200.0, 2400.0, 80.0),
    ]
    w_dense = np.linspace(-2.0, 2.0, 801, dtype=np.float64)
    for order, tzs, qu, f0, bw in cases:
        out = synthesize_coupling_matrix(
            order,
            20.0,
            tzs,
            topology="folded",
            predistort_qu=qu,
            center_freq_mhz=f0,
            bandwidth_mhz=bw,
        )
        poly = out.polynomials
        # Check polynomial passivity directly on dense jw grid
        s_jw = 1j * w_dense
        s21_poly = np.polyval(poly.p_coeffs, s_jw) / (poly.eps * np.polyval(poly.e_coeffs, s_jw))
        assert float(np.max(np.abs(s21_poly))) <= 1.0 + 1e-9

        # Check synthesized coupling matrix S21 matches predistorted polynomial & satisfies lossless unitarity
        # Exact normalized-frequency mapping for lossless bandpass: w = (f/f0 - f0/f) / (bw/f0)
        fbw = bw / f0
        f_mhz = f0 * (0.5 * fbw * w_dense + np.sqrt(1.0 + (0.5 * fbw * w_dense) ** 2))
        sim = simulate_coupling_matrix(out.matrix, f0, bw, freq_mhz=f_mhz, unloaded_q=None)
        unitarity_err = float(np.max(np.abs(np.abs(sim.s11) ** 2 + np.abs(sim.s21) ** 2 - 1.0)))
        assert unitarity_err < 1e-8
        assert float(np.max(np.abs(np.abs(sim.s21) - np.abs(s21_poly)))) < 1e-6

    # Box topology preserves predistortion Hurwitz clamping warnings
    box_clamped = synthesize_coupling_matrix(
        4,
        20.0,
        [2.0j],
        topology="box",
        predistort_qu=60.0,
        center_freq_mhz=2400.0,
        bandwidth_mhz=20.0,
    )
    assert any("预失真" in w for w in box_clamped.warnings)


def test_e1_multi_cq_n8_dual_quadruplet_synthesis() -> None:
    tzs = [1.6j, -1.6j, 2.4j, -2.4j]
    out_cq = synthesize_coupling_matrix(8, 20.0, tzs, topology="cq", seed=42)
    out_fold = synthesize_coupling_matrix(8, 20.0, tzs, topology="folded", seed=42)
    assert out_cq.matrix.topology == "cq"
    assert is_cq_topology(out_cq.matrix)
    assert abs(float(out_cq.matrix.matrix[1, 4])) > 1e-3
    assert abs(float(out_cq.matrix.matrix[5, 8])) > 1e-3

    # Exact S-parameter equivalence against canonical folded reference
    f = np.linspace(2200.0, 2600.0, 121, dtype=np.float64)
    s_cq = simulate_coupling_matrix(out_cq.matrix, 2400.0, 100.0, freq_mhz=f)
    s_fold = simulate_coupling_matrix(out_fold.matrix, 2400.0, 100.0, freq_mhz=f)
    assert float(np.max(np.abs(np.abs(s_cq.s21) - np.abs(s_fold.s21)))) < 1e-4
    assert float(np.max(np.abs(np.abs(s_cq.s11) - np.abs(s_fold.s11)))) < 1e-4


def test_e1_marcuvitz_thick_iris_t_network_monotonicity_and_thin_limit() -> None:
    a_mm = 22.86
    lam0 = 29.979  # 10 GHz
    lam_g = lam0 / math.sqrt(1.0 - (lam0 / (2.0 * a_mm)) ** 2)

    # Zero-thickness limit recovers exact thin-iris formula phi = -atan(2*X), K = tan(|phi|/2)
    k0, phi0 = _marcuvitz_thick_iris_k_and_phi(8.0, a_mm, lam0, lam_g, 0.0)
    assert math.isclose(k0, math.tan(0.5 * abs(phi0)), rel_tol=1e-9)

    # Thicker below-cutoff iris monotonically reduces K (requiring wider aperture to achieve same K!)
    k_thin, _ = _marcuvitz_thick_iris_k_and_phi(8.0, a_mm, lam0, lam_g, 0.5)
    k_thick, _ = _marcuvitz_thick_iris_k_and_phi(8.0, a_mm, lam0, lam_g, 2.0)
    assert k_thick < k_thin

    cm = synthesize_coupling_matrix(4, 20.0, (), topology="inline").matrix
    wg_thin = synthesize_waveguide_iris_filter(cm, center_freq_mhz=10000.0, bandwidth_mhz=400.0, iris_thickness_mm=0.5)
    wg_thick = synthesize_waveguide_iris_filter(cm, center_freq_mhz=10000.0, bandwidth_mhz=400.0, iris_thickness_mm=2.0)
    assert wg_thick["iris_model"] == "marcuvitz_thick_t_network"
    assert len(wg_thick["iris_phases_deg"]) == 5
    # Thicker septum demands wider aperture windows to realize identical K-inverters
    assert all(wt > wn for wt, wn in zip(wg_thick["iris_widths_mm"], wg_thin["iris_widths_mm"], strict=True))

    # Face-referenced thick iris: ALL phases must be strictly negative and ALL cavities < lambda_g / 2
    wg_200 = synthesize_waveguide_iris_filter(cm, center_freq_mhz=10000.0, bandwidth_mhz=200.0, iris_thickness_mm=2.0)
    assert all(p < 0.0 for p in wg_200["iris_phases_deg"])
    assert all(lc < 0.5 * wg_200["lambda_g_mm"] for lc in wg_200["cavity_lengths_mm"])

    # Narrowband waveguide (BW=20 MHz, internal K ~ 0.00386 < 0.005) must NOT clip at K=0.005!
    wg_narrow = synthesize_waveguide_iris_filter(cm, center_freq_mhz=10000.0, bandwidth_mhz=20.0, iris_thickness_mm=2.0)
    assert min(wg_narrow["k_inverters"]) < 0.005
    for k_req, w_mm in zip(wg_narrow["k_inverters"], wg_narrow["iris_widths_mm"], strict=True):
        k_realized, phi_realized = _marcuvitz_thick_iris_k_and_phi(
            w_mm, wg_narrow["a_mm"], lam0, wg_narrow["lambda_g_mm"], wg_narrow["iris_thickness_mm"]
        )
        assert abs(k_realized - k_req) < 1e-4
        assert phi_realized < 0.0
    assert all(lc < 0.5 * wg_narrow["lambda_g_mm"] for lc in wg_narrow["cavity_lengths_mm"])


# ---------------------------------------------------------------------------
# E2: Analytical 6-Face STEP Box B-Rep, DXF GD&T Callouts, Field Breakdown
# ---------------------------------------------------------------------------


def test_e2_analytic_step_box_brep_and_dxf_gdt_callouts() -> None:
    model = build_model_from_payload(
        {
            "filter_kind": "coaxial_cavity",
            "order": 3,
            "rod_lengths_mm": [22.0, 22.0, 22.0],
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 30.0,
        }
    )
    step_txt = export_step_string(model, use_cadquery=False)
    assert "ISO-10303-21;" in step_txt
    assert "MANIFOLD_SOLID_BREP('housing_floor'" in step_txt
    assert "CYLINDRICAL_SURFACE" in step_txt
    assert "CIRCLE(" in step_txt
    # Verify exact 6-face rectangular housing_floor solid (zero diagonal triangle facets on pure BoxPrimitive3D!)
    # Count ADVANCED_FACE references in housing_floor's CLOSED_SHELL
    import re

    m_solid = re.search(r"MANIFOLD_SOLID_BREP\('housing_floor',#(\d+)\)", step_txt)
    assert m_solid is not None
    shell_id = m_solid.group(1)
    m_shell = re.search(rf"#{shell_id} = CLOSED_SHELL\('',\(([^)]+)\)\);", step_txt)
    assert m_shell is not None
    assert len(m_shell.group(1).split(",")) == 6

    dxf_txt = export_dxf_string(model, three_view=True)
    assert "GDT_CALLOUTS" in dxf_txt
    assert "ISO 1101" in dxf_txt
    assert "FLAT | 0.02" in dxf_txt
    assert "ISO 2768-mK" in dxf_txt

    # Non-coaxial waveguide DXF uses waveguide-specific GD&T callout label (not coaxial resonator rod)
    wg_model = build_model_from_payload(
        {
            "filter_kind": "waveguide_iris",
            "order": 3,
            "band": "WR-90",
            "a_mm": 22.86,
            "b_mm": 10.16,
            "iris_thickness_mm": 1.5,
            "iris_widths_mm": [11.0, 7.5, 7.5, 11.0],
            "cavity_lengths_mm": [16.5, 17.5, 16.5],
        }
    )
    wg_dxf = export_dxf_string(wg_model, three_view=True)
    assert "GDT_CALLOUTS" in wg_dxf
    assert "ISO 1101" in wg_dxf
    # Pure ASCII DXF escapes Chinese chars via \U+XXXX; check waveguide label codepoint (膜=\U+819C)
    assert "\\U+819C" in wg_dxf or "膜片/波导腔" in wg_dxf


def test_e2_field_level_power_breakdown_and_multipactor() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, (), topology="inline").matrix
    p_sea = compute_power_handling(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        resonator_gap_mm=2.0,
        ambient_pressure_torr=760.0,
    )
    p_alt = compute_power_handling(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        resonator_gap_mm=2.0,
        ambient_pressure_torr=150.0,  # high-altitude low pressure
    )
    assert p_sea.peak_voltage_v_at_1w > 10.0
    assert p_sea.peak_efield_v_per_m_at_1w > 5e3
    assert p_sea.estimated_air_breakdown_power_w > p_alt.estimated_air_breakdown_power_w * 10.0
    # 2.4 GHz * 2.0 mm = 4.8 GHz*mm lies squarely inside vacuum multipactor susceptibility zone [0.7, 12]
    assert math.isclose(p_sea.multipactor_fd_ghz_mm, 4.8, rel_tol=1e-3)
    assert p_sea.multipactor_susceptible is True
    assert p_sea.estimated_multipactor_power_w > 0.0

    # Verify /api/v1/analyze/power exposes all field-level metrics
    resp = client.post(
        "/api/v1/analyze/power",
        json={
            "matrix": cm.matrix.tolist(),
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "resonator_gap_mm": 1.5,
            "ambient_pressure_torr": 760.0,
        },
    )
    assert resp.status_code == 200, resp.text
    d = resp.json()["data"]
    assert d["resonator_gap_mm"] == 1.5
    assert d["estimated_air_breakdown_power_w"] > 0.0
    assert d["multipactor_fd_ghz_mm"] == 3.6


# ---------------------------------------------------------------------------
# E3: Wave 3 Family Persistence in Managed Project Workspace
# ---------------------------------------------------------------------------


def test_e3_wave3_family_workspace_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    bundle = {
        "name": "WaveE Family Persistence",
        "structure": {"spec": {"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0}},
        "data": {
            "wave3_family_data": {
                "waveguide": {"band": "WR-90", "iris_widths_mm": [11.1, 7.6, 7.0, 7.6, 11.1]},
                "dr": {"ceramic_name": "BaTiO3", "er": 36.0},
                "bandstop": {"order": 3, "notch_depth_db": 42.5},
            }
        },
    }
    save_managed_project("wave_e_fam", bundle)
    loaded = load_managed_project("wave_e_fam")
    w3 = loaded["cached_results"]["wave3_family_data"]
    assert w3["waveguide"]["band"] == "WR-90"
    assert w3["dr"]["er"] == 36.0
    assert w3["bandstop"]["notch_depth_db"] == 42.5
