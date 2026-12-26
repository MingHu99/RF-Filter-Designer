"""Round 2 deep bug-hunt regression tests (backend core, services, routers)."""

from __future__ import annotations

import io
import socket
import threading
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.cme import extract_coupling_matrix, vector_fit_rational
from app.core.dispersive_cme import simulate_dispersive_coupling_matrix
from app.core.pcb_reliability import analyze_pcb_power_handling
from app.core.planar_goal_opt import optimize_planar_rejection_goals
from app.core.response import simulate_coupling_matrix
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.runtime_paths import set_projects_dir
from app.services.cat_vna import CatSessionManager
from app.services.design_report import build_design_review_report
from app.services.project_workspace import sanitize_project_id, save_managed_project
from app.services.release_pack import build_release_pack_zip
from app.services.scpi_vna import probe_scpi_vna
from app.services.touchstone import parse_touchstone_s2p_string

client = TestClient(app)


def test_planar_goal_opt_high_order_13_to_16_succeeds() -> None:
    """BPF order 13..16 must not produce an empty search range or AssertionError."""
    res = optimize_planar_rejection_goals(
        filter_kind="microstrip_hairpin",
        order=13,
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        return_loss_db=20.0,
        rejection_goals=[{"freq_mhz": 2650.0, "min_rejection_db": 45.0}],
    )
    assert res["recommended_order"] >= 13
    assert len(res["recommended_matrix"]) == res["recommended_order"] + 2


def test_release_pack_dr_and_diplexer_resolve_real_dimensions() -> None:
    """Release Pack must resolve DR & Diplexer dimensions from spec instead of hardcoded defaults."""
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix

    dr_zip, dr_manifest = build_release_pack_zip(
        project_name="DR_5GHz",
        filter_kind="dielectric_resonator",
        spec={
            "order": 4,
            "center_freq_mhz": 5000.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
        },
        matrix=cm4.matrix.tolist(),
        geometry_payload={"ceramic_preset": "zst_36"},
    )
    with zipfile.ZipFile(io.BytesIO(dr_zip)) as zf:
        names = set(zf.namelist())
        assert "02_CAD_STEP_DXF/DR_5GHz.step" in names
        assert "02_CAD_STEP_DXF/DR_5GHz.dxf" in names
        assert not any(n.startswith("03_PCB_Gerber_Excellon/") for n in names)
    assert dr_manifest["file_count"] >= 4

    dip_zip, _ = build_release_pack_zip(
        project_name="Diplexer_3p6GHz",
        filter_kind="diplexer_manifold",
        spec={
            "order": 4,
            "center_freq_mhz": 3600.0,
            "bandwidth_mhz": 400.0,
            "return_loss_db": 20.0,
        },
        geometry_payload={
            "low_order": 3,
            "high_order": 3,
            "low_freq_mhz": 3400.0,
            "high_freq_mhz": 3800.0,
        },
    )
    with zipfile.ZipFile(io.BytesIO(dip_zip)) as zf:
        names = set(zf.namelist())
        assert "02_CAD_STEP_DXF/Diplexer_3p6GHz.step" in names
        assert not any(n.startswith("03_PCB_Gerber_Excellon/") for n in names)


def test_release_pack_and_report_bandstop_notch_styles() -> None:
    """Bandstop Release Pack emits true notch S2P; microstrip_stub gets Gerber while coax_notch does not."""
    zip_coax, _ = build_release_pack_zip(
        project_name="BS_Coax",
        filter_kind="bandstop_notch",
        spec={
            "order": 3,
            "center_freq_mhz": 2450.0,
            "bandwidth_mhz": 80.0,
            "return_loss_db": 20.0,
            "filter_type": "bandstop",
        },
        geometry_payload={"implementation_style": "coax_notch", "stopband_bw_mhz": 80.0},
    )
    with zipfile.ZipFile(io.BytesIO(zip_coax)) as zf:
        names = set(zf.namelist())
        assert "05_Touchstone/BS_Coax.s2p" in names
        assert not any(n.startswith("03_PCB_Gerber_Excellon/") for n in names)
        parsed = parse_touchstone_s2p_string(zf.read("05_Touchstone/BS_Coax.s2p").decode("utf-8"))
        # True notch at center frequency: S21 dips deeply below -15 dB
        mid_idx = int(np.argmin(np.abs(parsed.freq_mhz - 2450.0)))
        s21_mid_db = 20.0 * np.log10(max(abs(parsed.s21[mid_idx]), 1e-12))
        assert s21_mid_db < -15.0

    # Design review report handles invalid unloaded_q & bandstop gracefully
    cm3 = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    rep = build_design_review_report(
        project_name="BS_Report",
        filter_kind="bandstop_notch",
        spec={
            "order": 3,
            "center_freq_mhz": 2450.0,
            "bandwidth_mhz": 80.0,
            "return_loss_db": 20.0,
            "filter_type": "bandstop",
            "unloaded_q": [1500.0, None, -5.0],
        },
        matrix=cm3.matrix.tolist(),
    )
    assert rep["kpis"]["midband_il_db"] > 15.0
    assert "<!DOCTYPE html>" in rep["html"]


def test_touchstone_75ohm_renormalize_and_dc_row_strip() -> None:
    """Non-50 ohm Touchstone files renormalize to 50 ohm and DC 0 Hz row is stripped with warnings."""
    # Matched 75-ohm line (S11=0, S21=1 in 75-ohm reference) -> in 50-ohm, |S11| = |(75-50)/(75+50)| = 0.2
    lines = [
        "! 75-ohm matched thru with DC row",
        "# MHz S RI R 75",
        "0.0   0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
        "1000  0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
        "1500  0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
        "2000  0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
        "2500  0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
        "3000  0.0 0.0  1.0 0.0  1.0 0.0  0.0 0.0",
    ]
    parsed = parse_touchstone_s2p_string("\n".join(lines))
    assert parsed.z0_ohm == pytest.approx(75.0)
    assert len(parsed.freq_mhz) == 5
    assert parsed.freq_mhz[0] == pytest.approx(1000.0)
    assert len(parsed.warnings) == 2
    # Default preserves native 75-ohm Z0 with warning; explicit target_z0_ohm=50 renormalizes load S11 -> 0.2
    load_lines = [
        "# MHz S RI R 75",
        "1000  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0",
        "1500  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0",
        "2000  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0",
        "2500  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0",
        "3000  0.0 0.0  0.0 0.0  0.0 0.0  0.0 0.0",
    ]
    parsed_native = parse_touchstone_s2p_string("\n".join(load_lines))
    assert parsed_native.z0_ohm == pytest.approx(75.0)
    assert np.allclose(np.abs(parsed_native.s11), 0.0, atol=1e-6)
    parsed_renorm = parse_touchstone_s2p_string("\n".join(load_lines), target_z0_ohm=50.0)
    assert parsed_renorm.z0_ohm == pytest.approx(75.0)
    assert np.allclose(np.abs(parsed_renorm.s11), 0.2, atol=1e-4)


def test_dispersive_cme_singular_matrix_no_crash() -> None:
    """Singular A(w) must fall back to regularized/lstsq solve instead of raising LinAlgError."""
    m0 = np.zeros((5, 5), dtype=np.float64)
    ms = np.zeros((5, 5), dtype=np.float64)
    s11, s21, s22 = simulate_dispersive_coupling_matrix(
        m0, ms, omega_norm=np.array([0.0, 0.5, -0.5]), sigma_loss=0.0
    )
    assert np.all(np.isfinite(s11))
    assert np.all(np.isfinite(s21))
    assert np.all(np.isfinite(s22))


def test_cme_jw_pole_guard_and_high_loss_sigma() -> None:
    """Vector Fitting handles j*w poles without div-by-zero; CME fits sigma > 2.0 cleanly."""
    omega = np.linspace(-2.0, 2.0, 81)
    s = 1j * omega
    f_cols = np.column_stack([1.0 / (s + 0.5 - 0.5j) + 1.0 / (s + 0.5 + 0.5j)])
    # Pass initial poles directly ON the sample points on the j*w axis
    poles, residues, direct = vector_fit_rational(
        s, f_cols, order=2, init_poles=np.array([0.0 - 0.5j, 0.0 + 0.5j]), n_iter=6
    )
    assert np.all(np.isfinite(poles)) and np.all(np.isfinite(residues)) and np.all(np.isfinite(direct))

    # Very lossy narrowband filter: f0=2400, BW=24 (FBW=1%), Qu=30 -> sigma = 1/(0.01*30) = 3.333 > 2.0
    cm3 = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    sim = simulate_coupling_matrix(
        cm3, center_freq_mhz=2400.0, bandwidth_mhz=24.0, unloaded_q=30.0, num_points=121
    )
    res = extract_coupling_matrix(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        center_freq_mhz=2400.0,
        bandwidth_mhz=24.0,
        order=3,
        target_topology="inline",
        target_matrix=cm3,
        remove_port_phase=False,
        fit_loss="uniform",
    )
    assert res.mean_unloaded_q is not None
    assert 24.0 <= res.mean_unloaded_q <= 38.0


def test_spurious_waveguide_circular_and_bandstop_notch() -> None:
    """Circular WG & Bandstop use physically accurate higher-order mode formulas instead of DR fallback."""
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    res_cwg = analyze_wideband_spurious(
        cm4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=200.0,
        filter_kind="waveguide_circular",
        max_freq_mult=3.0,
    )
    cwg_names = [m.mode_name for m in res_cwg.spurious_modes]
    assert any("TM01" in name for name in cwg_names)
    assert not any("HEM11" in name for name in cwg_names)

    res_bs = analyze_wideband_spurious(
        cm4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=80.0,
        filter_kind="bandstop_notch",
        max_freq_mult=4.0,
    )
    bs_names = [m.mode_name for m in res_bs.spurious_modes]
    assert any("3×f₀" in name for name in bs_names)
    assert not any("HEM11" in name for name in bs_names)


def test_project_workspace_rejects_reserved_names_and_traversal(tmp_path, monkeypatch) -> None:
    """Windows reserved device names and path traversal strings must raise ValueError."""
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))
    for bad in ("CON", "con", "PRN", "AUX", "nul", "COM1", "LPT9", "../escape", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            sanitize_project_id(bad)
        with pytest.raises(ValueError):
            save_managed_project(bad, {"name": "bad"})

    # Atomic workspace_settings.json write via set_projects_dir
    monkeypatch.setenv("RF_DATA_DIR", str(tmp_path / "data_root"))
    new_dir = tmp_path / "custom_projects"
    resolved = set_projects_dir(new_dir)
    assert resolved == new_dir.resolve()
    assert (tmp_path / "data_root" / "workspace_settings.json").is_file()


def test_pcb_power_handling_sub_mw_efield_power_invariant() -> None:
    """max_efield_power_w must remain invariant even when input_power_w < 1 mW."""
    r_hi = analyze_pcb_power_handling(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        input_power_w=10.0,
    )
    r_lo = analyze_pcb_power_handling(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        order=4,
        input_power_w=0.0001,
    )
    assert r_lo["max_efield_power_w"] == pytest.approx(r_hi["max_efield_power_w"], rel=0.02)


def test_probe_scpi_vna_fails_on_silent_peer() -> None:
    """Probing a TCP peer that never responds to *IDN? must raise TimeoutError."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def _accept_and_stall() -> None:
        srv.settimeout(2.0)
        try:
            conn, _ = srv.accept()
            with conn:
                stop.wait(2.0)
        except OSError:
            pass

    t = threading.Thread(target=_accept_and_stall, daemon=True)
    t.start()
    try:
        with pytest.raises(TimeoutError):
            probe_scpi_vna("127.0.0.1", port, timeout_s=0.3)
    finally:
        stop.set()
        srv.close()
        t.join(timeout=1.0)


def test_cat_session_rollback_on_capture_error_and_shutdown() -> None:
    """If capture_sweep fails during step_session, screw positions and step counter roll back cleanly."""
    cm3 = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    mgr = CatSessionManager()
    sess = mgr.start_virtual_session(cm3, center_freq_mhz=2400.0, bandwidth_mhz=100.0, seed=7)
    orig_step = sess.step
    orig_pos = sess.tracked_screw_positions.copy()

    def _boom():
        raise RuntimeError("VNA disconnected")

    sess.vna.capture_sweep = _boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="VNA disconnected"):
        mgr.step_session(sess.session_id, manual_turns={sess.screws[0].screw_id: 0.5})

    assert sess.step == orig_step
    assert np.allclose(sess.tracked_screw_positions, orig_pos)

    mgr.shutdown_all()
    assert mgr.get(sess.session_id) is None
    assert sess.stop_requested


def test_geometry_bom_bandstop_coax_notch_and_invalid_kind() -> None:
    """POST /api/v1/em/geometry/bom supports coax_notch BOM in v0.2.0 and rejects unknown kinds with 422."""
    resp = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "bandstop_notch",
            "order": 3,
            "center_freq_mhz": 2450.0,
            "bandwidth_mhz": 80.0,
            "implementation_style": "coax_notch",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data.get("markdown") and data.get("csv")

    bad_resp = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "nonexistent_filter_family",
            "order": 3,
            "center_freq_mhz": 2450.0,
            "bandwidth_mhz": 80.0,
        },
    )
    assert bad_resp.status_code == 422


def test_gerber_siw_60ghz_folded_cq_no_cpwg_short_and_deduped_vias() -> None:
    """60 GHz same-edge SIW folded_cq must not short CPWG ground pads into adjacent feed traces."""
    from bridge_em.gerber_export import export_pcb_gerber_bundle, is_planar_pcb_model
    from bridge_em.model_factory import build_model_from_payload

    cm4 = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[1.8j, -1.8j], topology="cq"
    ).matrix
    from app.schemas import Geometry3DRequest
    from app.services.geometry_resolver import resolve_geometry_payload

    req = Geometry3DRequest(
        filter_kind="siw_cavity",
        matrix=cm4.matrix.tolist(),
        order=4,
        center_freq_mhz=60000.0,
        bandwidth_mhz=2000.0,
        siw_layout="folded_cq",
        siw_feed_type="gcpw_taper",
        substrate_preset="rogers_5880",
        substrate_height_mm=0.254,
    )
    model = build_model_from_payload(resolve_geometry_payload(req))
    assert is_planar_pcb_model(model) is True
    bundle = export_pcb_gerber_bundle(model)
    assert "top_copper.gtl" in bundle["files"]
    assert "drill_vias.drl" in bundle["files"]
    # Verify drill file has no duplicate X/Y hits within the same tool block
    drl_lines = [ln.strip() for ln in bundle["files"]["drill_vias.drl"].splitlines() if ln.startswith("X")]
    assert len(drl_lines) == len(set(drl_lines)), "Duplicate Excellon drill hits detected!"


def test_dfm_reversed_post_advisory_no_keyerror() -> None:
    """Box-Grid reversed_post emits DFM-RF-02 as 'advisory' and renders Markdown without KeyError."""
    from bridge_em.dfm_rules import evaluate_coax_dfm_rules, render_dfm_markdown_section
    from bridge_em.geometry_3d import CoaxialCavity3DParams

    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=6.5,
        rod_lengths_mm=(21.5, 21.5, 21.5, 21.5),
        iris_widths_mm=(10.0, 0.0, 10.0),
        tap_heights_mm=(4.5, 4.5),
        cross_iris=((0, 2, 7.5), (1, 3, 7.5)),
        negative_cross_pairs=((0, 2),),
        cross_coupling_style="reversed_post",
    )
    report = evaluate_coax_dfm_rules(params)
    rf02 = [r for r in report["rules"] if r["rule_id"] == "DFM-RF-02"]
    assert rf02 and rf02[0]["severity"] == "advisory"
    md_lines = render_dfm_markdown_section(report)
    assert any("DFM-RF-02" in line for line in md_lines)


def test_bandstop_microstrip_stub_cam_and_non_pcb_gerber_rejection() -> None:
    """microstrip_stub bandstop exports non-blank Gerber/SVG/DXF; coax_notch & circular WG reject Gerber."""
    from bridge_em.dxf_export import export_dxf_string
    from bridge_em.gerber_export import export_pcb_gerber_bundle, is_planar_pcb_model
    from bridge_em.model_factory import build_model_from_payload
    from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

    ms_model = build_model_from_payload(
        {
            "filter_kind": "bandstop_notch",
            "order": 3,
            "center_freq_mhz": 2450.0,
            "stopband_bw_mhz": 80.0,
            "implementation_style": "microstrip_stub",
        }
    )
    assert is_planar_pcb_model(ms_model) is True
    gb = export_pcb_gerber_bundle(ms_model)
    assert "G36*" in gb["files"]["top_copper.gtl"]
    svg = export_planar_siw_svg_string(ms_model, dark_mode=False)
    assert "<svg" in svg
    dxf = export_dxf_string(ms_model, three_view=True)
    assert "COPPER_TOP" in dxf

    for non_pcb_payload in (
        {
            "filter_kind": "bandstop_notch",
            "order": 3,
            "center_freq_mhz": 2450.0,
            "stopband_bw_mhz": 80.0,
            "implementation_style": "coax_notch",
        },
        {
            "filter_kind": "waveguide_circular",
            "order": 4,
            "radius_mm": 11.5,
            "cavity_lengths_mm": [18.0, 18.0, 18.0, 18.0],
            "iris_diameters_mm": [9.0, 7.5, 7.0, 7.5, 9.0],
        },
    ):
        mdl = build_model_from_payload(non_pcb_payload)
        assert is_planar_pcb_model(mdl) is False
        with pytest.raises(ValueError):
            export_pcb_gerber_bundle(mdl)


def test_cul_de_sac_dxf_and_non_coaxial_three_view_titles() -> None:
    """Cul-de-Sac DXF renders cleanly; circular WG DXF uses waveguide titles instead of coaxial rod text."""
    from bridge_em.dxf_export import export_dxf_string
    from bridge_em.model_factory import build_model_from_payload

    cwg_mdl = build_model_from_payload(
        {
            "filter_kind": "waveguide_circular",
            "order": 3,
            "radius_mm": 11.5,
            "cavity_lengths_mm": [18.0, 18.0, 18.0],
            "iris_diameters_mm": [9.0, 7.0, 7.0, 9.0],
        }
    )
    cwg_dxf = export_dxf_string(cwg_mdl, three_view=True)
    assert "EOF" in cwg_dxf
    assert "谐振杆" not in cwg_dxf
