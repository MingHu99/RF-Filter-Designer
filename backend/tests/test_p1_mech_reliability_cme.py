"""Wave 2 (P1-1 / P1-2 / P1-3) Comprehensive Tests:
  * P1-1: Coaxial perimeter lid bolts, connector flange holes & RF gasket groove (3D / DXF / BOM)
  * P1-2: PCB/SIW TCDk thermal drift, etch/Δεr/thickness/drill Monte Carlo yield & breakdown power
  * P1-3: Wideband dispersive CME M(w)=M0+w*M', screwless PCB/SIW Rev2 trim guidance & batch S2P overlay
"""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.core.dispersive_cme import (
    extract_dispersive_coupling_matrix,
    simulate_dispersive_coupling_matrix,
)
from app.core.pcb_reliability import (
    analyze_pcb_power_handling,
    analyze_pcb_process_yield,
    analyze_pcb_thermal_drift,
)
from app.services.planar_trim_tuner import (
    analyze_batch_s2p_units,
    generate_planar_revision_guidance,
)
from app.core.response import bandpass_to_lowpass_omega, simulate_coupling_matrix
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.touchstone import export_raw_s2p_string
from bridge_em.bom_export import build_coaxial_machining_bom
from bridge_em.dxf_export import export_dxf_string
from bridge_em.model_factory import build_coax_params_from_payload, build_model_from_payload


def test_p1_1_coaxial_lid_bolts_flange_holes_and_gasket_groove() -> None:
    payload = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 22.0,
        "cavity_height_mm": 28.0,
        "rod_diameter_mm": 6.5,
        "rod_lengths_mm": [20.5, 20.8, 20.8, 20.5],
        "iris_widths_mm": [9.0, 6.5, 9.0],
        "wall_thickness_mm": 6.0,
        "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
        "tap_heights_mm": [8.0, 8.0],
        "feedthrough_preset": "bead_038",
    }
    model = build_model_from_payload(payload)
    mf = model.metadata["mechanical_fasteners"]
    assert mf["lid_bolt_count"] >= 6
    assert mf["lid_bolt_spec"] == "M3"
    assert mf["flange_hole_count"] == 4  # 2 ports x 2-bolt 2.92mm flange
    assert mf["gasket_groove"] is not None and mf["gasket_groove"]["enabled"] is True
    assert mf["gasket_groove"]["ligament_to_cavity_mm"] >= 0.35
    assert mf["gasket_groove"]["ligament_to_bolt_mm"] >= 0.35
    # 3D flush lid fastener caps emitted with cutaway_hide=True and valid PartCategory ("fastener")
    bolt_parts = [p for p in model.parts if p.id.startswith("lid_bolt_")]
    assert len(bolt_parts) == mf["lid_bolt_count"]
    assert all(p.cutaway_hide and p.category == "fastener" for p in bolt_parts)

    # DXF includes fastener circles & BOM markdown includes fastener section
    dxf = export_dxf_string(model, three_view=True)
    assert "THREAD_MINOR" in dxf and "AC1009" in dxf

    bom = build_coaxial_machining_bom(
        build_coax_params_from_payload(payload),
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
    )
    assert bom["mechanical_fasteners"]["lid_bolt_count"] >= 6
    assert "机械紧固螺孔" in bom["markdown"]
    assert "连接器法兰安装孔" in bom["markdown"]
    assert "射频导电密封止口槽" in bom["markdown"]


def test_p1_2_pcb_tcdk_thermal_etch_yield_and_power_api() -> None:
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    # 1. Thermal drift: at 28 GHz, RO5880 TCDk (-125 ppm/C) dominates over metal CTE alone,
    #    while RO3003 (-3 ppm/C) has dramatically smaller drift!
    td_5880 = analyze_pcb_thermal_drift(
        filter_kind="siw_cavity",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        substrate_preset="rogers_5880",
    )
    td_3003 = analyze_pcb_thermal_drift(
        filter_kind="siw_cavity",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        substrate_preset="rogers_3003",
    )
    assert td_5880["total_drift_span_mhz"] > td_5880["cte_only_span_mhz"]
    assert td_3003["total_drift_span_mhz"] < td_5880["total_drift_span_mhz"]
    assert len(td_5880["alternatives"]) >= 2

    # 2. Monte Carlo screwless process yield
    yc = analyze_pcb_process_yield(
        matrix=cm4.matrix,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
        etch_tol_um=15.0,
        num_samples=80,
    )
    assert 0.0 <= yc["yield_pct"] <= 100.0
    assert abs(sum(yc["variance_attribution_pct"].values()) - 100.0) < 0.5

    # 3. Microstrip narrow-gap breakdown power handling
    pw = analyze_pcb_power_handling(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        order=4,
        substrate_preset="rogers_4350b",
        min_gap_mm=0.15,
        input_power_w=10.0,
    )
    assert pw["max_safe_cw_power_w"] > 0.0
    assert "击穿" in pw["limiting_mechanism"]

    # 4. End-to-end REST endpoint /api/v1/analyze/pcb-reliability
    client = TestClient(app)
    r = client.post(
        "/api/v1/analyze/pcb-reliability",
        json={
            "filter_kind": "siw_cavity",
            "matrix": cm4.matrix.tolist(),
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
            "substrate_preset": "rogers_5880",
            "num_samples": 60,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()["data"]
    assert "thermal_drift" in body and "process_yield" in body and "power_handling" in body


def test_p1_3_dispersive_cme_planar_trim_and_batch_overlay() -> None:
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    f0, bw = 10000.0, 1500.0  # 15% wideband FBW!
    freqs = np.linspace(f0 - 1.6 * bw, f0 + 1.6 * bw, 161)
    w_arr = bandpass_to_lowpass_omega(freqs, f0, bw)

    # Inject realistic linear coupling dispersion (+12% slope per unit Omega)
    m_slope_true = np.zeros_like(cm4.matrix)
    for i in range(1, 4):
        m_slope_true[i, i + 1] = m_slope_true[i + 1, i] = 0.12 * cm4.matrix[i, i + 1]
    m_slope_true[0, 1] = m_slope_true[1, 0] = 0.10 * cm4.matrix[0, 1]
    m_slope_true[4, 5] = m_slope_true[5, 4] = 0.10 * cm4.matrix[4, 5]

    s11, s21, s22 = simulate_dispersive_coupling_matrix(cm4.matrix, m_slope_true, omega_norm=w_arr, sigma_loss=0.01)
    disp_res = extract_dispersive_coupling_matrix(
        freq_mhz=freqs,
        s11=s11,
        s21=s21,
        s22=s22,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        order=4,
        target_topology="inline",
        target_matrix=cm4,
    )
    assert disp_res["dispersive_rmse"] < disp_res["standard_rmse"]
    assert disp_res["rmse_improvement_pct"] > 30.0

    # Planar/SIW Rev2 trim guidance: detune C1 & M12 and verify opposite corrective physical delta
    siw_res = synthesize_siw_filter(
        cm4, center_freq_mhz=28000.0, bandwidth_mhz=1400.0, cavity_shape="rectangular", substrate_preset="rogers_5880"
    )
    base_payload = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "siw_cavity_shape": "rectangular",
        "siw_layout": siw_res.layout,
        "siw_feed_type": "microstrip_taper",
        "substrate_preset": "rogers_5880",
        "substrate_er": 2.20,
        "substrate_tan_d": 0.0009,
        "substrate_height_mm": 0.254,
        "via_diameter_mm": siw_res.via_diameter_mm,
        "via_pitch_mm": siw_res.via_pitch_mm,
        "siw_cavities": [[c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_res.cavities],
        "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in siw_res.apertures if a.aperture_width_mm > 0],
        "feed_width_mm": siw_res.feed.feed_width_mm,
        "feed_length_mm": siw_res.feed.feed_length_mm,
        "taper_width_mm": siw_res.feed.taper_width_mm,
        "taper_length_mm": siw_res.feed.taper_length_mm,
    }
    m_ext = cm4.matrix.copy()
    m_ext[1, 1] += 0.35  # Cavity 1 resonates too LOW -> must SHORTEN cav_dim_1 (delta_mm < 0)
    m_ext[1, 2] = m_ext[2, 1] = cm4.matrix[1, 2] * 0.88  # Coupling 1-2 too weak -> must WIDEN iris_w_1_2 (delta_mm > 0)
    trim = generate_planar_revision_guidance(
        target_matrix=cm4.matrix,
        extracted_matrix=m_ext,
        base_payload=base_payload,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
    )
    by_var = {a["variable"]: a for a in trim["actions"]}
    assert by_var["cav_dim_1"]["delta_mm"] < 0.0
    assert by_var["iris_w_1_2"]["delta_mm"] > 0.0
    assert "siw_cavities" in trim["rev2_payload"]

    # Multi-unit batch S2P overlay via REST API
    sim_good = simulate_coupling_matrix(cm4, center_freq_mhz=f0, bandwidth_mhz=bw, freq_mhz=freqs, unloaded_q=800.0)
    sim_bad = simulate_coupling_matrix(m_ext, center_freq_mhz=f0, bandwidth_mhz=bw, freq_mhz=freqs, unloaded_q=800.0)
    s2p_good = export_raw_s2p_string(sim_good.freq_mhz, sim_good.s11, sim_good.s21, sim_good.s22)
    s2p_bad = export_raw_s2p_string(sim_bad.freq_mhz, sim_bad.s11, sim_bad.s21, sim_bad.s22)
    batch = analyze_batch_s2p_units(
        units=[{"name": "SN001", "s2p_text": s2p_good}, {"name": "SN002", "s2p_text": s2p_bad}],
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        target_rl_db=16.0,
    )
    assert batch["unit_count"] == 2
    assert batch["pass_count"] == 1
    assert batch["batch_yield_pct"] == 50.0

    client = TestClient(app)
    r_disp = client.post(
        "/api/v1/cme/extract-dispersive",
        json={
            "s2p_text": export_raw_s2p_string(freqs, s11, s21, s22),
            "center_freq_mhz": f0,
            "bandwidth_mhz": bw,
            "order": 4,
            "target_topology": "inline",
            "target_matrix": cm4.matrix.tolist(),
        },
    )
    assert r_disp.status_code == 200, r_disp.text
    assert r_disp.json()["data"]["rmse_improvement_pct"] > 30.0


def test_wave2_carbon_round1_regressions() -> None:
    """Regression suite locking in every Carbon Round 1 P0/P1/P2 fix on Wave 2."""
    client = TestClient(app)

    # 1. [P0-1 / P0-3 / P2-1] U-folded coaxial 3D & BOM fastener parity + CSV/screw_bom + zero bbox overhang
    ufold_payload = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 22.0,
        "cavity_height_mm": 26.0,
        "rod_diameter_mm": 6.0,
        "rod_lengths_mm": [19.0, 19.2, 19.2, 19.0],
        "iris_widths_mm": [9.0, 7.0, 9.0],
        "cross_iris": [[0, 3, 4.5]],
        "wall_thickness_mm": 4.0,
        "tuning_screw_depths_mm": [0.0, 0.0, 0.0, 0.0],
        "tap_heights_mm": [7.5, 7.5],
        "feedthrough_preset": "bead_038",
    }
    ufold_mdl = build_model_from_payload(ufold_payload)
    ufold_bom = build_coaxial_machining_bom(
        build_coax_params_from_payload(ufold_payload),
        center_freq_mhz=3000.0,
        bandwidth_mhz=150.0,
    )
    mf3d = ufold_mdl.metadata["mechanical_fasteners"]
    mfbom = ufold_bom["mechanical_fasteners"]
    assert mf3d["lid_bolt_count"] == mfbom["lid_bolt_count"]
    assert mf3d["flange_hole_count"] == mfbom["flange_hole_count"]
    # Both U-folded ports live on -x wall -> all flange holes must have wall_side == "-x"
    assert all(h["wall_side"] == "-x" for h in mf3d["flange_holes"])
    assert "Lid_Fastener_Hole" in ufold_bom["csv"]
    assert "Connector_Flange_Hole" in ufold_bom["csv"]
    assert any(s["role"] == "盖板紧固螺钉" for s in ufold_bom["fastener_bom"])
    # Flush lid fastener caps stay within 0.05 mm of outer housing cover plate
    _, bmax = ufold_mdl.bounding_box_mm
    assert abs(bmax[2] - (26.0 + 4.0)) <= 0.05

    # 2. [P0-4] Auto-resolved canonical trim + Rev2 DXF export for microstrip_coupled_line (N+1) & SIW CQ (cross_slot)
    cm4_in = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline"
    ).matrix
    m_ext_in = cm4_in.matrix.copy()
    m_ext_in[1, 1] += 0.25
    m_ext_in[1, 2] = m_ext_in[2, 1] = cm4_in.matrix[1, 2] * 0.90

    r_cl = client.post(
        "/api/v1/cme/planar-trim-guidance",
        json={
            "target_matrix": cm4_in.matrix.tolist(),
            "extracted_matrix": m_ext_in.tolist(),
            "base_payload": {
                "filter_kind": "microstrip_coupled_line",
                "order": 4,
                "substrate_preset": "rogers_4350b",
                "feed_mode": "coupled",
            },
            "center_freq_mhz": 5000.0,
            "bandwidth_mhz": 500.0,
        },
    )
    assert r_cl.status_code == 200, r_cl.text
    cl_rev2 = r_cl.json()["data"]["rev2_payload"]
    assert len(cl_rev2["strip_widths_mm"]) == len(cl_rev2["strip_lengths_mm"]) == 5  # N+1!
    r_cl_dxf = client.post("/api/v1/em/geometry/export", json={**cl_rev2, "matrix": None, "fmt": "dxf"})
    assert r_cl_dxf.status_code == 200, r_cl_dxf.text

    cm4_cq = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cq"
    ).matrix
    # Use explicit negative capacitive cross-coupling M14 < 0 to verify SIW cross_slot synthesis + trim + DXF
    m_tgt_cq = cm4_cq.matrix.copy()
    m_tgt_cq[1, 4] = m_tgt_cq[4, 1] = -abs(float(cm4_cq.matrix[1, 4]))
    m_ext_cq = m_tgt_cq.copy()
    m_ext_cq[1, 1] += 0.25
    m_ext_cq[1, 4] = m_ext_cq[4, 1] = m_tgt_cq[1, 4] * 0.85

    r_siw_cq = client.post(
        "/api/v1/cme/planar-trim-guidance",
        json={
            "target_matrix": m_tgt_cq.tolist(),
            "extracted_matrix": m_ext_cq.tolist(),
            "base_payload": {
                "filter_kind": "siw_cavity",
                "order": 4,
                "siw_cavity_shape": "rectangular",
                "siw_feed_type": "coax_probe",
                "substrate_preset": "rogers_5880",
            },
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
        },
    )
    assert r_siw_cq.status_code == 200, r_siw_cq.text
    siw_data = r_siw_cq.json()["data"]
    assert len(siw_data["rev2_payload"].get("siw_cross_slots") or []) >= 1
    assert any(a["kind"] == "cross_slot" and "跨耦合缝隙" in a["action_zh"] for a in siw_data["actions"])
    r_siw_dxf = client.post(
        "/api/v1/em/geometry/export", json={**siw_data["rev2_payload"], "matrix": None, "fmt": "dxf"}
    )
    assert r_siw_dxf.status_code == 200, r_siw_dxf.text

    # 3. [P0-5] Strict HTTP 422 (never 500) on malformed matrices, LPF trim, and disjoint S2P spans
    r_lpf = client.post(
        "/api/v1/cme/planar-trim-guidance",
        json={
            "target_matrix": cm4_cq.matrix.tolist(),
            "extracted_matrix": m_ext_cq.tolist(),
            "base_payload": {"filter_kind": "microstrip_stepped_lpf", "order": 4},
            "center_freq_mhz": 3000.0,
            "bandwidth_mhz": 500.0,
        },
    )
    assert r_lpf.status_code == 422

    r_nonsq = client.post(
        "/api/v1/cme/planar-trim-guidance",
        json={
            "target_matrix": [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            "extracted_matrix": [[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            "base_payload": {"filter_kind": "siw_cavity", "order": 4},
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
        },
    )
    assert r_nonsq.status_code == 422

    s2p_lo = "# MHz S RI R 50\n1000 0.9 0.0 0.1 0.0 0.1 0.0 0.9 0.0\n1500 0.9 0.0 0.1 0.0 0.1 0.0 0.9 0.0\n"
    s2p_hi = "# MHz S RI R 50\n5000 0.9 0.0 0.1 0.0 0.1 0.0 0.9 0.0\n5500 0.9 0.0 0.1 0.0 0.1 0.0 0.9 0.0\n"
    r_disj = client.post(
        "/api/v1/cme/batch-overlay",
        json={
            "units": [{"name": "A", "s2p_text": s2p_lo}, {"name": "B", "s2p_text": s2p_hi}],
            "center_freq_mhz": 3000.0,
            "bandwidth_mhz": 200.0,
        },
    )
    assert r_disj.status_code == 422

    # 4. [P1-2] PCB variance attribution strictly separates etch_tol from thickness_tol
    y_no_etch = analyze_pcb_process_yield(
        matrix=cm4_cq.matrix,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5000.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
        etch_tol_um=0.0,
        er_tol=0.0,
        h_tol_pct=8.0,
        drill_tol_um=0.0,
        num_samples=60,
        seed=1,
    )
    assert y_no_etch["variance_attribution_pct"]["etch_tol"] == 0.0
    assert y_no_etch["variance_attribution_pct"]["thickness_tol"] > 99.0

    # SIW modal impedance power handling should yield physically realistic CW power (> 20 W on 0.508 mm RO5880)
    p_siw = analyze_pcb_power_handling(
        filter_kind="siw_cavity",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        order=4,
        substrate_preset="rogers_5880",
        height_mm=0.508,
        input_power_w=10.0,
        altitude_km=50.0,
    )
    assert p_siw["max_safe_cw_power_w"] > 20.0
    assert p_siw["estimated_unloaded_q"] > 150.0


def test_wave2_carbon_round2_p0_3_3d_bom_parity_and_zx_drill_clearance() -> None:
    """Lock in Carbon Round 2 [P0-3] fixes: exact 3D==BOM parity across ZX/inverted/side_wall/bottom_floor & zero 3D drill collisions."""
    from bridge_em.coax_fasteners import _hole_segment_3d, _segment_distance_3d

    f_dir_map = {"-x": (1.0, 0.0, 0.0), "+x": (-1.0, 0.0, 0.0), "-y": (0.0, 1.0, 0.0), "+y": (0.0, -1.0, 0.0), "-z": (0.0, 0.0, 1.0)}
    lb_dir_map = {"+z": (0.0, 0.0, -1.0), "-z": (0.0, 0.0, 1.0), "-y": (0.0, 1.0, 0.0), "+y": (0.0, -1.0, 0.0)}

    # 1. ZX interdigital_inline across all 3 port faces & 3 connector presets: exact 3D == BOM parity + zero 3D drill overlap!
    for port_face in ("end_wall", "side_wall", "bottom_floor"):
        for preset in ("bead_038", "sma_ptfe_127", "conn_185_ptfe_030"):
            pl = {
                "filter_kind": "coaxial_cavity",
                "order": 4,
                "cavity_width_mm": 12.0,
                "cavity_height_mm": 16.0,
                "rod_diameter_mm": 3.2,
                "rod_lengths_mm": [11.5, 11.5, 11.5, 11.5],
                "iris_widths_mm": [7.5, 6.5, 7.5],
                "iris_thickness_mm": 1.2,
                "wall_thickness_mm": 3.5,
                "tuning_screw_depths_mm": [0.4, 0.4, 0.4, 0.4],
                "tap_heights_mm": [4.5, 4.5],
                "port_heights_mm": [5.0, 5.0],
                "port_face": port_face,
                "feedthrough_preset": preset,
                "cross_coupling_style": "interdigital_inline",
            }
            mdl = build_model_from_payload(pl)
            bom = build_coaxial_machining_bom(build_coax_params_from_payload(pl), center_freq_mhz=6000.0, bandwidth_mhz=400.0)
            mf3 = mdl.metadata["mechanical_fasteners"]
            mfb = bom["mechanical_fasteners"]
            assert mf3["lid_bolt_count"] == mfb["lid_bolt_count"], f"{port_face}/{preset} lid count mismatch"
            assert mf3["flange_hole_count"] == mfb["flange_hole_count"], f"{port_face}/{preset} flange count mismatch"
            assert mf3["lid_bolts"] == mfb["lid_bolts"]
            assert mf3["flange_holes"] == mfb["flange_holes"]

            # Verify strict 3D drill-bore segment clearance >= 0.35 mm between EVERY flange hole & lid bolt
            for fh in mf3["flange_holes"]:
                p0, p1 = _hole_segment_3d(fh["x_mm"], fh["y_mm"], fh["z_mm"], f_dir_map[fh["wall_side"]], fh["thread_depth_mm"])
                for lb in mf3["lid_bolts"]:
                    q0, q1 = _hole_segment_3d(
                        lb["x_mm"],
                        lb["y_mm"],
                        lb["z_mm"],
                        lb_dir_map[lb["face"]],
                        3.5 + float(lb["thread_depth_mm"]),
                    )
                    d3 = _segment_distance_3d(p0, p1, q0, q1)
                    clearance = d3 - 0.5 * float(fh["diameter_mm"]) - 0.5 * float(lb["diameter_mm"])
                    assert clearance >= 0.34, f"Collision {port_face}/{preset}: {fh['id']} vs {lb['id']} clr={clearance:.3f}"

    # 2. U-folded side_wall: Port 1 sits on +y and Port 2 sits on -y, with exact 3D == BOM parity
    uf_side = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 22.0,
        "cavity_height_mm": 26.0,
        "rod_diameter_mm": 6.0,
        "rod_lengths_mm": [19.0, 19.2, 19.2, 19.0],
        "iris_widths_mm": [9.0, 7.0, 9.0],
        "cross_iris": [[0, 3, 4.5]],
        "cross_coupling_style": "coupling_screw_window",
        "wall_thickness_mm": 4.0,
        "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
        "tap_heights_mm": [7.5, 7.5],
        "port_face": "side_wall",
        "feedthrough_preset": "bead_038",
    }
    mdl_s = build_model_from_payload(uf_side)
    bom_s = build_coaxial_machining_bom(build_coax_params_from_payload(uf_side), center_freq_mhz=3000.0, bandwidth_mhz=150.0)
    mf3_s = mdl_s.metadata["mechanical_fasteners"]
    mfb_s = bom_s["mechanical_fasteners"]
    assert mf3_s["lid_bolts"] == mfb_s["lid_bolts"]
    assert mf3_s["flange_holes"] == mfb_s["flange_holes"]
    p1_sides = {h["wall_side"] for h in mf3_s["flange_holes"] if h["port"] == 1}
    p2_sides = {h["wall_side"] for h in mf3_s["flange_holes"] if h["port"] == 2}
    assert p1_sides == {"+y"} and p2_sides == {"-y"}
