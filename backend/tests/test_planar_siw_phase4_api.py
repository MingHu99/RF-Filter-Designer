"""Phase 4 API tests: /api/v1/substrates, /dimension/planar, /dimension/siw, 3D preview, Gerber/STEP/DXF export & PCB BOM."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.synth import synthesize_coupling_matrix
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_substrates_catalog_and_planar_siw_dimension_endpoints() -> None:
    r_sub = client.get("/api/v1/substrates")
    assert r_sub.status_code == 200
    body_sub = r_sub.json()
    assert body_sub["ok"] is True
    preset_ids = {p["id"] for p in body_sub["data"]["substrates"]}
    assert {"rogers_5880", "rogers_4350b", "alumina_996", "fused_quartz", "ltcc_9k7"}.issubset(preset_ids)

    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    mat_list = cm4.matrix.tolist()

    # 1. Planar 5-topology endpoint (hairpin + open_loop + interdigital 75 Ohm + shield)
    r_pl = client.post(
        "/api/v1/dimension/planar",
        json={
            "matrix": mat_list,
            "filter_kind": "microstrip_hairpin",
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 800.0,
            "substrate_preset": "rogers_4350b",
            "height_mm": 0.508,
            "z0_ohm": 75.0,
            "shield_enabled": True,
        },
    )
    assert r_pl.status_code == 200, r_pl.text
    d_pl = r_pl.json()["data"]
    assert d_pl["z0_ohm"] == 75.0
    assert d_pl["shield_enclosure_mm"] is not None
    assert d_pl["unloaded_q"] > 20.0
    assert d_pl["dfm"]["status"] in ("pass", "warning", "prohibited")

    # 2. SIW endpoint across all 3 cavity shapes
    for shape, feed in (
        ("rectangular", "microstrip_taper"),
        ("circular", "gcpw_taper"),
        ("hexagonal", "coax_probe"),
    ):
        r_siw = client.post(
            "/api/v1/dimension/siw",
            json={
                "matrix": mat_list,
                "center_freq_mhz": 28000.0,
                "bandwidth_mhz": 1400.0,
                "cavity_shape": shape,
                "substrate_preset": "rogers_5880",
                "height_mm": 0.254,
                "feed_type": feed,
                "z0_ohm": 50.0,
            },
        )
        assert r_siw.status_code == 200, r_siw.text
        d_siw = r_siw.json()["data"]
        assert d_siw["cavity_shape"] == shape
        assert len(d_siw["cavities"]) == 4
        assert d_siw["unloaded_q"] > 100.0


def test_planar_and_siw_3d_preview_gerber_export_and_pcb_bom() -> None:
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    mat_list = cm4.matrix.tolist()

    # 1. SIW Hexagonal 3D preview + Gerber/Excellon export + PCB BOM
    siw_req = {
        "filter_kind": "siw_cavity",
        "matrix": mat_list,
        "order": 4,
        "center_freq_mhz": 28000.0,
        "bandwidth_mhz": 1400.0,
        "substrate_preset": "rogers_5880",
        "substrate_er": 2.2,
        "substrate_tan_d": 0.0009,
        "substrate_height_mm": 0.254,
        "siw_cavity_shape": "hexagonal",
        "siw_feed_type": "microstrip_taper",
        "z0_ohm": 50.0,
    }
    r_prev = client.post("/api/v1/em/geometry/preview", json=siw_req)
    assert r_prev.status_code == 200, r_prev.text
    mesh = r_prev.json()["data"]
    assert mesh["filter_kind"] == "siw_cavity"
    assert any(p["category"] == "via" for p in mesh["parts"])

    r_gerb = client.post("/api/v1/em/geometry/export", json={**siw_req, "fmt": "gerber"})
    assert r_gerb.status_code == 200, r_gerb.text
    gerb = r_gerb.json()["data"]
    assert gerb["format"] == "gerber"
    assert {"top_copper.gtl", "bottom_ground.gbl", "board_outline.gko", "drill_vias.drl"}.issubset(gerb["files"].keys())
    assert gerb["summary"]["drill_hole_count"] >= 20

    r_bom = client.post("/api/v1/em/geometry/bom", json=siw_req)
    assert r_bom.status_code == 200, r_bom.text
    bom = r_bom.json()["data"]
    assert "PCB 制板工艺单" in bom["markdown"]

    # 2. Microstrip Interdigital 3D preview + Gerber export
    ms_req = {
        "filter_kind": "microstrip_interdigital",
        "matrix": mat_list,
        "order": 4,
        "center_freq_mhz": 10000.0,
        "bandwidth_mhz": 1200.0,
        "substrate_preset": "rogers_4350b",
        "substrate_er": 3.66,
        "substrate_height_mm": 0.508,
        "z0_ohm": 50.0,
    }
    r_ms_prev = client.post("/api/v1/em/geometry/preview", json=ms_req)
    assert r_ms_prev.status_code == 200, r_ms_prev.text
    assert any(p["category"] == "via" for p in r_ms_prev.json()["data"]["parts"])

    r_ms_gerb = client.post("/api/v1/em/geometry/export", json={**ms_req, "fmt": "gerber"})
    assert r_ms_gerb.status_code == 200, r_ms_gerb.text
    ms_summary = r_ms_gerb.json()["data"]["summary"]
    assert ms_summary["drill_hole_count"] == 4 + ms_summary["cpwg_stitch_via_count"]


def test_carbon_round1_regressions_all_p0_and_p1_fixes() -> None:
    """Verify every P0/P1 Carbon Round 1 finding across SIW, Microstrip, Gerber, BOM, HFSS & API."""
    import numpy as np
    from app.core.matrix import CouplingMatrix
    from app.core.planar_synth import synthesize_microstrip_filter
    from app.core.siw_synth import synthesize_siw_filter
    from bridge_em.gerber_export import export_pcb_gerber_bundle
    from bridge_em.hfss_planar_siw import _extract_planar_spec, build_native_planar_or_siw_hfss_script
    from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
    from bridge_em.pcb_bom import build_pcb_fabrication_bom
    from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth

    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cq").matrix

    # [P0-2] Hexagonal folded_cq SIW with microstrip_taper & gcpw_taper -> BOTH ports flush on x_board_min!
    for feed in ("microstrip_taper", "gcpw_taper"):
        s_hex = synthesize_siw_filter(
            cm_cq,
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
            cavity_shape="hexagonal",
            substrate_preset="rogers_5880",
            feed_type=feed,
        )
        m_hex = build_siw_filter_model(siw_params_from_synth(s_hex))
        sp_hex = _extract_planar_spec(m_hex, center_freq_mhz=28000.0, bandwidth_mhz=1400.0)
        assert len(sp_hex["port_specs"]) == 2
        for ps in sp_hex["port_specs"]:
            assert ps["side"] == "-x"
            assert abs(float(ps["x_edge"]) - float(sp_hex["board_x0"])) < 1e-3

    # [P0-3 & P1-2] Folded Open-Loop CQ with positive magnetic M14 -> +X margin > 0, magnetic orientation, tap offset applied!
    m_mag = cm_cq.matrix.copy()
    m_mag[1, 4] = abs(m_mag[1, 4])
    m_mag[4, 1] = abs(m_mag[4, 1])
    cm_mag = CouplingMatrix.from_array(np.asarray(m_mag, dtype=np.float64), "cq")
    ol_synth = synthesize_microstrip_filter(
        cm_mag,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=10000.0,
        bandwidth_mhz=800.0,
        substrate_preset="rogers_4350b",
        shield_enabled=True,
    )
    ol_params = microstrip_params_from_synth(ol_synth)
    assert ol_params.cross_coupling_electric is False
    ol_mdl = build_microstrip_filter_model(ol_params)
    (bx0, _by0), (bx1, _by1) = ol_mdl.metadata["board_bounds_xy_mm"]
    res_max_x = max(
        float(p.vertices[:, 0].max()) for p in ol_mdl.parts if p.category == "copper_trace"
    )
    assert bx1 - res_max_x >= 1.5, f"Folded CQ R2/R3 too close to +X board edge: {bx1 - res_max_x}"

    # [P1-3] HFSS script includes FullResistance=z0_port & sanitized material name & no premature ready before solving
    sc = build_native_planar_or_siw_hfss_script(
        ol_mdl,
        project_path="exports/test_ol.aedt",
        s2p_out_path="exports/test_ol.s2p",
        center_freq_mhz=10000.0,
        bandwidth_mhz=800.0,
        run_simulation=True,
    )
    assert '"FullResistance:=", "z0_port"' in sc
    assert '_release_job_lease()' in sc
    assert '_acquire_com_lock()' in sc

    # [P1-5] Coax-probe SIW Gerber bottom layer has inner %LPD*% annular pad & PCB BOM includes probe drills + DFM!
    s_prb = synthesize_siw_filter(
        cm_cq,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
        feed_type="coax_probe",
    )
    m_prb = build_siw_filter_model(siw_params_from_synth(s_prb))
    gerb_prb = export_pcb_gerber_bundle(m_prb)
    gbl_txt = gerb_prb["files"]["bottom_ground.gbl"]
    assert "%LPC*%" in gbl_txt and gbl_txt.count("D03*") >= 4  # 2 anti-pad clearances + 2 inner annular pads!
    bom_prb = build_pcb_fabrication_bom(m_prb, dfm=s_prb.dfm)
    assert "PCB DFM 工艺审查" in bom_prb["markdown"]
    assert "同轴探针" in bom_prb["markdown"]
    assert bom_prb["drill_summary"] and all(
        isinstance(entry["count"], int) and isinstance(entry["type"], str)
        for entry in bom_prb["drill_summary"]
    )
    assert sum(entry["count"] for entry in bom_prb["drill_summary"]) == bom_prb["via_count"] + bom_prb["probe_count"]
    assert "msvcrt.locking" in sc and "FileShare" in sc
    assert 'globals().get("__WORKER_PROJECT__") is not None' in sc

    # [P1-3] Live mutual-exclusion & timeout/cleanup execution test of generated _acquire_com_lock/_release_com_lock
    import tempfile

    with tempfile.TemporaryDirectory() as tmpd:
        lock_f = str(Path(tmpd) / ".hfss_com.lock")
        st_f = str(Path(tmpd) / "hfss_status.json")
        sc_lock = build_native_planar_or_siw_hfss_script(
            ol_mdl,
            project_path=str(Path(tmpd) / "test.aedt"),
            s2p_out_path=str(Path(tmpd) / "test.s2p"),
            center_freq_mhz=10000.0,
            bandwidth_mhz=800.0,
            status_path=st_f,
            attach_existing=False,
            com_lock_path=lock_f,
        )
        ns: dict = {"__name__": "test_planar_lock_ns"}
        exec(compile(sc_lock, "test_planar_lock.py", "exec"), ns)
        # Must acquire lock even when attach_existing=False (initial IronPython launch!)
        h1 = ns["_acquire_com_lock"](timeout_s=2.0)
        assert h1 is not None
        # Second acquisition while held MUST time out with RuntimeError
        timed_out = False
        try:
            ns["_acquire_com_lock"](timeout_s=0.35)
        except RuntimeError:
            timed_out = True
        assert timed_out, "Second COM lock acquisition succeeded while first lock was held!"
        ns["_release_com_lock"](h1)
        # Lockfile persists (matching solvers.py) and can now be re-acquired cleanly
        assert Path(lock_f).is_file()
        h2 = ns["_acquire_com_lock"](timeout_s=2.0)
        assert h2 is not None
        ns["_release_com_lock"](h2)

    # [P1-6] Geometry3DRequest preset is NOT clobbered when numeric overrides are omitted; API BOM includes DFM!
    r_prev_5880 = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "filter_kind": "siw_cavity",
            "matrix": cm_cq.matrix.tolist(),
            "order": 4,
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
            "substrate_preset": "rogers_5880",
            "siw_cavity_shape": "hexagonal",
        },
    )
    assert r_prev_5880.status_code == 200, r_prev_5880.text
    meta_5880 = r_prev_5880.json()["data"]["metadata"]
    assert abs(float(meta_5880["substrate_er"]) - 2.20) < 1e-3
    assert abs(float(meta_5880["substrate_height_mm"]) - 0.254) < 1e-3

    r_bom_api = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "siw_cavity",
            "matrix": cm_cq.matrix.tolist(),
            "order": 4,
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
            "substrate_preset": "rogers_5880",
            "siw_feed_type": "coax_probe",
        },
    )
    assert r_bom_api.status_code == 200, r_bom_api.text
    assert "PCB DFM 工艺审查" in r_bom_api.json()["data"]["markdown"]

    # [P1-6] /api/v1/em/scripts accepts siw_cavity and all microstrip topologies without HTTP 422!
    r_scr = client.post(
        "/api/v1/em/scripts",
        json={
            "solver": "pyaedt",
            "filter_kind": "siw_cavity",
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
        },
    )
    assert r_scr.status_code == 200, r_scr.text


def test_planar_lpf_siw_3d_order_exact_parity() -> None:
    """Verify 3D assembly previews preserve exact N-order geometry for LPF (incl. N=12 & matrix=None), Microstrip, and SIW."""
    client = TestClient(app)

    # 1. Stepped-impedance LPF works without bandpass matrix and up to N=12..14
    for n_lpf in (5, 12):
        r_lpf = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": "microstrip_stepped_lpf",
                "matrix": None,
                "order": n_lpf,
                "center_freq_mhz": 2000.0,
                "bandwidth_mhz": 400.0,
                "substrate_preset": "rogers_4350b",
            },
        )
        assert r_lpf.status_code == 200, r_lpf.text
        data_lpf = r_lpf.json()["data"]
        assert data_lpf["order"] == n_lpf
        sec_parts = [p for p in data_lpf["parts"] if p["id"].startswith("lpf_section_")]
        assert len(sec_parts) == n_lpf

        r_dim_lpf = client.post(
            "/api/v1/dimension/lpf",
            json={"order": n_lpf, "cutoff_freq_mhz": 2000.0, "return_loss_db": 20.0, "er": 3.66, "height_mm": 0.508},
        )
        assert r_dim_lpf.status_code == 200, r_dim_lpf.text
        assert len(r_dim_lpf.json()["data"]["sections"]) == n_lpf

    # 2. Microstrip parallel coupled-line preserves exact N copper resonators + 2 gold coupled feed arms
    for n_ms in (5, 7):
        cm_n = synthesize_coupling_matrix(order=n_ms, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
        r_ms = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": "microstrip_coupled_line",
                "matrix": cm_n.matrix.tolist(),
                "order": n_ms,
                "center_freq_mhz": 10000.0,
                "bandwidth_mhz": 800.0,
                "substrate_preset": "rogers_4350b",
            },
        )
        assert r_ms.status_code == 200, r_ms.text
        data_ms = r_ms.json()["data"]
        assert data_ms["order"] == n_ms
        res_parts = [p for p in data_ms["parts"] if p["id"].startswith("resonator_")]
        arm_parts = [p for p in data_ms["parts"] if p["id"].startswith("coupled_arm_")]
        assert len(res_parts) == n_ms
        assert len(arm_parts) == 2
        assert all(p["color"] == "#d97706" for p in res_parts)
        assert all(p["color"] == "#f59e0b" for p in arm_parts)

    # 3. SIW preserves exact N cavities in 3D preview
    for n_siw in (5, 7):
        cm_s = synthesize_coupling_matrix(order=n_siw, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
        r_siw = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": "siw_cavity",
                "matrix": cm_s.matrix.tolist(),
                "order": n_siw,
                "center_freq_mhz": 28000.0,
                "bandwidth_mhz": 1400.0,
                "substrate_preset": "rogers_5880",
            },
        )
        assert r_siw.status_code == 200, r_siw.text
        data_siw = r_siw.json()["data"]
        assert data_siw["order"] == n_siw
        assert len(data_siw["metadata"]["cavities"]) == n_siw


def test_full_pipeline_supports_order_16() -> None:
    """Verify end-to-end N=16 synthesis, 3D CAD (coax/microstrip/LPF/SIW/waveguide/DR), bandstop, wizard & Space Mapping."""
    from app.core.opt import run_space_mapping

    client = TestClient(app)
    cm16 = synthesize_coupling_matrix(
        order=16, return_loss_db=20.0, transmission_zeros=[], topology="inline"
    ).matrix
    assert cm16.order == 16

    # 1. Coaxial, Microstrip Hairpin, Microstrip Coupled-Line, SIW & Stepped-Z LPF 3D previews at N=16
    for kind, f0, bw, mat in (
        ("coaxial_cavity", 2400.0, 120.0, cm16.matrix.tolist()),
        ("microstrip_hairpin", 10000.0, 800.0, cm16.matrix.tolist()),
        ("microstrip_coupled_line", 10000.0, 800.0, cm16.matrix.tolist()),
        ("siw_cavity", 28000.0, 1400.0, cm16.matrix.tolist()),
        ("microstrip_stepped_lpf", 2000.0, 400.0, None),
    ):
        r = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": kind,
                "matrix": mat,
                "order": 16,
                "center_freq_mhz": f0,
                "bandwidth_mhz": bw,
                "substrate_preset": "rogers_4350b",
            },
        )
        assert r.status_code == 200, f"{kind} N=16 failed: {r.text}"
        assert r.json()["data"]["order"] == 16

    # 2. Stepped-Z LPF dimension endpoint at N=16
    r_lpf = client.post(
        "/api/v1/dimension/lpf",
        json={"order": 16, "cutoff_freq_mhz": 2000.0, "return_loss_db": 20.0, "er": 3.66, "height_mm": 0.508},
    )
    assert r_lpf.status_code == 200, r_lpf.text
    assert len(r_lpf.json()["data"]["sections"]) == 16

    # 3. Rectangular waveguide, DR, Bandstop & Spec-to-Order Wizard at N=16
    r_wg = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={"order": 16, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0, "include_3d_mesh": True},
    )
    assert r_wg.status_code == 200, r_wg.text
    assert r_wg.json()["data"]["mesh_3d"]["order"] == 16

    r_dr = client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={"order": 16, "center_freq_mhz": 3500.0, "bandwidth_mhz": 80.0, "include_3d_mesh": True},
    )
    assert r_dr.status_code == 200, r_dr.text
    assert r_dr.json()["data"]["mesh_3d"]["order"] == 16

    r_bs = client.post(
        "/api/v1/synthesize/bandstop",
        json={"order": 16, "center_freq_mhz": 2450.0, "stopband_bw_mhz": 100.0},
    )
    assert r_bs.status_code == 200, r_bs.text
    assert r_bs.json()["data"]["order"] == 16

    r_wiz = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "stopband_specs": [{"freq_mhz": 2465.0, "min_atten_db": 60.0}],
            "max_order": 16,
            "allow_transmission_zeros": True,
        },
    )
    assert r_wiz.status_code == 200, r_wiz.text

    # 4. Built-in Space Mapping accepts N=16 without crashing
    sm_res = run_space_mapping(
        cm16,
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        max_iterations=1,
        target_rl_db=18.0,
    )
    assert len(sm_res.final_design.resonator_lengths_mm) == 16


def test_planar_tapped_line_and_pcb_fab_limits() -> None:
    """Verify Wong tapped-line feed auto-switch, Hairpin feed modes, and 0.08 mm PCB limits across all planar/SIW models."""
    from app.services.planar_asm import build_planar_asm_var_plan
    from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script
    from bridge_em.model_factory import build_model_from_payload

    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    mat4 = cm4.matrix.tolist()

    # 1. Parallel coupled-line wideband / thin substrate -> auto-switches to Wong 50-ohm tapped-line feed
    r_cl = client.post(
        "/api/v1/dimension/planar",
        json={
            "matrix": mat4,
            "filter_kind": "microstrip_coupled_line",
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 1500.0,
            "substrate_preset": "rogers_4350b",
            "height_mm": 0.254,
            "feed_mode": "auto",
            "min_gap_mm": 0.08,
        },
    )
    assert r_cl.status_code == 200, r_cl.text
    d_cl = r_cl.json()["data"]
    assert d_cl["feed_mode"] == "tapped"
    assert d_cl["feed_auto_switched"] is True
    assert d_cl["tap_offset_mm"] is not None and d_cl["tap_offset_mm"] > 0.0
    assert len(d_cl["stages"]) == 3  # N - 1 interior coupled stages (tight end gaps eliminated!)
    assert all(float(st["gap_mm"]) >= 0.08 - 1e-6 for st in d_cl["stages"])
    assert d_cl["dfm"]["status"] != "prohibited"

    cl_3d_req = {
        "filter_kind": "microstrip_coupled_line",
        "matrix": mat4,
        "order": 4,
        "center_freq_mhz": 10000.0,
        "bandwidth_mhz": 1500.0,
        "substrate_preset": "rogers_4350b",
        "substrate_height_mm": 0.254,
        "feed_mode": "auto",
        "min_gap_mm": 0.08,
    }
    r_cl_3d = client.post("/api/v1/em/geometry/preview", json=cl_3d_req)
    assert r_cl_3d.status_code == 200, r_cl_3d.text
    cl_mesh = r_cl_3d.json()["data"]
    cl_part_ids = {p["id"] for p in cl_mesh["parts"]}
    assert len([p for p in cl_mesh["parts"] if p["id"].startswith("resonator_")]) == 4
    assert {"tap_riser_in", "tap_riser_out"}.issubset(cl_part_ids)
    assert not any(pid.startswith("coupled_arm_") for pid in cl_part_ids)

    # Gerber + DXF + HFSS script + Auto-ASM + CME Trim Guidance all work on tapped coupled-line!
    for fmt in ("gerber", "dxf"):
        r_exp = client.post("/api/v1/em/geometry/export", json={**cl_3d_req, "fmt": fmt})
        assert r_exp.status_code == 200, f"tapped coupled-line {fmt} failed: {r_exp.text}"

    tapped_payload = {
        "filter_kind": "microstrip_coupled_line",
        "order": 4,
        "substrate_preset": "rogers_4350b",
        "substrate_er": 3.66,
        "substrate_height_mm": 0.254,
        "feed_mode": "tapped",
        "feed_width_mm": d_cl["feed_width_mm"],
        "feed_length_mm": d_cl["feed_length_mm"],
        "strip_widths_mm": [st["width_mm"] for st in d_cl["stages"]],
        "strip_lengths_mm": [st["length_mm"] for st in d_cl["stages"]],
        "gaps_mm": [st["gap_mm"] for st in d_cl["stages"]],
        "tap_offset_mm": d_cl["tap_offset_mm"],
        "tap_offset_in_mm": d_cl["tap_offset_in_mm"],
        "tap_offset_out_mm": d_cl["tap_offset_out_mm"],
    }
    mdl_tap = build_model_from_payload(tapped_payload)
    sc_tap = build_native_planar_or_siw_hfss_script(
        mdl_tap,
        project_path="exports/test_cl_tap.aedt",
        s2p_out_path="exports/test_cl_tap.s2p",
        center_freq_mhz=10000.0,
        bandwidth_mhz=1500.0,
        run_simulation=False,
    )
    assert "tap_riser_in" in sc_tap and "WavePort" in sc_tap

    asm_vars = build_planar_asm_var_plan(tapped_payload, cm4.matrix, symmetric=True)
    assert any(v.kind == "tap_offset" for v in asm_vars)
    gap_vars = [v for v in asm_vars if v.kind == "gap"]
    assert gap_vars and all((0, 1) not in v.cm_pairs for v in gap_vars)

    m_ext = cm4.matrix.copy()
    m_ext[1, 1] += 0.20
    m_ext[0, 1] = m_ext[1, 0] = cm4.matrix[0, 1] * 0.92
    r_trim = client.post(
        "/api/v1/cme/planar-trim-guidance",
        json={
            "target_matrix": mat4,
            "extracted_matrix": m_ext.tolist(),
            "base_payload": {
                "filter_kind": "microstrip_coupled_line",
                "order": 4,
                "substrate_preset": "rogers_4350b",
                "substrate_height_mm": 0.254,
                "feed_mode": "auto",
                "min_gap_mm": 0.08,
            },
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 1500.0,
        },
    )
    assert r_trim.status_code == 200, r_trim.text
    trim_data = r_trim.json()["data"]
    assert trim_data["rev2_payload"]["feed_mode"] == "tapped"
    assert any(a["kind"] == "tap_offset" for a in trim_data["actions"])
    r_trim_dxf = client.post(
        "/api/v1/em/geometry/export",
        json={**trim_data["rev2_payload"], "matrix": None, "fmt": "dxf"},
    )
    assert r_trim_dxf.status_code == 200, r_trim_dxf.text

    # 2. Hairpin supports both tapped (default) and edge-coupled feed modes in 3D CAD
    for mode, expect_arms in (("tapped", False), ("coupled", True)):
        r_hp = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": "microstrip_hairpin",
                "matrix": mat4,
                "order": 4,
                "center_freq_mhz": 10000.0,
                "bandwidth_mhz": 600.0,
                "substrate_preset": "rogers_4350b",
                "feed_mode": mode,
                "min_gap_mm": 0.08,
            },
        )
        assert r_hp.status_code == 200, r_hp.text
        hp_ids = {p["id"] for p in r_hp.json()["data"]["parts"]}
        has_arms = "coupled_arm_in" in hp_ids and "coupled_arm_out" in hp_ids
        assert has_arms is expect_arms

    # 3. Stepped-impedance LPF on ultra-thin substrate auto-relaxes Z_high to keep W >= 0.08 mm
    r_lpf = client.post(
        "/api/v1/dimension/planar",
        json={
            "matrix": mat4,
            "filter_kind": "microstrip_stepped_lpf",
            "center_freq_mhz": 5000.0,
            "bandwidth_mhz": 1000.0,
            "substrate_preset": "rogers_4350b",
            "height_mm": 0.127,
            "feed_mode": "auto",
            "min_gap_mm": 0.08,
        },
    )
    assert r_lpf.status_code == 200, r_lpf.text
    d_lpf = r_lpf.json()["data"]
    assert d_lpf["feed_auto_switched"] is True
    assert all(float(st["width_mm"]) >= 0.08 - 1e-6 for st in d_lpf["stages"])
    assert d_lpf["dfm"]["status"] != "prohibited"

    # 4. Open-loop, Interdigital & SIW GCPW honor custom PCB min_gap_mm floor
    for kind in ("microstrip_open_loop", "microstrip_interdigital"):
        r_p = client.post(
            "/api/v1/dimension/planar",
            json={
                "matrix": mat4,
                "filter_kind": kind,
                "center_freq_mhz": 10000.0,
                "bandwidth_mhz": 1200.0,
                "substrate_preset": "rogers_4350b",
                "height_mm": 0.254,
                "min_gap_mm": 0.10,
            },
        )
        assert r_p.status_code == 200, r_p.text
        dp = r_p.json()["data"]
        assert all(float(g) >= 0.10 - 1e-6 for g in dp["coupling_gaps_mm"])

    r_siw = client.post(
        "/api/v1/dimension/siw",
        json={
            "matrix": mat4,
            "center_freq_mhz": 28000.0,
            "bandwidth_mhz": 1400.0,
            "cavity_shape": "rectangular",
            "substrate_preset": "rogers_5880",
            "height_mm": 0.254,
            "feed_type": "gcpw_taper",
            "min_gap_mm": 0.12,
        },
    )
    assert r_siw.status_code == 200, r_siw.text
    d_siw = r_siw.json()["data"]
    assert float(d_siw["feed"]["cpw_gap_mm"]) >= 0.12 - 1e-6


def test_em_calibration_distinct_cross_coupling_k_curves() -> None:
    """Verify /api/v1/em/calibration returns distinct cross_coupling_k_curve across all 5 coaxial coupling styles."""
    cm4 = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cq"
    ).matrix
    curves: dict[str, dict] = {}
    for style in (
        "inductive_iris",
        "coupling_screw_window",
        "reversed_post",
        "capacitive_probe",
        "interdigital_inline",
    ):
        r = client.post(
            "/api/v1/em/calibration",
            json={
                "matrix": cm4.matrix.tolist(),
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "filter_kind": "coaxial_cavity",
                "cavity_width_mm": 24.0,
                "cross_coupling_style": style,
                "channel_mode": "open_channel" if style == "interdigital_inline" else "iris_septum",
                "iris_thickness_mm": 0.0 if style == "interdigital_inline" else 3.0,
            },
        )
        assert r.status_code == 200, f"{style} failed: {r.text}"
        data = r.json()["data"]
        cc = data["cross_coupling_k_curve"]
        assert cc is not None and len(cc["dims"]) >= 5 and len(cc["params"]) == len(cc["dims"])
        curves[style] = cc

    # Capacitive probe sweeps penetration p_probe (< cavW/2), distinct from w_iris range
    assert curves["capacitive_probe"]["name"] == "capacitive_probe_k"
    assert max(curves["capacitive_probe"]["dims"]) < 12.0
    # Reversed post (~1.28x) and coupling_screw_window (>1.10x) strictly exceed bare inductive_iris
    assert curves["reversed_post"]["params"][-1] > curves["inductive_iris"]["params"][-1] * 1.20
    assert curves["coupling_screw_window"]["params"][-1] > curves["inductive_iris"]["params"][-1] * 1.08
    # Open-channel interdigital sweeps post spacing s_ij (monotonically decreasing k(s_ij))
    assert curves["interdigital_inline"]["increasing"] is False


def test_legacy_hfss_11_13_discovery_exe_whitelist_and_matrixless_lpf(monkeypatch, tmp_path) -> None:
    """Verify legacy HFSS 11/13 discovery + exe whitelist security + matrix-free LPF /dimension/planar."""
    import pytest
    from bridge_em.aedt_discovery import (
        discover_aedt_installations,
        infer_legacy_hfss_major,
        is_legacy_hfss_exe,
        validate_aedt_exe_path,
    )

    # 1. Executable whitelist: allow ansysedt.exe & legacy hfss.exe; reject arbitrary executables
    fake_cmd = tmp_path / "cmd.exe"
    fake_cmd.write_bytes(b"")
    with pytest.raises(ValueError, match="非法可执行文件路径"):
        validate_aedt_exe_path(str(fake_cmd))

    hfss13_dir = tmp_path / "HFSS13.0"
    (hfss13_dir / "Win64").mkdir(parents=True)
    hfss13_exe = hfss13_dir / "Win64" / "hfss.exe"
    hfss13_exe.write_bytes(b"")

    hfss11_dir = tmp_path / "HFSS11"
    hfss11_dir.mkdir(parents=True)
    hfss11_exe = hfss11_dir / "hfss.exe"
    hfss11_exe.write_bytes(b"")

    assert validate_aedt_exe_path(str(hfss13_exe)) == hfss13_exe.resolve()
    assert is_legacy_hfss_exe(hfss13_exe) is True
    assert infer_legacy_hfss_major(hfss13_exe) == 13
    assert infer_legacy_hfss_major(hfss11_exe) == 11

    # 2. Legacy HFSS11 / HFSS13 discovery via env vars exposes .hfss, COM ProgID, and IronPython support flag
    monkeypatch.setenv("HFSS13_ROOT", str(hfss13_dir))
    monkeypatch.setenv("HFSS11_ROOT", str(hfss11_dir))
    installs = discover_aedt_installations()
    by_ver = {i["version"]: i for i in installs}
    assert "HFSS 13.0" in by_ver and by_ver["HFSS 13.0"]["is_legacy_hfss"] is True
    assert by_ver["HFSS 13.0"]["project_ext"] == ".hfss"
    assert by_ver["HFSS 13.0"]["com_prog_id"] == "AnsoftHfss.HfssScriptInterface"
    assert by_ver["HFSS 13.0"]["supports_ironpython"] is True
    assert "HFSS 11.0" in by_ver and by_ver["HFSS 11.0"]["supports_ironpython"] is False

    # 3. Matrix-free microstrip_stepped_lpf succeeds directly on /api/v1/dimension/planar
    r_lpf = client.post(
        "/api/v1/dimension/planar",
        json={
            "matrix": None,
            "order": 7,
            "filter_kind": "microstrip_stepped_lpf",
            "center_freq_mhz": 4000.0,
            "bandwidth_mhz": 800.0,
            "substrate_preset": "rogers_4350b",
            "height_mm": 0.254,
            "min_gap_mm": 0.08,
        },
    )
    assert r_lpf.status_code == 200, r_lpf.text
    d_lpf = r_lpf.json()["data"]
    assert d_lpf["order"] == 7 and len(d_lpf["stages"]) == 7
    assert all(float(st["width_mm"]) >= 0.08 - 1e-6 for st in d_lpf["stages"])

    # Non-LPF topology still cleanly rejects matrix=None with HTTP 422
    r_bad = client.post(
        "/api/v1/dimension/planar",
        json={
            "matrix": None,
            "order": 4,
            "filter_kind": "microstrip_hairpin",
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 800.0,
        },
    )
    assert r_bad.status_code == 422






