"""Wave 3 (P2-1 + P2-2) Comprehensive Tests:
  * P2-1a: Rectangular waveguide inductive-iris synthesis (WR-90/WR-28/WR-15) + watertight 3D CAD + HFSS script + API
  * P2-1b: Dielectric resonator (TE01δ) puck-in-cavity synthesis + watertight 3D CAD + API
  * P2-1c: Chebyshev N-pole bandstop/notch filter synthesis (exact passive finite-Q response) + API
  * P2-1d: 3-Port coaxial T-junction manifold diplexer 3D CAD + STEP/DXF + API
  * P2-2: Architectural decoupling verification (dxf_canvas, aedt_discovery re-exports & app.core zero-IO purity)
"""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.dr_bandstop_synth import synthesize_bandstop_notch_filter, synthesize_dr_filter
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.main import app
from bridge_em import aedt_discovery, dxf_canvas, dxf_export, solvers
from bridge_em.diplexer_3d import Diplexer3DParams, build_diplexer_manifold_model
from bridge_em.dr_3d import DielectricResonator3DParams, build_dr_cavity_model
from bridge_em.geometry_3d import export_dxf_string, export_step_string
from bridge_em.model_factory import build_model_from_payload
from bridge_em.waveguide_3d import (
    WaveguideIris3DParams,
    build_native_waveguide_hfss_script,
    build_waveguide_iris_model,
)


def test_p2_1a_rectangular_waveguide_iris_synth_3d_hfss_and_api() -> None:
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    # Verify auto-band selection across X-band (WR-90), Ka-band (WR-28), and V-band (WR-15)
    for f0, bw, exp_band in (
        (10000.0, 400.0, "WR-90"),
        (34000.0, 1200.0, "WR-28"),
        (60000.0, 2400.0, "WR-15"),
    ):
        res = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=f0, bandwidth_mhz=bw)
        assert res["band"] == exp_band
        assert len(res["iris_widths_mm"]) == 5
        assert len(res["cavity_lengths_mm"]) == 4
        # Symmetric Chebyshev inline -> symmetric iris apertures & cavity lengths
        assert abs(res["iris_widths_mm"][0] - res["iris_widths_mm"][-1]) < 1e-3
        assert abs(res["cavity_lengths_mm"][0] - res["cavity_lengths_mm"][-1]) < 1e-3
        assert res["estimated_unloaded_q"] > 1000.0

    # Build watertight 3D model, STEP, DXF & valid Python native HFSS script
    res_x = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=10000.0, bandwidth_mhz=400.0)
    wg_p = WaveguideIris3DParams(
        order=4,
        a_mm=res_x["a_mm"],
        b_mm=res_x["b_mm"],
        cavity_lengths_mm=tuple(res_x["cavity_lengths_mm"]),
        iris_widths_mm=tuple(res_x["iris_widths_mm"]),
        iris_thickness_mm=res_x["iris_thickness_mm"],
        wall_thickness_mm=res_x["wall_thickness_mm"],
        band_name=res_x["band"],
        flange_style=res_x["flange_style"],
    )
    mdl = build_waveguide_iris_model(wg_p)
    assert mdl.is_watertight
    assert any(p.category == "lid" and p.cutaway_hide for p in mdl.parts)
    step_txt = export_step_string(mdl, use_cadquery=False)
    dxf_txt = export_dxf_string(mdl, three_view=True)
    assert "ISO-10303-21;" in step_txt
    assert "AC1009" in dxf_txt

    hfss_py = build_native_waveguide_hfss_script(wg_p, center_freq_mhz=10000.0, bandwidth_mhz=400.0)
    ast.parse(hfss_py)
    assert "AssignWavePort" in hfss_py

    # REST API + model_factory dispatch + HTTP 422 guard on CQ cross-coupled matrix
    client = TestClient(app)
    r_ok = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={
            "order": 4,
            "center_freq_mhz": 34000.0,
            "bandwidth_mhz": 1000.0,
            "include_3d_mesh": True,
            "include_hfss_script": True,
            "export_fmt": "step",
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    d = r_ok.json()["data"]
    assert d["band"] == "WR-28" and d["mesh_3d"]["watertight"] is True
    assert "ISO-10303-21;" in d["export_content"]

    mdl_fac = build_model_from_payload({"filter_kind": "waveguide_iris", **res_x})
    assert mdl_fac.is_watertight

    # Even-order CQ cross-coupled matrix now builds a watertight H-plane U-folded waveguide assembly,
    # whereas non-facing/non-foldable cross topologies (e.g. Cul-de-Sac) still return HTTP 422.
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cq").matrix
    r_cq = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={
            "matrix": cm_cq.matrix.tolist(),
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 400.0,
            "include_3d_mesh": True,
        },
    )
    assert r_cq.status_code == 200, r_cq.text
    d_cq = r_cq.json()["data"]
    assert d_cq["layout"] == "u_folded"
    assert d_cq["mesh_3d"]["watertight"] is True

    cm_cds = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cul_de_sac"
    ).matrix
    r_bad = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={"matrix": cm_cds.matrix.tolist(), "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0},
    )
    assert r_bad.status_code == 422


def test_p2_1b_c_d_dr_bandstop_and_diplexer_3d_api() -> None:
    client = TestClient(app)

    # 1. Dielectric Resonator TE01δ (ZST & BMT) + watertight 3D + API
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    dr_res = synthesize_dr_filter(cm4, center_freq_mhz=3500.0, bandwidth_mhz=100.0, ceramic_preset="zst_36")
    assert 12.0 < dr_res["puck_diameter_mm"] < 26.0
    assert dr_res["estimated_unloaded_q"] > 4000.0
    assert dr_res["first_spurious_ghz"] > 4.2

    dr_mdl = build_dr_cavity_model(
        DielectricResonator3DParams(
            order=4,
            puck_diameter_mm=dr_res["puck_diameter_mm"],
            puck_height_mm=dr_res["puck_height_mm"],
            support_diameter_mm=dr_res["support_diameter_mm"],
            support_height_mm=dr_res["support_height_mm"],
            cavity_width_mm=dr_res["cavity_width_mm"],
            cavity_height_mm=dr_res["cavity_height_mm"],
            iris_widths_mm=tuple(dr_res["iris_widths_mm"]),
        )
    )
    assert dr_mdl.is_watertight
    assert build_model_from_payload({"filter_kind": "dielectric_resonator", **dr_res}).is_watertight

    r_dr = client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={
            "order": 4,
            "center_freq_mhz": 12000.0,
            "bandwidth_mhz": 240.0,
            "ceramic_preset": "bmt_24",
            "include_3d_mesh": True,
            "export_fmt": "dxf",
        },
    )
    assert r_dr.status_code == 200, r_dr.text
    assert r_dr.json()["data"]["mesh_3d"]["watertight"] is True
    assert "AC1009" in r_dr.json()["data"]["export_content"]

    # 2. Chebyshev Bandstop / Notch Filter: strict passivity & deep rejection notch
    bs = synthesize_bandstop_notch_filter(
        order=4,
        center_freq_mhz=2450.0,
        stopband_bw_mhz=80.0,
        passband_rl_db=20.0,
        unloaded_q=1500.0,
    )
    assert bs["notch_depth_db"] >= 45.0
    assert bs["outer_passband_il_db"] < 0.5
    assert max(bs["s11_db"]) <= 0.01
    assert max(bs["s21_db"]) <= 0.01

    r_bs = client.post(
        "/api/v1/synthesize/bandstop",
        json={"order": 3, "center_freq_mhz": 3500.0, "stopband_bw_mhz": 100.0, "unloaded_q": 2000.0},
    )
    assert r_bs.status_code == 200, r_bs.text
    assert r_bs.json()["data"]["notch_depth_db"] >= 35.0

    # 3. 3-Port Coaxial T-Junction Manifold Diplexer 3D CAD + STEP/DXF + API
    dip_mdl = build_diplexer_manifold_model(
        Diplexer3DParams(
            low_order=4,
            high_order=4,
            low_cavity_width_mm=22.0,
            high_cavity_width_mm=18.0,
            cavity_height_mm=30.0,
            low_rod_diameter_mm=6.2,
            high_rod_diameter_mm=5.2,
            low_rod_lengths_mm=(25.0,) * 4,
            high_rod_lengths_mm=(21.0,) * 4,
            low_iris_widths_mm=(9.0, 7.5, 9.0),
            high_iris_widths_mm=(7.5, 6.2, 7.5),
        )
    )
    assert dip_mdl.is_watertight
    assert dip_mdl.metadata["port_count"] == 3
    assert "ISO-10303-21;" in export_step_string(dip_mdl, use_cadquery=False)
    assert "AC1009" in export_dxf_string(dip_mdl, three_view=True)

    r_dip = client.post(
        "/api/v1/em/diplexer/3d-preview",
        json={"low_order": 4, "high_order": 4, "low_freq_mhz": 1840.0, "high_freq_mhz": 2140.0, "export_fmt": "mesh"},
    )
    assert r_dip.status_code == 200, r_dip.text
    assert r_dip.json()["data"]["watertight"] is True
    assert r_dip.json()["data"]["metadata"]["port_count"] == 3

    # Reject inverted diplexer channel frequencies cleanly with HTTP 422
    r_dip_bad = client.post(
        "/api/v1/em/diplexer/3d-preview",
        json={"low_order": 4, "high_order": 4, "low_freq_mhz": 2400.0, "high_freq_mhz": 1800.0},
    )
    assert r_dip_bad.status_code == 422


def test_p2_2_decoupled_modules_and_zero_io_core_purity() -> None:
    # Backwards-compatible re-export identity checks
    assert dxf_export._DxfCanvas is dxf_canvas._DxfCanvas
    assert dxf_export.serialize_r12_dxf is dxf_canvas.serialize_r12_dxf
    assert solvers.discover_aedt_installations is aedt_discovery.discover_aedt_installations
    assert solvers.detect_local_solvers is aedt_discovery.detect_local_solvers
    assert solvers.find_aedt_python is aedt_discovery.find_aedt_python

    # Verify all new backend/app/core modules stay 100% pure-math zero-IO (no services/bridge_em/fastapi/os/pathlib)
    forbidden = {"fastapi", "os", "pathlib", "io", "subprocess", "bridge_em", "skrf"}
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    for fname in ("waveguide_synth.py", "dr_bandstop_synth.py", "pcb_reliability.py", "dispersive_cme.py"):
        tree = ast.parse((core_dir / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{fname} illegally imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{fname} illegally imports from {node.module}"
                assert not node.module.startswith("app.services"), f"{fname} inverts layer via {node.module}"


def test_wave3_carbon_round1_regressions() -> None:
    """Lock in all Wave 3 Carbon Round 1 findings (P0-1..P0-4, P1-1..P1-3, P2-1..P2-2)."""
    client = TestClient(app)
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    # P0-1: Exact dimensionless Pozar Eq. (6.45) TE101 Q_u (WR-90 @ 10 GHz ~6929, NOT 95,418!)
    wg_10 = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=10000.0, bandwidth_mhz=400.0)
    assert 5000.0 <= wg_10["estimated_unloaded_q"] <= 9000.0
    wg_2 = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=2000.0, bandwidth_mhz=80.0)
    assert wg_2["estimated_unloaded_q"] < 25000.0

    # P0-2: 3-view DXF for waveguide_iris / dielectric_resonator / diplexer_manifold must NOT route to PCB exporter!
    for endpoint, body, must_have in (
        (
            "/api/v1/dimension/waveguide-iris",
            {"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0, "export_fmt": "dxf"},
            ("CAVITY_WALLS", "PORTS"),
        ),
        (
            "/api/v1/dimension/dielectric-resonator",
            {"order": 4, "center_freq_mhz": 3500.0, "bandwidth_mhz": 100.0, "export_fmt": "dxf"},
            ("CAVITY_WALLS", "RESONATORS", "PORTS"),
        ),
        (
            "/api/v1/em/diplexer/3d-preview",
            {"low_order": 4, "high_order": 3, "low_freq_mhz": 1840.0, "high_freq_mhz": 2140.0, "export_fmt": "dxf"},
            ("CAVITY_WALLS", "RESONATORS", "PORTS"),
        ),
    ):
        resp = client.post(endpoint, json=body)
        assert resp.status_code == 200, resp.text
        dxf_out = resp.json()["data"].get("export_content") or resp.json()["data"].get("content") or ""
        assert "AC1009" in dxf_out
        assert "IPC-6012" not in dxf_out
        for layer_tok in must_have:
            assert layer_tok in dxf_out, f"{endpoint} DXF missing {layer_tok}"

    # P0-3: Native Waveguide HFSS script uses DoRenorm=False, Setup1 : Sweep1, SetModelUnits, f_start > 1.03*fc10
    r_wg_low = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={
            "order": 4,
            "center_freq_mhz": 8500.0,
            "bandwidth_mhz": 900.0,
            "band_name": "WR-90",
            "include_hfss_script": True,
        },
    )
    assert r_wg_low.status_code == 200, r_wg_low.text
    wg_script = r_wg_low.json()["data"]["hfss_script"]
    ast.parse(wg_script)
    assert "SetModelUnits" in wg_script
    assert '"Setup1 : Sweep1"' in wg_script
    assert 'False, 50, "S"' in wg_script
    # WR-90 fc10 = 6.557 GHz -> 1.03 * fc10 = 6.754 GHz; f0 - 2*bw = 6.70 GHz must be clamped >= 6.754 GHz
    assert '"f_start_ghz": 6.75' in wg_script

    # P0-4: Bandstop narrowband Qu scaling (no max(1.0, qu*fbw) freeze!) & wideband 0.45*f0 succeeds cleanly
    bs_low_q = synthesize_bandstop_notch_filter(order=4, center_freq_mhz=10000.0, stopband_bw_mhz=5.0, unloaded_q=50.0)
    bs_hi_q = synthesize_bandstop_notch_filter(order=4, center_freq_mhz=10000.0, stopband_bw_mhz=5.0, unloaded_q=2000.0)
    assert bs_hi_q["notch_depth_db"] > bs_low_q["notch_depth_db"] + 15.0
    bs_wide = synthesize_bandstop_notch_filter(order=4, center_freq_mhz=5000.0, stopband_bw_mhz=2200.0, unloaded_q=1500.0)
    assert bs_wide["notch_depth_db"] > 40.0

    # P1-1: Diplexer 3D unequal orders -> unblocked stepped port faces + BW-sensitive irises + overlap rejection
    r_dip_n = client.post(
        "/api/v1/em/diplexer/3d-preview",
        json={"low_order": 5, "high_order": 3, "low_freq_mhz": 1840.0, "high_freq_mhz": 2140.0, "low_bw_mhz": 40.0, "high_bw_mhz": 80.0},
    )
    r_dip_w = client.post(
        "/api/v1/em/diplexer/3d-preview",
        json={"low_order": 5, "high_order": 3, "low_freq_mhz": 1840.0, "high_freq_mhz": 2140.0, "low_bw_mhz": 120.0, "high_bw_mhz": 80.0},
    )
    assert r_dip_n.status_code == 200 and r_dip_w.status_code == 200
    d_n, d_w = r_dip_n.json()["data"], r_dip_w.json()["data"]
    assert d_n["watertight"] is True
    assert d_n["metadata"]["port_faces_x_mm"]["port2"] > d_n["metadata"]["port_faces_x_mm"]["port3"]
    assert d_w["low_iris_widths_mm"][0] > d_n["low_iris_widths_mm"][0]

    r_dip_ov = client.post(
        "/api/v1/em/diplexer/3d-preview",
        json={"low_order": 4, "high_order": 4, "low_freq_mhz": 2000.0, "high_freq_mhz": 2050.0, "low_bw_mhz": 80.0, "high_bw_mhz": 80.0},
    )
    assert r_dip_ov.status_code == 422

    # P1-2: Transversal matrix rejected by BOTH waveguide and DR; excessive WG K > 0.95 rejected with 422
    cm_trans = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="transversal").matrix
    assert client.post(
        "/api/v1/dimension/waveguide-iris",
        json={"matrix": cm_trans.matrix.tolist(), "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0},
    ).status_code == 422
    assert client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={"matrix": cm_trans.matrix.tolist(), "center_freq_mhz": 3500.0, "bandwidth_mhz": 100.0},
    ).status_code == 422
    assert client.post(
        "/api/v1/dimension/waveguide-iris",
        json={"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 4200.0, "band_name": "WR-90"},
    ).status_code == 422

    # P1-3 & P2-1: 45 GHz alumina_98 DR builds watertight 3D mesh cleanly; zst_36 @ 15 GHz emits ceiling warning
    r_dr_45 = client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={"order": 4, "center_freq_mhz": 45000.0, "bandwidth_mhz": 1200.0, "ceramic_preset": "alumina_98", "include_3d_mesh": True},
    )
    assert r_dr_45.status_code == 200, r_dr_45.text
    assert r_dr_45.json()["data"]["mesh_3d"]["watertight"] is True
    r_dr_warn = client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={"order": 4, "center_freq_mhz": 15000.0, "bandwidth_mhz": 300.0, "ceramic_preset": "zst_36"},
    )
    assert r_dr_warn.status_code == 200
    assert len(r_dr_warn.json()["data"]["warnings"]) >= 1

    # P2-2: bridge_em.server /geometry/build & /geometry/export preserve all P2 family fields without coaxial overwrite!
    from bridge_em.server import app as bridge_app

    b_client = TestClient(bridge_app)
    wg15 = synthesize_waveguide_iris_filter(cm4, center_freq_mhz=60000.0, bandwidth_mhz=2400.0)
    rb_wg = b_client.post("/geometry/build", json={"filter_kind": "waveguide_iris", **wg15})
    assert rb_wg.status_code == 200, rb_wg.text
    assert rb_wg.json()["metadata"]["band_name"] == "WR-15"
    assert abs(rb_wg.json()["metadata"]["a_mm"] - 3.759) < 1e-3

    dr45 = synthesize_dr_filter(cm4, center_freq_mhz=45000.0, bandwidth_mhz=1200.0, ceramic_preset="alumina_98")
    rb_dr = b_client.post("/geometry/build", json={"filter_kind": "dielectric_resonator", **dr45})
    assert rb_dr.status_code == 200, rb_dr.text
    assert rb_dr.json()["watertight"] is True
    assert abs(rb_dr.json()["metadata"]["puck_diameter_mm"] - dr45["puck_diameter_mm"]) < 1e-3

    rb_dip = b_client.post(
        "/geometry/build",
        json={
            "filter_kind": "diplexer_manifold",
            "order": 8,
            "low_order": 5,
            "high_order": 3,
            "low_cavity_width_mm": 22.0,
            "high_cavity_width_mm": 18.0,
            "cavity_height_mm": 30.0,
            "low_rod_diameter_mm": 6.0,
            "high_rod_diameter_mm": 5.0,
            "low_rod_lengths_mm": [24.0] * 5,
            "high_rod_lengths_mm": [20.0] * 3,
            "low_iris_widths_mm": [9.0] * 4,
            "high_iris_widths_mm": [7.5] * 2,
        },
    )
    assert rb_dip.status_code == 200, rb_dip.text
    assert rb_dip.json()["metadata"]["low_order"] == 5
    assert rb_dip.json()["metadata"]["high_order"] == 3
    assert rb_dip.json()["watertight"] is True
