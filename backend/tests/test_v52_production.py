"""V5.2 Production Roadmap verification suite (CNC fillets, BOM, Tolerance Yield, Auto-ASM Resume/Report, CAT Pitch)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.analysis import run_cnc_tolerance_analysis
from app.core.cat_tuner import build_screw_map
from app.core.dimension import effective_square_cavity_bore_mm, metric_screw_pitch_mm
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.hfss_auto_asm import HfssAutoAsmManager
from app.services.touchstone import export_touchstone_s2p_string
from bridge_em.aedt_worker import _run_analyze
from bridge_em.bom_export import build_coaxial_machining_bom
from bridge_em.geometry_3d import CoaxialCavity3DParams, _floor_port_offset, build_coaxial_cavity_model
from bridge_em.solvers import build_universal_aedt_script, extract_native_coax_hfss_spec

client = TestClient(app)


def test_cnc_corner_fillets_3d_hfss_and_validation() -> None:
    """Square CNC end-mill corner fillets build cleanly in 3D CAD, native HFSS, and analytical bore."""
    p = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=6.6,
        rod_lengths_mm=(24.5, 24.5, 24.5, 24.5),
        iris_widths_mm=(16.0, 15.0, 16.0),
        cross_section="square",
        cavity_corner_radius_mm=2.5,
        cross_iris=((0, 3, 8.5),),
    )
    asm = build_coaxial_cavity_model(p)
    fillet_parts = [pt for pt in asm.parts if "_fillet_" in pt.id]
    assert len(fillet_parts) >= 8
    assert asm.metadata["cavity_corner_radius_mm"] == pytest.approx(2.5, abs=1e-4)

    spec = extract_native_coax_hfss_spec(p, half_symmetry=True)
    assert spec["cavity_corner_radius_mm"] == pytest.approx(2.5, abs=1e-4)
    # Iris overlap must clear the 2.5mm corner fillet (no ACIS cusp)
    for ir in spec["main_irises"]:
        if ir["orient"] == "x":
            assert float(ir["dx"]) >= float(ir["thickness"]) + 2.0 * 2.5
        else:
            assert float(ir["dy"]) >= 0.5 * float(ir["thickness"]) + 2.5

    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="",
        project_path="test.aedt",
        s2p_path="test.s2p",
        status_path="status.json",
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
        port_planes=[],
        native_coax_spec=spec,
    )
    assert "cav_rc = float(spec.get('cavity_corner_radius_mm', 0.0))" in script
    assert "'InterpTolerance:=', 0.5" in script
    assert "(_f_start > 0.0) and ((_f_stop / _f_start) <= 1.55)" in script

    # Square post interfering with large corner fillet must be rejected
    with pytest.raises(ValueError, match="interferes with cavity corner fillet"):
        CoaxialCavity3DParams(
            order=3,
            cavity_width_mm=20.0,
            cavity_height_mm=25.0,
            rod_diameter_mm=16.0,
            rod_lengths_mm=(20.0, 20.0, 20.0),
            iris_widths_mm=(10.0, 10.0),
            cross_section="square",
            post_cross_section="square",
            cavity_corner_radius_mm=8.0,
        )

    # Conformal equivalent bore decreases smoothly from 1.079*w (R=0) toward 1.0*w (R=w/2)
    b0 = effective_square_cavity_bore_mm(20.0, "square", 0.0)
    b_mid = effective_square_cavity_bore_mm(20.0, "square", 4.0)
    b_circ = effective_square_cavity_bore_mm(20.0, "circular", 4.0)
    assert b0 == pytest.approx(20.0 * 1.079, rel=1e-6)
    assert b_circ < b_mid < b0


def test_machining_bom_tap_drill_outer_bore_and_screwless_handling() -> None:
    """BOM reports ISO tap-drill diameter, outer wall feedthrough coords, and skips phantom screwless bores."""
    p = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=9.0,
        cavity_height_mm=9.5,
        rod_diameter_mm=2.5,
        rod_lengths_mm=(6.0, 6.0, 6.0, 6.0),
        iris_widths_mm=(5.8, 5.2, 5.8),
        iris_thickness_mm=1.2,
        wall_thickness_mm=1.2,
        tuning_screw_diameter_mm=1.6,
        tuning_screw_diameters_mm=(1.6, 1.6, 1.6, 1.6),
        iris_screw_diameter_mm=1.2,
        iris_screw_diameters_mm=(1.2, 1.2, 1.2),
        tuning_screw_depths_mm=(0.4, 0.4, 0.4, 0.4),
        iris_screw_depths_mm=(0.6, 0.0, 0.6),
        tap_heights_mm=(1.8, 1.8),
        port_heights_mm=(4.5, 4.5),
        cavity_corner_radius_mm=1.0,
        cross_iris=((0, 3, 3.0),),
    )
    bom = build_coaxial_machining_bom(p, center_freq_mhz=10000.0, bandwidth_mhz=400.0)
    assert bom["summary"]["topology"] == "u_folded"
    # M1.6x0.35 -> ISO tap drill Ø1.25 mm (NOT clearance OD 1.67 mm!)
    assert bom["cavities"][0]["tuning_screw_spec"] == "M1.6×0.35"
    assert bom["cavities"][0]["tap_drill_diameter_mm"] == pytest.approx(1.25, abs=1e-3)
    # Active M1.2x0.25 iris screw -> Ø0.95 mm tap drill; screwless center iris (0.0mm) has no phantom bore
    assert bom["irises"][0]["has_coupling_screw"] is True
    assert bom["irises"][0]["tap_drill_diameter_mm"] == pytest.approx(0.95, abs=1e-3)
    assert bom["irises"][1]["has_coupling_screw"] is False
    assert bom["irises"][1]["tap_drill_diameter_mm"] is None
    assert bom["irises"][1]["min_ligament_mm"] is None
    # Port outer-wall feedthrough bore Z must equal port_height (4.5 mm), distinct from internal tap (1.8 mm)
    assert bom["ports"][0]["bore_z_mm"] == pytest.approx(4.5, abs=1e-3)
    assert bom["ports"][0]["tap_height_z_mm"] == pytest.approx(1.8, abs=1e-3)
    assert "攻牙底孔" in bom["markdown"]
    assert "Port_Feedthrough_Bore" in bom["csv"]

    # Also verify REST endpoint works with matrix=None and preserves cavity_corner_radius_mm
    resp = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "coaxial_cavity",
            "order": 3,
            "cavity_width_mm": 20.0,
            "cavity_height_mm": 26.0,
            "rod_diameter_mm": 5.5,
            "rod_lengths_mm": [22.0, 22.0, 22.0],
            "iris_widths_mm": [11.0, 11.0],
            "cavity_corner_radius_mm": 1.5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["data"]["summary"]["cavity_corner_radius_mm"] == pytest.approx(1.5, abs=1e-3)


def test_cnc_tolerance_yield_geometry_tied_and_bidirectional_margin() -> None:
    """Physical CNC tolerance yield uses per-cavity/per-iris geometry and distinguishes up vs down shortfall."""
    syn = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    cm = syn.matrix
    res_ok = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        rod_lengths_mm=[24.0, 24.0, 24.0, 24.0],
        cavity_height_mm=28.0,
        tuning_screw_diameters_mm=[3.0, 3.0, 3.0, 3.0],
        tuning_screw_depths_mm=[1.0, 1.0, 1.0, 1.0],
        iris_widths_mm=[14.0, 13.0, 14.0],
        rod_tol_mm=0.02,
        iris_tol_mm=0.02,
        num_samples=80,
    )
    assert res_ok.tunable_margin_ok is True
    assert res_ok.per_cavity_margin[0]["screw_spec"] == "M3"
    assert res_ok.per_cavity_margin[0]["pitch_mm"] == pytest.approx(0.50)

    # High-frequency shorter rods produce much larger 3-sigma df for the same ±0.02mm tolerance
    res_hf = run_cnc_tolerance_analysis(
        cm,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        rod_lengths_mm=[6.0, 6.0, 6.0, 6.0],
        cavity_height_mm=9.5,
        tuning_screw_diameters_mm=[1.6, 1.6, 1.6, 1.6],
        tuning_screw_depths_mm=[0.05, 2.5, 0.5, 0.5],  # C1 too shallow (up fail), C2 too deep (down fail)
        iris_widths_mm=[5.8, 5.2, 5.8],
        rod_tol_mm=0.02,
        iris_tol_mm=0.02,
        num_samples=80,
    )
    assert res_hf.worst_3sigma_df_mhz > res_ok.worst_3sigma_df_mhz * 10.0
    assert res_hf.tunable_margin_ok is False
    assert res_hf.per_cavity_margin[0]["up_margin_ok"] is False
    assert res_hf.per_cavity_margin[1]["down_margin_ok"] is False
    assert "退钉余量" in res_hf.summary and "旋入余量" in res_hf.summary


def test_auto_asm_resume_and_offline_report(tmp_path: Path) -> None:
    """Auto-ASM manager supports path-safe report generation and warm-start resume from best_design."""
    mgr = HfssAutoAsmManager(exports_root=tmp_path)
    syn = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    jid = "hfss_asm_test_001"
    jdir = tmp_path / jid
    jdir.mkdir(parents=True)
    (jdir / "auto_asm_request.json").write_text(
        json.dumps(
            {
                "payload": {
                    "filter_kind": "coaxial_cavity",
                    "order": 4,
                    "cavity_width_mm": 24.0,
                    "cavity_height_mm": 28.0,
                    "rod_diameter_mm": 6.6,
                    "rod_lengths_mm": [24.0, 24.0, 24.0, 24.0],
                    "iris_widths_mm": [14.0, 13.0, 14.0],
                    "tap_heights_mm": [4.0, 4.0],
                    "tuning_screw_diameter_mm": 3.0,
                    "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
                },
                "target_matrix": syn.matrix.matrix.tolist(),
                "topology": "inline",
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "mode": "design_screwless",
                "target_rl_db": 20.0,
                "max_iterations": 4,
            }
        ),
        encoding="utf-8",
    )
    (jdir / "auto_asm_state.json").write_text(
        json.dumps(
            {
                "job_id": jid,
                "job_dir": str(jdir),
                "status": "stopped",
                "stage": "stopped",
                "mode": "design_screwless",
                "half_symmetry": True,
                "target_rl_db": 20.0,
                "max_iterations": 4,
                "iteration": 2,
                "converged": False,
                "best_iter": 1,
                "best_rl_db": 18.5,
                "best_err_norm": 0.08,
                "freq_mhz": [2300.0, 2400.0, 2500.0],
                "diagnostics_warnings": ["测试告警：探针逼近上限"],
                "best_design": {
                    "rod_lengths_mm": [24.3, 24.1, 24.1, 24.3],
                    "screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
                    "iris_widths_mm": [15.2, 13.8, 15.2],
                    "iris_screw_depths_mm": [0.0, 0.0, 0.0],
                    "tap_heights_mm": [4.8, 4.8],
                },
                "history": [
                    {
                        "iter": 1,
                        "asm_stage": 1,
                        "mesh_stage": "coarse",
                        "f_mid_mhz": 2401.0,
                        "bw3_mhz": 102.0,
                        "pb_rl_db": 18.5,
                        "pb_il_mid_db": 0.22,
                        "err_norm": 0.08,
                        "cme_rmse": 0.01,
                        "elapsed_s": 42.0,
                        "s11_db": [-1.0, -22.0, -1.0],
                        "s21_db": [-30.0, -0.22, -30.0],
                        "design": {"rod_lengths_mm": [24.3, 24.1, 24.1, 24.3]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    rep = mgr.build_report(jid)
    assert "<svg " in rep["html"]
    assert "测试告警" in rep["markdown"]
    assert rep["filename_html"] == f"{jid}_report.html"

    # Path traversal & "." must be rejected cleanly
    with pytest.raises(ValueError, match="非法"):
        mgr.get_job("../etc/passwd")
    with pytest.raises(ValueError, match="非法"):
        mgr.build_report("..\\evil")
    with pytest.raises(ValueError, match="非法"):
        mgr.get_job(".")
    with pytest.raises(ValueError, match="非法"):
        mgr.stop_job("../bad")


def test_auto_asm_resume_preserves_stage2_per_iris_screws(tmp_path: Path) -> None:
    """Resuming a Stage-2 Auto-ASM job preserves per-iris escalated coupling screws & iris_screw active_vars."""
    mgr = HfssAutoAsmManager(exports_root=tmp_path)
    syn = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    sim = simulate_coupling_matrix(syn.matrix, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=81)
    s2p_ok = export_touchstone_s2p_string(sim)

    jid = "hfss_asm_stage2_src"
    jdir = tmp_path / jid
    jdir.mkdir(parents=True)
    (jdir / "auto_asm_request.json").write_text(
        json.dumps(
            {
                "payload": {
                    "filter_kind": "coaxial_cavity",
                    "order": 4,
                    "cavity_width_mm": 24.0,
                    "cavity_height_mm": 28.0,
                    "rod_diameter_mm": 6.6,
                    "rod_lengths_mm": [24.0, 24.0, 24.0, 24.0],
                    "iris_widths_mm": [14.0, 13.0, 14.0],
                    "tap_heights_mm": [4.0, 4.0],
                    "tuning_screw_diameter_mm": 3.0,
                    "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
                },
                "target_matrix": syn.matrix.matrix.tolist(),
                "topology": "inline",
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "mode": "design_screwless",
                "target_rl_db": 20.0,
                "max_iterations": 2,
                "nominal_iris_screw_depth_mm": 0.0,
                "verify_full_model": False,
            }
        ),
        encoding="utf-8",
    )
    (jdir / "auto_asm_state.json").write_text(
        json.dumps(
            {
                "job_id": jid,
                "job_dir": str(jdir),
                "status": "stopped",
                "stage": "stopped",
                "mode": "design_screwless",
                "half_symmetry": True,
                "escalated_iris_indices": [0],
                "best_design": {
                    "rod_lengths_mm": [24.3, 24.1, 24.1, 24.3],
                    "screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
                    "iris_widths_mm": [22.4, 15.2, 22.4],
                    "iris_screw_depths_mm": [4.2, 0.0, 4.2],
                    "tap_heights_mm": [4.8, 4.8],
                },
            }
        ),
        encoding="utf-8",
    )

    seen_vars: list[dict[str, str]] = []

    class _MockWorker:
        def start(self) -> dict[str, object]:
            return {"ok": True}

        def init_project(self, **kwargs: object) -> dict[str, object]:
            return {"ok": True}

        def solve(self, *, variables: dict[str, str], s2p_out: str, **kwargs: object) -> dict[str, object]:
            seen_vars.append(dict(variables))
            Path(s2p_out).write_text(s2p_ok, encoding="utf-8")
            return {"ok": True, "elapsed_s": 0.1}

        def apply_vars(self, *, variables: dict[str, str]) -> dict[str, object]:
            return {"ok": True}

        def close(self) -> None:
            return None

    resumed = mgr.resume_job(jid, max_iterations=1, worker_factory=lambda _d: _MockWorker())
    assert "iris_screw_1_2" in resumed["active_vars"]
    assert "iris_w_2_3" in resumed["active_vars"]
    assert "iris_screw_2_3" not in resumed["active_vars"]

    # Wait briefly for 1-iteration mock job to finish cleanly
    for _ in range(40):
        st = mgr.get_job(resumed["job_id"])
        if st["status"] in ("completed", "failed", "stopped"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed"
    assert st["resumed_from"] == jid
    assert st["best_design"]["iris_screw_depths_mm"] == [4.2, 0.0, 4.2]
    assert seen_vars and "iris_screw_1_2" in seen_vars[0]


def test_bottom_floor_bom_matches_cad_offset_and_silent_aedt_error_fallback() -> None:
    """bottom_floor BOM bore X matches geometry_3d _floor_port_offset; silent severity-2 error triggers sweep fallback."""
    p = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=6.6,
        rod_lengths_mm=(24.5, 24.5, 24.5, 24.5),
        iris_widths_mm=(16.0, 15.0, 16.0),
        port_face="bottom_floor",
    )
    bom = build_coaxial_machining_bom(p, center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    spec = extract_native_coax_hfss_spec(p, half_symmetry=False)
    cx0 = float(spec["centers"][0][0])
    r_hole = max(float(spec["ports"][0]["r_diel"]), float(spec["ports"][0]["r_sleeve"]))
    expected_x = cx0 - _floor_port_offset(params=p, rod_len=24.5, teflon_r=r_hole, post_inverted=False)
    assert bom["ports"][0]["bore_x_mm"] == pytest.approx(expected_x, abs=0.002)
    # Also assert direct geometric parity against built 3D CAD Port 1 feedthrough solid
    cad_model = build_coaxial_cavity_model(p)
    p1_diel = next(pt for pt in cad_model.parts if pt.id == "port1_diel")
    xs = p1_diel.positions[0::3]
    p1_x_center = 0.5 * (min(xs) + max(xs))
    assert bom["ports"][0]["bore_x_mm"] == pytest.approx(p1_x_center, abs=0.002)

    # Silent severity-2 sweep error (Analyze returns None without raising) must trigger EditFrequencySweep fallback
    edited_calls: list[tuple[str, str, list[object]]] = []

    class _MockAnalysis:
        def EditFrequencySweep(self, setup: str, sweep: str, args: list[object]) -> None:
            edited_calls.append((setup, sweep, list(args)))

    class _MockDesktop:
        def __init__(self) -> None:
            self.msgs: list[str] = []

        def GetMessages(self, p_n: str, d_n: str, sev: int) -> list[str]:
            return list(self.msgs) if sev == 2 else []

    class _MockDesign:
        def __init__(self, desk: _MockDesktop) -> None:
            self._desk = desk
            self.calls = 0

        def GetName(self) -> str:
            return "TestDesign"

        def GetModule(self, name: str) -> _MockAnalysis:
            return _MockAnalysis()

        def Analyze(self, setup: str) -> None:
            self.calls += 1
            if self.calls == 1:
                self._desk.msgs.append("Fast sweep simulation failed on Sweep1")
            return None

    class _MockProj:
        def GetName(self) -> str:
            return "TestProj"

    desk = _MockDesktop()
    des = _MockDesign(desk)
    sw_cfg = {"f_start_ghz": 2.1, "f_stop_ghz": 2.7, "step_ghz": 0.005, "sweep_type": "Fast"}
    _run_analyze(des, "Setup1", oDesktop=desk, oProject=_MockProj(), sweep_cfg=sw_cfg)
    assert des.calls == 2
    assert len(edited_calls) == 1
    assert sw_cfg["sweep_type"] == "Interpolating"


def test_cat_metric_pitch_turns_and_mm_readout() -> None:
    """CAT session honors per-cavity M1.6 and per-window M1.2 thread pitches in guidance output."""
    assert metric_screw_pitch_mm(1.2) == ("M1.2", 0.25)
    assert metric_screw_pitch_mm(1.6) == ("M1.6", 0.35)
    assert metric_screw_pitch_mm(3.0) == ("M3", 0.50)

    syn = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    screws = build_screw_map(
        syn.matrix,
        bandwidth_mhz=400.0,
        tuning_screw_diameters_mm=[1.6, 1.6, 1.6, 1.6],
        iris_screw_diameters_mm=[1.2, 1.2, 1.2],
    )
    res_sc = [s for s in screws if s.kind == "resonator"]
    cpl_sc = [s for s in screws if s.kind == "coupling" and 1 <= s.row <= 4 and s.col == s.row + 1]
    assert all(s.screw_spec == "M1.6×0.35" and s.thread_pitch_mm == pytest.approx(0.35) for s in res_sc)
    assert all(s.screw_spec == "M1.2×0.25" and s.thread_pitch_mm == pytest.approx(0.25) for s in cpl_sc)

    resp = client.post(
        "/api/v1/cat/session/start",
        json={
            "matrix": syn.matrix.matrix.tolist(),
            "topology": "inline",
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 400.0,
            "tuning_screw_diameters_mm": [1.6, 1.6, 1.6, 1.6],
            "iris_screw_diameters_mm": [1.2, 1.2, 1.2],
        },
    )
    assert resp.status_code == 200
    g_list = resp.json()["data"]["guidance"]
    r1 = next(g for g in g_list if g["screw_id"] == "R1")
    m12 = next(g for g in g_list if g["screw_id"] == "M_R1_R2")
    assert r1["screw_spec"] == "M1.6×0.35"
    assert m12["screw_spec"] == "M1.2×0.25"
    assert r1["recommended_mm"] == pytest.approx(r1["recommended_turns"] * 0.35, abs=0.005)
    assert "M1.6×0.35" in r1["action_text"]
