"""Comprehensive V5 upgrade regression tests:
- 5-layer contract passthrough (schemas -> main -> em_bridge_client -> bridge_em.server -> geometry_3d/solvers)
- cross_probe_pens_mm vs cross_iris decoupling
- 50-ohm glass bead presets + custom HFSS Feedthrough_Diel material + port_h clamping
- Integral resonator tap arm + strict Boolean order
- Variable iris_thicknesses_mm + partial-height iris_heights_mm + tight 0.05mm half-symmetry
- Lease-safe tiered storage GC + transactional TaskStore per-kind cap
- Production Auto-ASM engine (polarity guard, screwless convergence, full-verify, stop/rollback, single-slot lock)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.hfss_auto_asm import (
    HfssAutoAsmManager,
    build_asm_variable_plan,
)
from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import _resolve_geometry_payload
from app.schemas import Geometry3DRequest
from app.services.task_store import TaskStore
from app.services.touchstone import export_raw_s2p_string
from bridge_em import server as bridge_server
from bridge_em import solvers as bridge_solvers
from bridge_em.geometry_3d import build_coaxial_cavity_model, export_step_string
from bridge_em.hfss_storage import (
    acquire_job_lease,
    inspect_hfss_storage,
    prune_hfss_jobs,
    release_job_lease,
    write_json_atomic,
)


def _make_n6_cq_matrix() -> CouplingMatrix:
    res = synthesize_coupling_matrix(
        order=6,
        return_loss_db=25.0,
        transmission_zeros=[-1.5j, 1.5j],
        topology="cq",
    )
    return res.matrix


def test_five_layer_contract_and_cross_pen_decoupling() -> None:
    cm = _make_n6_cq_matrix()
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        matrix=cm.matrix.tolist(),
        order=6,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        wall_thickness_mm=4.0,
        iris_thickness_mm=2.0,
        iris_thicknesses_mm=[1.6, 2.4, 2.8, 2.4, 1.6],
        iris_widths_mm=[15.0, 11.0, 12.2, 11.0, 15.0],
        iris_screw_depths_mm=[1.2, 1.8, 2.0, 1.8, 1.2],
        rod_diameter_mm=6.0,
        rod_lengths_mm=[17.3, 16.6, 16.8, 16.8, 16.6, 17.3],
        tuning_screw_depths_mm=[0.5] * 6,
        tap_heights_mm=(4.0, 4.0),
        port_heights_mm=(10.0, 10.0),
        cross_iris=[(1, 4, 6.81)],  # legacy width must NOT leak into pen!
        cross_probe_pens_mm=[(1, 4, 3.57)],
        cross_coupling_style="capacitive_probe",
        post_style="stepped_sir",
        post_cross_section="square",
        top_hat_diameter_mm=11.0,
        top_hat_thickness_mm=3.0,
        feedthrough_preset="bead_038",
        feedthrough_dielectric="corning_7070",
        feedthrough_er=4.1,
        feedthrough_tand=0.0006,
        feedthrough_pin_diameter_mm=0.38,
        feedthrough_diel_diameter_mm=2.05,
        feedthrough_sleeve_diameter_mm=2.50,
        feedthrough_pin_protrusion_mm=1.8,
        tap_connection_style="integral_arm",
        tap_arm_width_mm=2.2,
        tap_arm_thickness_mm=1.6,
    )
    payload = _resolve_geometry_payload(req)
    assert payload["wall_thickness_mm"] == 4.0
    assert payload["iris_thicknesses_mm"] == [1.6, 2.4, 2.8, 2.4, 1.6]
    assert payload["iris_screw_depths_mm"] == [1.2, 1.8, 2.0, 1.8, 1.2]
    assert payload["cross_probe_pens_mm"] == [[1, 4, 3.57]]
    assert payload["feedthrough_pin_diameter_mm"] == 0.38
    assert payload["feedthrough_diel_diameter_mm"] == 2.05
    assert payload["tap_connection_style"] == "integral_arm"

    bridge_req = bridge_server.GeometryBuildRequest.model_validate(payload)
    coax_params = bridge_server.build_coax_params_from_req(bridge_req)
    assert coax_params.wall_thickness_mm == 4.0
    assert coax_params.iris_thicknesses_mm == (1.6, 2.4, 2.8, 2.4, 1.6)
    assert coax_params.iris_screw_depths_mm == (1.2, 1.8, 2.0, 1.8, 1.2)
    assert coax_params.cross_probe_pens_mm == ((1, 4, 3.57),)

    spec = bridge_solvers.extract_native_coax_hfss_spec(coax_params, half_symmetry=True)
    assert spec["wall_thickness_mm"] == 4.0
    assert spec["iris_mid_thickness_mm"] == 2.8
    # V5.1 3-axis CNC: full-height coupling slot + per-iris coupling screws
    assert spec["main_irises"][0]["height"] == 20.0
    assert spec["main_irises"][0]["screw_depth"] == pytest.approx(1.2, abs=1e-3)
    assert spec["main_irises"][2]["screw_depth"] == pytest.approx(2.0, abs=1e-3)
    assert spec["cross_probes"][0]["pen"] == pytest.approx(3.57, abs=1e-3)
    assert spec["cross_probes"][0]["wall_t"] == pytest.approx(2.8, abs=1e-3)
    assert spec["ports"][0]["r_pin"] == pytest.approx(0.19, abs=1e-4)
    assert spec["ports"][0]["r_diel"] == pytest.approx(1.025, abs=1e-4)

    script = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=6,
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
    assert "Feedthrough_er" in script
    assert "iris_screw_%d_%d" in script
    assert "iris_h_%d_%d" not in script
    assert "TapArmRoot" in script
    assert "TapStrap" in script
    assert "strict=True" in script
    # P0 #1: HousingBlock must be hollowed by uncarved VacuumCavity BEFORE internal_tools carve VacuumCavity
    idx_housing = script.find("sub_parts('HousingBlock', housing_tools, keep=True, strict=True)")
    idx_vacuum = script.find("sub_parts('VacuumCavity', internal_tools, keep=True, strict=True)")
    assert idx_housing > 0 and idx_vacuum > idx_housing

    # Folded capacitive cross-coupling must build 3-axis CNC top-open U-slot + square PTFE block
    mdl_cq = build_coaxial_cavity_model(coax_params)
    assert mdl_cq.is_watertight
    part_ids_cq = {pt.id for pt in mdl_cq.parts}
    assert any(pid.endswith("_sill") for pid in part_ids_cq)
    assert any(pid.startswith("iris_coupling_screw_") for pid in part_ids_cq)
    assert not any(pid.endswith("_lintel") for pid in part_ids_cq)


def test_cross_iris_width_never_misinterpreted_as_probe_pen() -> None:
    cm = _make_n6_cq_matrix()
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        matrix=cm.matrix.tolist(),
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[17.0] * 6,
        iris_widths_mm=[12.0, 10.0, 10.5, 10.0, 12.0],
        tuning_screw_depths_mm=[0.5] * 6,
        cross_iris=[(1, 4, 6.81)],
        cross_probe_pens_mm=None,  # Old v4 project without explicit pen
        cross_coupling_style="capacitive_probe",
        post_style="stepped_sir",
        top_hat_diameter_mm=11.0,
    )
    payload = _resolve_geometry_payload(req)
    coax_params = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(payload)
    )
    spec = bridge_solvers.extract_native_coax_hfss_spec(coax_params, half_symmetry=True)
    # Safe penetration must be well below 6.81 mm (and clear of the 5.5 mm radius top-hat!)
    assert 0.8 <= spec["cross_probes"][0]["pen"] <= 3.9


def test_half_symmetry_tight_tolerance_and_folded_wall_alignment() -> None:
    cm = _make_n6_cq_matrix()
    base = dict(
        filter_kind="coaxial_cavity",
        matrix=cm.matrix.tolist(),
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[17.0] * 6,
        iris_widths_mm=[12.0, 10.0, 10.5, 10.0, 12.0],
        tuning_screw_depths_mm=[0.5] * 6,
        cross_iris=[(1, 4, 5.0)],
    )
    # Asymmetric per-iris coupling screws by 0.2 mm (> 0.05 mm tight tolerance) -> must reject half symmetry
    req_bad_sc = Geometry3DRequest(**base, iris_screw_depths_mm=[1.0, 1.5, 2.0, 1.5, 1.2])
    p_bad_sc = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_bad_sc))
    )
    ok_sc, reason_sc = bridge_solvers.check_coax_half_symmetry(p_bad_sc)
    assert not ok_sc and "螺钉" in reason_sc

    # Asymmetric folded X-column wall thicknesses -> must raise ValueError on build
    req_bad_t = Geometry3DRequest(**base, iris_thicknesses_mm=[1.6, 2.4, 2.8, 2.0, 1.6])
    with pytest.raises(ValueError):
        bridge_server.build_coax_params_from_req(
            bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_bad_t))
        )


def test_glass_bead_preserves_50ohm_ratio_under_port_height_clamping() -> None:
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=18.0,
        cavity_height_mm=14.0,
        rod_diameter_mm=5.0,
        rod_lengths_mm=[11.0] * 4,
        iris_widths_mm=[9.0, 8.0, 9.0],
        tuning_screw_depths_mm=[0.5] * 4,
        tap_heights_mm=(3.0, 3.0),
        port_heights_mm=(0.6, 0.6),  # Extremely close to floor!
        feedthrough_preset="bead_038",
        feedthrough_pin_diameter_mm=0.38,
        feedthrough_diel_diameter_mm=2.05,
        feedthrough_sleeve_diameter_mm=2.50,
    )
    coax_params = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req))
    )
    spec = bridge_solvers.extract_native_coax_hfss_spec(coax_params, half_symmetry=False)
    p1 = spec["ports"][0]
    # Exact 50-ohm bead ratio must NOT be shrunk; port Z is clamped up safely instead!
    assert p1["r_pin"] == pytest.approx(0.19, abs=1e-4)
    assert p1["r_diel"] == pytest.approx(1.025, abs=1e-4)
    assert p1["outer"][2] >= 1.25 + 0.35 - 1e-3


def test_geometry_3d_watertight_circular_and_square_with_lintel_and_integral_arm() -> None:
    # Partial-height iris_heights_mm (upper lintel) is retired in V5.1 and must be rejected explicitly
    with pytest.raises(ValueError, match="retired in V5.1"):
        req_partial = Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[15.5] * 4,
            iris_widths_mm=[12.0, 10.0, 12.0],
            iris_heights_mm=[14.0, 16.0, 14.0],
        )
        bridge_server.build_coax_params_from_req(
            bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_partial))
        )

    for cross_sec in ("square", "circular"):
        for port_face in ("side_wall", "end_wall", "bottom_floor"):
            req = Geometry3DRequest(
                filter_kind="coaxial_cavity",
                order=4,
                cavity_width_mm=20.0,
                cavity_height_mm=20.0,
                wall_thickness_mm=4.0,
                iris_thickness_mm=2.0,
                iris_thicknesses_mm=[1.8, 2.6, 1.8],
                iris_widths_mm=[12.0, 10.0, 12.0],
                iris_screw_depths_mm=[1.5, 2.0, 1.5],
                rod_diameter_mm=6.0,
                rod_lengths_mm=[15.5] * 4,
                tuning_screw_depths_mm=[0.5] * 4,
                tap_heights_mm=(4.5, 4.5),
                port_heights_mm=(10.0, 10.0),
                cross_section=cross_sec,
                port_face=port_face,
                tap_connection_style="integral_arm",
                feedthrough_preset="bead_038",
                feedthrough_pin_diameter_mm=0.38,
                feedthrough_diel_diameter_mm=2.05,
                feedthrough_sleeve_diameter_mm=2.50,
            )
            coax_params = bridge_server.build_coax_params_from_req(
                bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req))
            )
            model = build_coaxial_cavity_model(coax_params)
            assert model.is_watertight, f"Non-watertight for {cross_sec}/{port_face}"
            step_txt = export_step_string(model)
            assert "ISO-10303-21;" in step_txt and len(step_txt) > 2000

            # V5.1 Drilled Lid Verification: every lid section must clear every top tuning/coupling screw
            lid_parts = [p for p in model.parts if p.category == "lid"]
            assert len(lid_parts) >= 2, "Top lid must be drilled with screw through-bores"
            screw_cyls = [
                prim
                for p in model.parts
                if p.category == "tuning_screw"
                for prim in p.primitives
                if type(prim).__name__ == "CylinderPrimitive3D"
            ]
            assert len(screw_cyls) == 7  # 4 resonator screws + 3 per-iris coupling screws
            for lid_p in lid_parts:
                verts = lid_p.vertices
                for sc in screw_cyls:
                    sx, sy, _ = sc.center_start
                    dists = np.hypot(verts[:, 0] - sx, verts[:, 1] - sy)
                    assert float(dists.min()) >= sc.radius - 1e-4, (
                        f"Lid vertex intrudes into screw at ({sx},{sy}) r={sc.radius}: min_d={dists.min()}"
                    )


def test_hfss_storage_gc_respects_leases_and_locks(tmp_path: Path) -> None:
    root = tmp_path / "hfss_jobs"
    root.mkdir()

    def _mk_proj(name: str, age_offset_s: float, with_mesh: bool = True, lock_kind: str = "") -> Path:
        d = root / name
        d.mkdir()
        (d / "model.aedt").write_bytes(b"A" * 1024)
        (d / "result.s2p").write_text("# GHz S RI R 50\n2.4 0 0 1 0 1 0 0 0\n", encoding="utf-8")
        if with_mesh:
            rd = d / "model.aedtresults"
            rd.mkdir()
            (rd / "mesh.evtrs_0").write_bytes(b"M" * (2 * 1024 * 1024))  # 2 MB
        if lock_kind == "aedt_lock":
            (d / "model.aedt.lock").write_text("locked", encoding="utf-8")
        elif lock_kind == "lease":
            acquire_job_lease(d, name, kind="launch")
        t = time.time() - age_offset_s
        import os

        os.utime(d, (t, t))
        return d

    # 6 regular projects (newest -> oldest): p0..p5, with p5 having an active .aedt.lock
    _mk_proj("hfss_coaxial_n6_p0", 10)
    _mk_proj("hfss_coaxial_n6_p1", 20)
    _mk_proj("hfss_coaxial_n6_p2", 30)
    _mk_proj("hfss_coaxial_n6_p3", 40)  # should have mesh stripped, keep .aedt
    _mk_proj("hfss_coaxial_n6_p4", 50)  # should be deleted (beyond 3+1)
    _mk_proj("hfss_coaxial_n6_p5_open", 60, lock_kind="aedt_lock")  # MUST be skipped!
    _mk_proj("hfss_coaxial_n6_p6_leased", 70, lock_kind="lease")  # MUST be skipped!

    # 7 var dirs
    for k in range(7):
        vd = root / f"hfss_vars_v{k}"
        vd.mkdir()
        write_json_atomic(vd / "hfss_status.json", {"stage": "completed"})
        import os

        t = time.time() - (k + 1) * 10
        os.utime(vd, (t, t))

    info_before = inspect_hfss_storage(root)
    assert info_before["full_project_count"] == 7
    assert "hfss_coaxial_n6_p5_open" in info_before["locked_jobs"]
    assert "hfss_coaxial_n6_p6_leased" in info_before["locked_jobs"]

    res = prune_hfss_jobs(
        mode="policy",
        keep_full_projects=3,
        keep_geom_only_projects=1,
        keep_var_jobs=5,
        keep_asm_sessions=5,
        base_dir=root,
    )
    assert res["freed_mb"] >= 3.5
    assert (root / "hfss_coaxial_n6_p0" / "model.aedtresults").exists()
    assert (root / "hfss_coaxial_n6_p3" / "model.aedt").exists()
    assert not (root / "hfss_coaxial_n6_p3" / "model.aedtresults").exists()
    assert not (root / "hfss_coaxial_n6_p4").exists()
    assert (root / "hfss_coaxial_n6_p5_open" / "model.aedtresults").exists()
    assert (root / "hfss_coaxial_n6_p6_leased" / "model.aedtresults").exists()
    # Var dirs trimmed to 5
    remaining_vars = [p.name for p in root.iterdir() if p.name.startswith("hfss_vars_")]
    assert len(remaining_vars) == 5

    release_job_lease(root / "hfss_coaxial_n6_p6_leased")


def test_task_store_transactional_per_kind_cap(tmp_path: Path) -> None:
    store = TaskStore(db_path=tmp_path / "tasks.db")
    for i in range(10):
        store.save_result("cme_extract", {"idx": i}, task_id=f"cme_{i}", max_per_kind=4)
        time.sleep(0.002)
    for j in range(3):
        store.save_result("space_mapping", {"idx": j}, task_id=f"sm_{j}", max_per_kind=4)
    recent = store.list_recent(limit=50)
    cme_rows = [r for r in recent if r["kind"] == "cme_extract"]
    sm_rows = [r for r in recent if r["kind"] == "space_mapping"]
    assert len(cme_rows) == 4
    assert len(sm_rows) == 3
    assert {r["id"] for r in cme_rows} == {"cme_6", "cme_7", "cme_8", "cme_9"}


def test_auto_asm_polarity_guard_and_mock_screwless_convergence(tmp_path: Path) -> None:
    cm = _make_n6_cq_matrix()
    mgr = HfssAutoAsmManager(exports_root=tmp_path / "hfss_jobs")

    bad_payload = _resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            matrix=cm.matrix.tolist(),
            order=6,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[17.0] * 6,
            iris_widths_mm=[12.0, 10.0, 10.5, 10.0, 12.0],
            cross_iris=[(1, 4, 5.0)],
            cross_coupling_style="inductive_iris",
        )
    )
    # Must intercept negative M25 paired with inductive_iris BEFORE launching AEDT
    with pytest.raises(ValueError, match="起飞前预检拦截"):
        mgr.start_job(
            payload=bad_payload,
            target_matrix=cm.matrix,
            topology="cq",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            worker_factory=lambda _d: None,  # type: ignore[arg-type]
        )

    # Synthetic linear-physics Mock Worker proving Scaled-LM + Broyden convergence + full verify
    good_payload = _resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            matrix=cm.matrix.tolist(),
            order=6,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[17.30, 16.70, 16.85, 16.85, 16.70, 17.30],
            iris_widths_mm=[14.5, 11.4, 12.6, 11.4, 14.5],
            tap_heights_mm=(4.2, 4.2),
            cross_iris=[(1, 4, 5.0)],
            cross_probe_pens_mm=[(1, 4, 3.2)],
            cross_coupling_style="capacitive_probe",
        )
    )
    # True solution slightly offset from initial guess
    x_true = {
        "rod_L1": 17.35,
        "rod_L2": 16.65,
        "rod_L3": 16.81,
        "tap_h_in": 4.02,
        "iris_w_1_2": 15.05,
        "iris_w_2_3": 11.04,
        "iris_w_3_4": 12.22,
        "cross_pen_2_5": 3.57,
    }
    sens = {
        "rod_L1": 5.0,
        "rod_L2": 5.0,
        "rod_L3": 5.0,
        "tap_h_in": 0.22,
        "iris_w_1_2": 0.14,
        "iris_w_2_3": 0.14,
        "iris_w_3_4": 0.14,
        "cross_pen_2_5": -0.12,
    }

    class _MockWorker:
        def __init__(self) -> None:
            self.applied_final: dict[str, str] | None = None
            self.verified_full = False

        def start(self) -> dict[str, Any]:
            return {"ok": True}

        def init_project(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def _synth_s2p(self, variables: dict[str, str], out_path: str) -> None:
            M = cm.matrix.copy()
            def _v(k: str) -> float:
                return float(str(variables[k]).replace("mm", ""))
            for idx, k in enumerate(("rod_L1", "rod_L2", "rod_L3")):
                dm = sens[k] * (_v(k) - x_true[k])
                M[idx + 1, idx + 1] += dm
                M[6 - idx, 6 - idx] += dm
            dtap = sens["tap_h_in"] * (_v("tap_h_in") - x_true["tap_h_in"])
            M[0, 1] += dtap
            M[1, 0] += dtap
            M[6, 7] += dtap
            M[7, 6] += dtap
            for idx, k in enumerate(("iris_w_1_2", "iris_w_2_3", "iris_w_3_4")):
                dm = sens[k] * (_v(k) - x_true[k])
                M[idx + 1, idx + 2] += dm
                M[idx + 2, idx + 1] += dm
                if idx < 2:
                    M[5 - idx, 6 - idx] += dm
                    M[6 - idx, 5 - idx] += dm
            dcp = sens["cross_pen_2_5"] * (_v("cross_pen_2_5") - x_true["cross_pen_2_5"])
            M[2, 5] += dcp
            M[5, 2] += dcp
            sim = simulate_coupling_matrix(
                CouplingMatrix.from_array(M, "cq"),
                center_freq_mhz=2400.0,
                bandwidth_mhz=100.0,
                num_points=161,
                span_factor=4.0,
                unloaded_q=4000.0,
            )
            txt = export_raw_s2p_string(sim.freq_mhz, sim.s11, sim.s21, sim.s22, name="mock")
            Path(out_path).write_text(txt, encoding="utf-8")

        def solve(self, *, variables: dict[str, str], s2p_out: str, **kwargs: Any) -> dict[str, Any]:
            self._synth_s2p(variables, s2p_out)
            return {"ok": True, "elapsed_s": 0.1}

        def apply_vars(self, *, variables: dict[str, str]) -> dict[str, Any]:
            self.applied_final = dict(variables)
            return {"ok": True}

        def verify_full(self, *, s2p_out: str, **kwargs: Any) -> dict[str, Any]:
            self.verified_full = True
            assert self.applied_final is not None
            self._synth_s2p(self.applied_final, s2p_out)
            return {"ok": True, "elapsed_s": 0.1}

        def close(self) -> None:
            pass

    mock_w = _MockWorker()
    started = mgr.start_job(
        payload=good_payload,
        target_matrix=cm.matrix,
        topology="cq",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        mode="design_screwless",
        target_rl_db=22.0,
        max_iterations=5,
        half_symmetry=True,
        coarse_to_fine=True,
        verify_full_model=True,
        worker_factory=lambda _d: mock_w,
    )
    job_id = started["job_id"]
    deadline = time.time() + 30.0
    state: dict[str, Any] = {}
    while time.time() < deadline:
        state = mgr.get_job(job_id)
        if state["status"] in ("completed", "failed", "stopped"):
            break
        time.sleep(0.05)

    assert state["status"] == "completed", state
    assert state["best_err_norm"] is not None and state["best_err_norm"] < 0.05
    assert state["best_rl_db"] is not None and state["best_rl_db"] >= 20.0
    assert mock_w.verified_full is True
    assert state["full_verify_result"] is not None
    assert state["full_verify_result"]["pb_rl_db"] >= 20.0
    assert state["best_design"]["screw_depths_mm"] == [0.5] * 6
    # P2 #1: live chart + iteration table canonical fields populated
    assert len(state["freq_mhz"]) > 10
    assert len(state["history"]) >= 1
    h0 = state["history"][0]
    assert h0["iteration"] == 0
    assert h0["passband_rl_db"] == h0["pb_rl_db"]
    assert h0["parameter_error_norm"] == h0["err_norm"]
    assert len(h0["s11_db"]) == len(state["freq_mhz"])
    assert len(h0["s21_db"]) == len(state["freq_mhz"])


def test_astra_audit_regressions_feedthrough_halfsym_overlap_and_worker(tmp_path: Path) -> None:
    import math
    import threading
    from bridge_em import aedt_worker

    # 1. P1 #2: Explicit None feedthrough_diel_diameter_mm must preserve exact 50-ohm auto-solve
    req_null = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[15.0] * 4,
        iris_widths_mm=[10.0, 9.0, 10.0],
        feedthrough_preset="custom",
        feedthrough_er=4.1,
        feedthrough_pin_diameter_mm=1.0,
        feedthrough_diel_diameter_mm=None,
        feedthrough_sleeve_diameter_mm=None,
    )
    payload_null = _resolve_geometry_payload(req_null)
    assert payload_null["feedthrough_diel_diameter_mm"] is None
    params_null = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(payload_null)
    )
    spec_null = bridge_solvers.extract_native_coax_hfss_spec(params_null, half_symmetry=False)
    expected_r_diel = 0.5 * math.exp(50.0 * math.sqrt(4.1) / 60.0)
    assert spec_null["ports"][0]["r_pin"] == pytest.approx(0.5, abs=1e-4)
    assert spec_null["ports"][0]["r_diel"] == pytest.approx(expected_r_diel, abs=1e-2)

    # 2. P1 #1: Inline N=4 slightly mismatched iris thicknesses within 0.05mm tolerance stay <= X=0
    req_inl = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[15.0] * 4,
        iris_widths_mm=[10.0, 9.0, 10.0],
        iris_thicknesses_mm=[2.0, 3.0, 2.04],
    )
    p_inl = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_inl))
    )
    ok_sym, _ = bridge_solvers.check_coax_half_symmetry(p_inl, symmetry_mode="even_odd")
    assert ok_sym
    spec_inl = bridge_solvers.extract_native_coax_hfss_spec(p_inl, half_symmetry=True, symmetry_mode="even_odd")
    for ir in spec_inl["main_irises"]:
        assert float(ir["x0"]) + float(ir["dx"]) <= 1e-4
    # Default auto mode on inline end_wall routes to Y=0 longitudinal Perfect-H (single 2-port solve)
    spec_inl_long = bridge_solvers.extract_native_coax_hfss_spec(p_inl, half_symmetry=True)
    assert spec_inl_long["symmetry_mode"] == "longitudinal_h"
    assert spec_inl_long["symmetry_plane"] == "ZX"
    assert len(spec_inl_long["ports"]) == 2

    # 3. P1 #4 & P1 #6: Non-overlapping integral tap arm parts AND conformal finite-width
    #    solid connection to circular posts across side_wall / end_wall / bottom_floor
    def _aabb(part: Any) -> tuple[float, float, float, float, float, float]:
        bmin, bmax = part.bounds_mm
        return (bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])

    def _overlap_vol(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
        oz = max(0.0, min(a[5], b[5]) - max(a[4], b[4]))
        return ox * oy * oz

    for face in ("side_wall", "end_wall", "bottom_floor"):
        req_arm = Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[15.5] * 4,
            iris_widths_mm=[10.0, 9.0, 10.0],
            tap_heights_mm=(4.5, 4.5),
            port_heights_mm=(10.0, 10.0),
            port_face=face,
            post_cross_section="circular",
            tap_connection_style="integral_arm",
        )
        p_arm = bridge_server.build_coax_params_from_req(
            bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_arm))
        )
        mdl = build_coaxial_cavity_model(p_arm)
        assert mdl.is_watertight, f"Conformal tap arm not watertight on {face}"
        by_id = {pt.id: pt for pt in mdl.parts}
        root_ids = [pid for pid in by_id if pid.endswith("_tap_arm_root")]
        assert len(root_ids) == 2, f"Expected 2 tap_arm_root parts on {face}, got {list(by_id)}"
        for rid in root_ids:
            pref = rid[: -len("_tap_arm_root")]
            root_part = by_id[rid]
            # Circular post root must use ArcRootArmPrimitive3D (exact analytic cylindrical saddle
            # in STEP + exact segments=20 coincident face in preview mesh)
            prim0 = root_part.primitives[0]
            assert type(prim0).__name__ == "ArcRootArmPrimitive3D"
            pts_xy = prim0.mesh_points_xy()
            # Every inner vertex of the preview mesh must lie on or outside the resonator 20-gon
            # boundary (coincident with the 20-gon chord faces, zero gap and zero overlap)
            r_post = prim0.r_post
            r_inscribed = r_post * math.cos(math.pi / prim0.post_segments)
            for px, py in pts_xy[2:]:
                rad = math.hypot(px - prim0.cx, py - prim0.cy)
                assert r_inscribed - 1e-6 <= rad <= r_post + 1e-6
            # V5.1 Z-Shaped Suspended Rigid Tap Bracket must stay suspended above cavity floor (z_min > 0.2)
            assert prim0.z_min > 0.2, f"Z-tap bracket should be suspended above floor on {face}: z_min={prim0.z_min}"
            root = _aabb(root_part)
            pin = _aabb(by_id[f"{pref}_pin"])
            assert _overlap_vol(root, pin) < 1e-6, f"root/pin overlap on {face} ({pref})"
            riser_id = f"{pref}_tap_arm_riser"
            pad_id = f"{pref}_tap_arm_pad"
            if riser_id in by_id and pad_id in by_id:
                riser = _aabb(by_id[riser_id])
                pad = _aabb(by_id[pad_id])
                assert _overlap_vol(root, riser) < 1e-6, f"root/riser overlap on {face} ({pref})"
                assert _overlap_vol(riser, pad) < 1e-6, f"riser/pad overlap on {face} ({pref})"
                assert _overlap_vol(riser, pin) < 1e-6, f"riser/pin overlap on {face} ({pref})"
                assert _overlap_vol(pad, pin) < 1e-6, f"pad/pin overlap on {face} ({pref})"
            strap_id = f"{pref}_tap_solder_strap"
            if strap_id in by_id:
                strap = _aabb(by_id[strap_id])
                assert _overlap_vol(root, strap) < 1e-6, f"root/strap overlap on {face} ({pref})"
                assert _overlap_vol(strap, pin) < 1e-6, f"strap/pin overlap on {face} ({pref})"
            # Verify explicit default tap_wall_clearance_mm = 1.2 mm metadata
            assert abs(float(mdl.metadata["tap_wall_clearance_mm"]) - 1.2) < 1e-6
        # Exported STEP must contain an analytic CYLINDRICAL_SURFACE for the tap_arm_root saddle
        step_arm = export_step_string(mdl)
        assert "tap_arm_root" in step_arm
        assert "CYLINDRICAL_SURFACE" in step_arm

    # 4. P0 #2, P0 #3, P1 #3: worker frequency grid, empty/failing GetVariables, & desktop ownership
    ev = tmp_path / "e.s1p"
    od = tmp_path / "o.s1p"
    ev.write_text("# GHz S RI R 50\n2.400 0.1 0.0\n2.410 0.2 0.0\n", encoding="utf-8")
    od.write_text("# GHz S RI R 50\n2.400 0.1 0.0\n2.415 0.2 0.0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="frequency mismatch"):
        aedt_worker._combine_even_odd_s1p_to_s2p(str(ev), str(od), str(tmp_path / "out.s2p"))

    class _FakeDesign:
        def __init__(self, vars_list: list[str] | None = None, fail: bool = False) -> None:
            self._vars = vars_list if vars_list is not None else ["rod_L1", "tap_h_in"]
            self._fail = fail

        def GetVariables(self) -> list[str]:
            if self._fail:
                raise RuntimeError("COM failure")
            return list(self._vars)

        def ChangeProperty(self, _args: Any) -> None:
            pass

    with pytest.raises(RuntimeError, match="missing required variable"):
        aedt_worker._set_design_vars(_FakeDesign(), {"rod_L1": "15mm", "cross_pen_1_3": "2mm"})
    with pytest.raises(RuntimeError, match="missing required variable"):
        aedt_worker._set_design_vars(_FakeDesign(vars_list=[]), {"rod_L1": "15mm"})
    with pytest.raises(RuntimeError, match="Failed to query HFSS design variables"):
        aedt_worker._set_design_vars(_FakeDesign(fail=True), {"rod_L1": "15mm"})

    class _FakeDesktop:
        def __init__(self, pid: int, projects: list[str]) -> None:
            self._pid = pid
            self._projects = projects

        def GetProcessID(self) -> int:
            return self._pid

        def GetProjectList(self) -> list[str]:
            return list(self._projects)

    # Pre-existing PID, failed PID scan (None), or open user project must NEVER be treated as worker-owned
    assert aedt_worker._verify_desktop_ownership(_FakeDesktop(300, []), None) == (False, None)
    assert aedt_worker._verify_desktop_ownership(_FakeDesktop(100, []), {100, 200}) == (False, None)
    assert aedt_worker._verify_desktop_ownership(_FakeDesktop(300, ["UserProj"]), {100}) == (False, None)
    assert aedt_worker._verify_desktop_ownership(_FakeDesktop(300, []), {100}) == (True, 300)

    # _list_aedt_pids() must fail closed (return None) on subprocess error OR malformed ansysedt.exe row
    from unittest.mock import patch

    with patch.object(aedt_worker.os, "name", "nt"):
        with patch.object(aedt_worker.subprocess, "check_output", side_effect=OSError("tasklist failed")):
            assert aedt_worker._list_aedt_pids() is None
        with patch.object(
            aedt_worker.subprocess,
            "check_output",
            return_value='"ansysedt.exe","not_a_pid","Console","1","100 K"\n',
        ):
            assert aedt_worker._list_aedt_pids() is None
        with patch.object(
            aedt_worker.subprocess,
            "check_output",
            return_value='"ansysedt.exe","14884","Console","1","100 K"\n',
        ):
            assert aedt_worker._list_aedt_pids() == {14884}

    # 4b. Reversed cross-probe pair (4, 1) must canonicalize to ci=1, cj=4 -> cross_pen_2_5
    cm6 = _make_n6_cq_matrix()
    req_rev = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        matrix=cm6.matrix.tolist(),
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[17.0] * 6,
        iris_widths_mm=[12.0, 10.0, 10.5, 10.0, 12.0],
        cross_iris=[(4, 1, 5.0)],
        cross_probe_pens_mm=[(4, 1, 3.1)],
        cross_coupling_style="capacitive_probe",
    )
    p_rev = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_rev))
    )
    spec_rev = bridge_solvers.extract_native_coax_hfss_spec(p_rev, half_symmetry=True)
    assert spec_rev["cross_probes"][0]["ci"] == 1
    assert spec_rev["cross_probes"][0]["cj"] == 4
    assert spec_rev["cross_probes"][0]["tag"] == "Cross_2_5"

    # 4c. Auto-ASM worker script must NOT delete .job_lease.json when __WORKER_PROJECT__ is set,
    #     and is_job_dir_locked must catch active state/status even if stage is non-matching
    from bridge_em.hfss_storage import is_job_dir_locked

    scr_rev = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=6,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="",
        project_path="t.aedt",
        s2p_path="t.s2p",
        status_path="s.json",
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
        port_planes=[],
        native_coax_spec=spec_rev,
    )
    assert "if globals().get('__WORKER_PROJECT__') is None:" in scr_rev
    st_dir = tmp_path / "state_lock_test"
    st_dir.mkdir()
    write_json_atomic(st_dir / "hfss_status.json", {"stage": "iter_2", "state": "running"})
    assert is_job_dir_locked(st_dir) is True

    # 4d. V5.1 screw_tune Auto-ASM plan must jointly include resonator screws AND per-iris coupling screws
    screw_plan = build_asm_variable_plan(
        order=6,
        cavity_w=20.0,
        cavity_h=20.0,
        rod_d=6.0,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[16.5] * 6,
        screw_depths=[0.8] * 6,
        iris_widths=[12.0, 10.0, 10.5, 10.0, 12.0],
        iris_screw_depths=[1.0, 1.2, 1.5, 1.2, 1.0],
        tap_heights=(4.5, 4.5),
        cross_pairs=[(1, 4)],
        cross_style="capacitive_probe",
        cross_widths={(1, 4): 5.0},
        cross_pens={(1, 4): 3.0},
        mode="screw_tune",
        half_symmetry=True,
    )
    screw_var_names = [v.name for v in screw_plan]
    assert screw_var_names == [
        "screw_depth_1",
        "screw_depth_2",
        "screw_depth_3",
        "iris_screw_1_2",
        "iris_screw_2_3",
        "iris_screw_3_4",
    ]

    # 5. P1 #3 & P0 #3: non-facing cross pair does NOT emit nonexistent cross_pen_1_4,
    #    and HfssAutoAsmManager rejects concurrent start + post-shutdown start atomically
    res_n5 = synthesize_coupling_matrix(order=5, return_loss_db=20.0, topology="inline")
    cm5 = res_n5.matrix
    # Inject a non-facing skip-3 cross pair (0, 3) on odd-order inline layout -> HFSS emits no cross_probes
    mat5 = cm5.matrix.copy()
    mat5[1, 4] = mat5[4, 1] = -0.05
    p_nonfacing = _resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            matrix=mat5.tolist(),
            order=5,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[15.0] * 5,
            iris_widths_mm=[10.0, 9.0, 9.0, 10.0],
            cross_iris=[(0, 3, 4.0)],
            cross_coupling_style="capacitive_probe",
        )
    )
    gate = threading.Event()
    started_evt = threading.Event()

    class _BlockingWorker:
        def start(self) -> dict[str, Any]:
            started_evt.set()
            gate.wait(timeout=5.0)
            return {"ok": True}

        def init_project(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("stop-test")

        def solve(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def apply_vars(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def verify_full(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def close(self) -> None:
            gate.set()

    mgr2 = HfssAutoAsmManager(exports_root=tmp_path / "asm_race")
    try:
        info = mgr2.start_job(
            payload=p_nonfacing,
            target_matrix=mat5,
            topology="custom",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            half_symmetry=False,
            worker_factory=lambda _d: _BlockingWorker(),
        )
        assert "cross_pen_1_4" not in info["active_vars"]
        started_evt.wait(timeout=3.0)
        with pytest.raises(ValueError, match="正在占用 HFSS COM 引擎"):
            mgr2.start_job(
                payload=p_nonfacing,
                target_matrix=mat5,
                topology="custom",
                center_freq_mhz=2400.0,
                bandwidth_mhz=100.0,
                half_symmetry=False,
                worker_factory=lambda _d: _BlockingWorker(),
            )
    finally:
        mgr2.shutdown_all()
    with pytest.raises(ValueError, match="后端正在关闭"):
        mgr2.start_job(
            payload=p_nonfacing,
            target_matrix=mat5,
            topology="custom",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            half_symmetry=False,
            worker_factory=lambda _d: _BlockingWorker(),
        )


def test_v51_separate_housing_and_resonator_materials(tmp_path: Path) -> None:
    """Verify separate housing_material and resonator_material end-to-end across physics, 3D CAD, and HFSS."""
    from app.core.dimension import dimension_coaxial_cavity, simulate_single_resonator_unit
    from app.core.matrix import CouplingMatrix

    # 1. Analytical Q_u physics: Al housing + Ag post must lie strictly between all-Al and all-Ag
    sim_al = simulate_single_resonator_unit(
        "coaxial",
        material="aluminum",
        resonator_material="aluminum",
    )
    sim_mix = simulate_single_resonator_unit(
        "coaxial",
        material="aluminum",
        resonator_material="silver",
    )
    sim_ag = simulate_single_resonator_unit(
        "coaxial",
        material="silver",
        resonator_material="silver",
    )
    assert sim_al.unloaded_q < sim_mix.unloaded_q < sim_ag.unloaded_q
    # Default None resonator_material must match housing material identically
    sim_al_default = simulate_single_resonator_unit("coaxial", material="aluminum")
    assert sim_al_default.unloaded_q == pytest.approx(sim_al.unloaded_q, rel=1e-9)

    # Also verify dimension_coaxial_cavity mixed-material Q_u
    mat4 = np.zeros((6, 6), dtype=np.float64)
    mat4[0, 1] = mat4[1, 0] = 1.0
    mat4[4, 5] = mat4[5, 4] = 1.0
    for i in range(1, 4):
        mat4[i, i + 1] = mat4[i + 1, i] = 0.8
    cm4 = CouplingMatrix.from_array(mat4, "inline")
    c_al = dimension_coaxial_cavity(cm4, material="aluminum", resonator_material="aluminum")
    c_mix = dimension_coaxial_cavity(cm4, material="aluminum", resonator_material="silver")
    c_ag = dimension_coaxial_cavity(cm4, material="silver", resonator_material="silver")
    assert c_al.unloaded_q < c_mix.unloaded_q < c_ag.unloaded_q
    assert c_mix.material == "aluminum"
    assert c_mix.resonator_material == "silver"

    # 2. 5-layer CAD & 3D model palette separation
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[15.0] * 4,
        iris_widths_mm=[10.0, 9.0, 10.0],
        housing_material="aluminum",
        resonator_material="copper",
    )
    payload = _resolve_geometry_payload(req)
    assert payload["housing_material"] == "aluminum"
    assert payload["resonator_material"] == "copper"
    params = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(payload)
    )
    assert params.housing_material == "aluminum"
    assert params.resonator_material == "copper"

    mdl = build_coaxial_cavity_model(params)
    assert mdl.metadata["housing_material"] == "aluminum"
    assert mdl.metadata["resonator_material"] == "copper"
    housing_parts = [p for p in mdl.parts if p.category == "housing"]
    post_parts = [p for p in mdl.parts if p.id.startswith("resonator_") or p.id.endswith("_tap_arm_root")]
    assert housing_parts and all(p.material == "cnc_aluminum_6061" for p in housing_parts)
    assert post_parts and all(p.material == "ofhc_copper" for p in post_parts)

    # 3. Native HFSS spec + universal AEDT script + pyAEDT script separation
    spec = bridge_solvers.extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert spec["housing_material"] == "aluminum"
    assert spec["resonator_material"] == "copper"

    step_dummy = tmp_path / "mix.step"
    step_dummy.write_text("ISO-10303-21;END-ISO-10303-21;", encoding="utf-8")
    script = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path=str(step_dummy),
        project_path=str(tmp_path / "mix.aedt"),
        s2p_path=str(tmp_path / "mix.s2p"),
        status_path=str(tmp_path / "status.json"),
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(80.0, 28.0, 28.0),
        port_planes=[],
        housing_material="aluminum",
        resonator_material="copper",
        study_type="driven_modal",
        native_coax_spec=spec,
    )
    assert '"metal": "aluminum"' in script
    assert '"resonator_metal": "copper"' in script
    assert "res_metal = CFG.get('resonator_metal') or metal" in script

    pyaedt_src = bridge_solvers.build_pyaedt_hfss_script(
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        design_dict={"order": 4, "housing_material": "aluminum", "resonator_material": "silver"},
    )
    assert 'METAL_MATERIAL = "aluminum"' in pyaedt_src
    assert 'RESONATOR_MATERIAL = "silver"' in pyaedt_src

    # 4. FastAPI TestClient verification for BOTH /api/v1/dimension/coaxial and /api/v1/dimension/unit-sim
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    r_al = client.post("/api/v1/dimension/unit-sim", json={"kind": "coaxial", "material": "aluminum", "resonator_material": "aluminum"})
    r_mix = client.post("/api/v1/dimension/unit-sim", json={"kind": "coaxial", "material": "aluminum", "resonator_material": "silver"})
    r_ag = client.post("/api/v1/dimension/unit-sim", json={"kind": "coaxial", "material": "silver", "resonator_material": "silver"})
    assert r_al.status_code == 200 and r_mix.status_code == 200 and r_ag.status_code == 200
    assert r_al.json()["data"]["unloaded_q"] < r_mix.json()["data"]["unloaded_q"] < r_ag.json()["data"]["unloaded_q"]

    c_res = client.post(
        "/api/v1/dimension/coaxial",
        json={"matrix": mat4.tolist(), "material": "aluminum", "resonator_material": "silver"},
    )
    assert c_res.status_code == 200
    assert c_res.json()["data"]["material"] == "aluminum"
    assert c_res.json()["data"]["resonator_material"] == "silver"
    assert c_res.json()["data"]["unloaded_q"] == pytest.approx(c_mix.unloaded_q, rel=1e-6)


def test_v51_folded_drilled_lid_and_cross_probe_cad_hfss_parity() -> None:
    """Verify folded 2D drilled lid bores AND exact CAD/HFSS parity & hole alignment for U-slot PTFE block."""
    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=6,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        wall_thickness_mm=4.0,
        iris_thickness_mm=2.5,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[15.0] * 6,
        iris_widths_mm=[10.0, 9.0, 8.5, 9.0, 10.0],
        iris_screw_depths_mm=[1.5, 1.2, 2.0, 1.2, 1.5],
        tuning_screw_depths_mm=[0.5] * 6,
        cross_iris=[(1, 4, 4.5)],
        cross_coupling_style="capacitive_probe",
        cross_probe_pens_mm=[(1, 4, 3.0)],
    )
    payload = _resolve_geometry_payload(req)
    params = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(payload)
    )
    mdl = build_coaxial_cavity_model(params)
    assert mdl.is_watertight

    # 1. Folded 2D BSP drilled top lid must clear ALL 6 resonator screws + ALL 5 coupling screws
    lid_parts = [p for p in mdl.parts if p.category == "lid"]
    assert len(lid_parts) >= 22  # 11 screws * 2 semi-panel sections each
    screw_cyls = [
        prim
        for p in mdl.parts
        if p.category == "tuning_screw"
        for prim in p.primitives
        if type(prim).__name__ == "CylinderPrimitive3D"
    ]
    assert len(screw_cyls) == 11
    for lid_p in lid_parts:
        verts = lid_p.vertices
        for sc in screw_cyls:
            sx, sy, _ = sc.center_start
            dists = np.hypot(verts[:, 0] - sx, verts[:, 1] - sy)
            assert float(dists.min()) >= sc.radius - 1e-4

    # 2. Exact CAD vs HFSS parity AND hole-to-probe (X, Z) alignment for Drop-In PTFE U-Slot Block
    spec = bridge_solvers.extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert len(spec["cross_probes"]) == 1
    cp_hfss = spec["cross_probes"][0]

    probe_parts = [p for p in mdl.parts if p.id.startswith("cross_probe_")]
    bush_parts = [p for p in mdl.parts if p.id.startswith("cross_bushing_")]
    assert len(probe_parts) == 1 and len(bush_parts) == 2
    probe_prim = probe_parts[0].primitives[0]
    px_cad, _, pz_cad = probe_prim.center_start
    r_probe_cad = probe_prim.radius

    assert px_cad == pytest.approx(cp_hfss["cx"], abs=1e-3)
    assert pz_cad == pytest.approx(cp_hfss["cz"], abs=1e-3)
    assert r_probe_cad == pytest.approx(cp_hfss["r_probe"], abs=1e-3)

    all_bush_verts = np.vstack([bp.vertices for bp in bush_parts])
    # PTFE block X span == [cx - r_bush, cx + r_bush], Z span == [z_slot_bot, cavity_height]
    assert float(all_bush_verts[:, 0].min()) == pytest.approx(cp_hfss["cx"] - cp_hfss["r_bush"], abs=1e-3)
    assert float(all_bush_verts[:, 0].max()) == pytest.approx(cp_hfss["cx"] + cp_hfss["r_bush"], abs=1e-3)
    z_slot_bot = max(0.5, float(cp_hfss["cz"]) - float(cp_hfss["r_bush"]))
    assert float(all_bush_verts[:, 2].min()) == pytest.approx(z_slot_bot, abs=1e-3)
    assert float(all_bush_verts[:, 2].max()) == pytest.approx(20.0, abs=1e-3)

    # Every PTFE block vertex must stay strictly outside the probe cylinder centered at (X=cx, Z=cz)
    radial_dists = np.hypot(all_bush_verts[:, 0] - px_cad, all_bush_verts[:, 2] - pz_cad)
    assert float(radial_dists.min()) >= r_probe_cad - 1e-4
    # And inner bore vertices must form a ring right around r_probe_cad (confirming aligned hole, NOT swapped!)
    bore_mask = radial_dists < (r_probe_cad * 1.15)
    assert int(bore_mask.sum()) >= 16
    bore_pts = all_bush_verts[bore_mask]
    assert float(bore_pts[:, 0].mean()) == pytest.approx(px_cad, abs=0.05)
    assert float(bore_pts[:, 2].mean()) == pytest.approx(pz_cad, abs=0.05)


def test_z_tap_bracket_hfss_all_wall_orientations_and_qe_clearance() -> None:
    """Regression for Astra P1/P2 findings:
    1. HFSS Z-bracket builds strictly positive interior boxes for X+, X-, Y+, Y- and short-cavity fallback.
    2. geometry_3d records both requested and effective clamped tap_wall_clearance_mm.
    3. /api/v1/dimension/tap-qe-sweep accepts and reflects tap_wall_clearance_mm.
    """
    from app.core.dimension import calibrate_coaxial_tap_qe
    from bridge_em.geometry_3d import CoaxialCavity3DParams

    # 1. Verify HFSS native specs & script generation cover X-, X+, Y-, Y+
    configs = [
        # inline end_wall -> Port1 is -X, Port2 is +X
        ("end_wall", (), 22.0, 6.0, 1.4),
        # folded side_wall -> Port1 is +Y, Port2 is -Y
        ("side_wall", ((0, 3, 5.0),), 22.0, 6.0, 1.4),
        # tight/short cavity -> exercises single-piece fallback & effective g_wall clamping
        ("side_wall", (), 11.0, 6.2, 4.5),
    ]
    seen_axis_signs: set[tuple[str, float]] = set()
    for port_face, cross_iris, cav_w, rod_d, req_gap in configs:
        p = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=cav_w,
            cavity_height_mm=20.0,
            rod_diameter_mm=rod_d,
            rod_lengths_mm=(15.0, 15.0, 15.0, 15.0),
            iris_widths_mm=(9.0, 8.0, 9.0),
            cross_iris=cross_iris,
            tap_heights_mm=(5.0, 5.0),
            port_heights_mm=(10.5, 10.5),
            port_face=port_face,
            tap_connection_style="integral_arm",
            tap_wall_clearance_mm=req_gap,
        )
        mdl = build_coaxial_cavity_model(p)
        assert mdl.is_watertight
        eff_gap = float(mdl.metadata["tap_wall_clearance_effective_mm"])
        assert 0.5 <= eff_gap <= req_gap + 1e-6

        spec = bridge_solvers.extract_native_coax_hfss_spec(p, half_symmetry=False)
        for port in spec["ports"]:
            ax = str(port["axis"])
            sg = float(port["sign"])
            seen_axis_signs.add((ax, sg))
            ax_i = {"X": 0, "Y": 1, "Z": 2}[ax]
            u_post = float(port["post"][ax_i])
            u_wall = float(port["inner"][ax_i])
            half_cav = abs(u_wall - u_post)
            assert sg * (u_wall - u_post) > 0.0
            g_w = float(port["g_wall_mm"])
            assert 0.5 <= g_w < half_cav - float(port["rod_r"]) + 1e-6
            # Simulate exact HFSS _mk_arm_seg interval math to verify boxes stay strictly inside cavity
            span = max(0.45, half_cav - g_w)
            u_end = u_post + sg * span
            lo_bound, hi_bound = min(u_post, u_wall), max(u_post, u_wall)
            assert lo_bound - 1e-6 <= u_end <= hi_bound + 1e-6
            assert abs(u_wall - u_end) == pytest.approx(g_w, abs=1e-3)

    assert {("X", -1.0), ("X", 1.0), ("Y", -1.0), ("Y", 1.0)}.issubset(seen_axis_signs)

    # 2. Verify generated HFSS worker script compiles cleanly & includes positive-span helper + manifold pin seat
    script_src = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=(-20.0, -20.0, -4.0),
        bbox_max_mm=(20.0, 20.0, 24.0),
        port_planes=[],
        native_coax_spec=spec,
    )
    compile(script_src, "<hfss_worker>", "exec")
    assert "def _mk_arm_seg(" in script_src
    assert "0.65 * r_pin" in script_src
    assert "elif coplanar_p or avail_span_p < (1.0 if is_mmw_p else 0.90):" in script_src

    # 3. Verify Qe sweep reflects tap_wall_clearance_mm
    sw_close = calibrate_coaxial_tap_qe(
        tap_style="direct_tap",
        port_face="side_wall",
        center_freq_mhz=2400.0,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.68,
        rod_length_mm=24.98,
        cavity_height_mm=28.0,
        port_height_in_mm=14.0,
        port_height_out_mm=14.0,
        tap_connection_style="integral_arm",
        tap_wall_clearance_mm=0.8,
        target_qe_in=24.0,
        target_qe_out=24.0,
    )
    sw_wide = calibrate_coaxial_tap_qe(
        tap_style="direct_tap",
        port_face="side_wall",
        center_freq_mhz=2400.0,
        outer_diameter_mm=24.0,
        inner_diameter_mm=6.68,
        rod_length_mm=24.98,
        cavity_height_mm=28.0,
        port_height_in_mm=14.0,
        port_height_out_mm=14.0,
        tap_connection_style="integral_arm",
        tap_wall_clearance_mm=3.0,
        target_qe_in=24.0,
        target_qe_out=24.0,
    )
    assert sw_close.recommended_in != sw_wide.recommended_in

    # 4. Verify top_hat_disk high-tap effective clearance metadata matches actual geometry gap (Astra P2)
    p_hat = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=22.0,
        rod_diameter_mm=5.0,
        rod_lengths_mm=(16.0, 16.0, 16.0, 16.0),
        post_style="top_hat_disk",
        top_hat_diameter_mm=14.0,
        top_hat_thickness_mm=4.0,
        iris_widths_mm=(8.0, 7.0, 8.0),
        tap_heights_mm=(14.5, 14.5),
        port_heights_mm=(14.5, 14.5),
        port_face="side_wall",
        tap_connection_style="integral_arm",
        tap_wall_clearance_mm=5.0,
    )
    mdl_hat = build_coaxial_cavity_model(p_hat)
    # At z=14.5 on top-hat (r_target=7.0, R=10.0), max_safe_g_wall = 10 - 7 - 0.55 = 2.45 (NOT 10 - 2.5 - 0.55 = 6.95)
    assert float(mdl_hat.metadata["tap_wall_clearance_effective_mm"]) == pytest.approx(2.45, abs=1e-3)


def test_v51_cnc_inductive_loop_watertight_zero_overlap_and_hfss_all_orientations() -> None:
    """Verify V5.1 machined floor/lid-grounded CNC inductive loop bracket + straight glass-bead pin:
    1. Watertight 3D/STEP assembly across side_wall, end_wall, bottom_floor (normal & inverted posts).
    2. Strict zero solid overlap between loop_bracket_post, loop_bracket_pad, and straight pin.
    3. Exact tap_wall_clearance_mm anti-short gap on wall mounts.
    4. Compilable & runtime-executable HFSS native script across X+, X-, Y+, Y-, Z, and half-symmetry.
    """

    def _aabb(part: Any) -> tuple[float, float, float, float, float, float]:
        bmin, bmax = part.bounds_mm
        return (bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2])

    def _overlap_vol(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        ox = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
        oy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
        oz = max(0.0, min(a[5], b[5]) - max(a[4], b[4]))
        return ox * oy * oz

    class _MockBoundary:
        def __init__(self) -> None:
            self.imp_mult: list[float] = []
            self.sym_calls: list[list[Any]] = []

        def AssignWavePort(self, _args: Any) -> None:
            pass

        def AssignPerfectH(self, _args: Any) -> None:
            pass

        def AssignPerfectE(self, _args: Any) -> None:
            pass

        def AssignSymmetry(self, args: Any) -> None:
            self.sym_calls.append(list(args))

        def ChangeImpedanceMult(self, mult: float) -> None:
            self.imp_mult.append(float(mult))

    class _MockDefMgr:
        def DoesMaterialExist(self, _name: str) -> bool:
            return False

        def AddMaterial(self, _args: Any) -> None:
            pass

    class _MockProject:
        def GetDefinitionManager(self) -> _MockDefMgr:
            return _MockDefMgr()

    class _MockDesign:
        def ChangeProperty(self, _args: Any) -> None:
            pass

        def SetVariableValue(self, _k: str, _v: str) -> None:
            pass

        def GetModule(self, _name: str) -> _MockBoundary:
            return _MockBoundary()

        def GetParent(self) -> _MockProject:
            return _MockProject()

    class _MockEditor:
        def __init__(self) -> None:
            self.boxes: dict[str, tuple[Any, ...]] = {}
            self.cyls: dict[str, tuple[Any, ...]] = {}
            self.ops: list[tuple[str, Any, Any]] = []

        def CreateBox(self, box_params: list[Any], attrs: list[Any]) -> None:
            name = str(attrs[attrs.index("Name:=") + 1])
            xp = box_params[box_params.index("XPosition:=") + 1]
            yp = box_params[box_params.index("YPosition:=") + 1]
            zp = box_params[box_params.index("ZPosition:=") + 1]
            xs = box_params[box_params.index("XSize:=") + 1]
            ys = box_params[box_params.index("YSize:=") + 1]
            zs = box_params[box_params.index("ZSize:=") + 1]
            self.boxes[name] = (xp, yp, zp, xs, ys, zs)

        def CreateCylinder(self, cyl_params: list[Any], attrs: list[Any]) -> None:
            name = str(attrs[attrs.index("Name:=") + 1])
            self.cyls[name] = tuple(cyl_params)

        def CreateCircle(self, _params: list[Any], _attrs: list[Any]) -> None:
            pass

        def Unite(self, sel: list[Any], _params: list[Any]) -> None:
            names = str(sel[sel.index("Selections:=") + 1]).split(",")
            self.ops.append(("Unite", names[0], names[1:]))

        def Subtract(self, sel: list[Any], _params: list[Any]) -> None:
            blank = str(sel[sel.index("Blank Parts:=") + 1])
            tools = str(sel[sel.index("Tool Parts:=") + 1]).split(",")
            self.ops.append(("Subtract", blank, tools))

        def Split(self, _sel: list[Any], _params: list[Any]) -> None:
            pass

        def Rotate(self, _sel: list[Any], _params: list[Any]) -> None:
            pass

        def Translate(self, _sel: list[Any], _params: list[Any]) -> None:
            pass

        def GetFaceIDs(self, _obj: str) -> list[int]:
            return [1]

        def GetFaceCenter(self, _fid: int) -> list[str]:
            return ["0mm", "0mm", "5mm"]

        def FitAll(self) -> None:
            pass

    seen_axis_signs: set[tuple[str, float]] = set()
    cases = [
        # (port_face, cross_iris, cross_style, g_wall, cross_sec)
        ("side_wall", (), "capacitive_probe", 1.45, "square"),
        ("end_wall", (), "capacitive_probe", 1.85, "circular"),
        ("side_wall", ((0, 3, 5.0),), "capacitive_probe", 1.55, "square"),
        ("side_wall", ((0, 3, 5.0),), "reversed_post", 1.35, "square"),
        ("bottom_floor", (), "capacitive_probe", 1.20, "square"),
    ]

    for port_face, cross_iris, cross_style, req_g_wall, cross_sec in cases:
        req = Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            cavity_width_mm=22.0,
            cavity_height_mm=20.0,
            wall_thickness_mm=4.0,
            iris_thickness_mm=2.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[15.5] * 4,
            iris_widths_mm=[10.5, 9.2, 10.5],
            tuning_screw_depths_mm=[0.5] * 4,
            tap_style="inductive_loop",
            port_face=port_face,
            cross_section=cross_sec,
            loop_area_mm2=24.0,
            tap_heights_mm=(5.0, 5.0),
            port_heights_mm=(8.5, 8.5),
            tap_arm_width_mm=2.0,
            tap_arm_thickness_mm=1.6,
            tap_wall_clearance_mm=req_g_wall,
            feedthrough_preset="bead_038",
            feedthrough_pin_diameter_mm=0.38,
            feedthrough_diel_diameter_mm=2.05,
            feedthrough_sleeve_diameter_mm=2.50,
            feedthrough_pin_protrusion_mm=2.4,
            cross_iris=list(cross_iris),
            cross_coupling_style=cross_style,
        )
        payload = _resolve_geometry_payload(req)
        coax_params = bridge_server.build_coax_params_from_req(
            bridge_server.GeometryBuildRequest.model_validate(payload)
        )
        mdl = build_coaxial_cavity_model(coax_params)
        assert mdl.is_watertight, f"Non-watertight CNC inductive loop for {port_face}/{cross_style}"
        by_id = {pt.id: pt for pt in mdl.parts}
        assert not any(pid.endswith("_loop") for pid in by_id), "Legacy bent wire _loop must not be emitted"

        centers_xy = mdl.metadata["cavity_centers_xy_mm"]
        inv_set = set(mdl.metadata["inverted_posts"])
        R = 0.5 * coax_params.cavity_width_mm

        for p_idx, cav_idx in ((1, 0), (2, 3)):
            pref = f"port{p_idx}"
            post_part = by_id[f"{pref}_loop_bracket_post"]
            pad_part = by_id[f"{pref}_loop_bracket_pad"]
            pin_part = by_id[f"{pref}_pin"]
            assert post_part.category == "housing"
            assert pad_part.category == "housing"

            b_post = _aabb(post_part)
            b_pad = _aabb(pad_part)
            b_pin = _aabb(pin_part)
            assert _overlap_vol(b_post, b_pad) < 1e-6, f"post/pad overlap on {port_face} {pref}"
            assert _overlap_vol(b_post, b_pin) < 1e-6, f"post/pin overlap on {port_face} {pref}"
            assert _overlap_vol(b_pad, b_pin) < 1e-6, f"pad/pin overlap on {port_face} {pref}"

            if cav_idx in inv_set and port_face != "bottom_floor":
                assert b_post[5] == pytest.approx(20.0, abs=1e-4)
            else:
                assert b_post[4] == pytest.approx(0.0, abs=1e-4)

            if port_face != "bottom_floor":
                cx_c, cy_c = centers_xy[cav_idx]
                if port_face == "end_wall" and not cross_iris:
                    pad_outer_u = max(abs(b_pad[0] - cx_c), abs(b_pad[1] - cx_c))
                else:
                    pad_outer_u = max(abs(b_pad[2] - cy_c), abs(b_pad[3] - cy_c))
                assert (R - pad_outer_u) == pytest.approx(req_g_wall, abs=1e-3)

        if port_face != "bottom_floor":
            assert float(mdl.metadata["tap_wall_clearance_effective_mm"]) == pytest.approx(
                req_g_wall, abs=1e-3
            )

        step_str = export_step_string(mdl)
        assert "loop_bracket_post" in step_str and "loop_bracket_pad" in step_str

        for half_sym in (False, True):
            if half_sym:
                ok_sym, _ = bridge_solvers.check_coax_half_symmetry(coax_params)
                if not ok_sym:
                    continue
            spec = bridge_solvers.extract_native_coax_hfss_spec(coax_params, half_symmetry=half_sym)
            for p_dict in spec["ports"]:
                seen_axis_signs.add((str(p_dict["axis"]), float(p_dict["sign"])))
            script_src = bridge_solvers.build_universal_aedt_script(
                filter_kind="coaxial_cavity",
                order=4,
                center_freq_mhz=2400.0,
                bandwidth_mhz=100.0,
                step_path="dummy.step",
                project_path="dummy.aedt",
                s2p_path="dummy.s2p",
                status_path="dummy.json",
                bbox_min_mm=(-40.0, -30.0, -4.0),
                bbox_max_mm=(40.0, 30.0, 24.0),
                port_planes=[],
                native_coax_spec=spec,
            )
            compiled = compile(script_src, "<hfss_cnc_loop>", "exec")
            assert "_LoopBracket" in script_src and "_LoopPad" in script_src

            # Execute build_native_coax against mock HFSS editor to prove valid positive geometry & boolean order
            idx_def = script_src.index("def define_local_vars(")
            idx_end = script_src.index("def build_from_step(")
            helper_src = (
                "import math\n"
                "CFG = {'metal': 'silver', 'resonator_metal': 'silver', 'solution': 'DrivenModal'}\n"
                "def mm(v):\n"
                "    return ('%.4fmm' % v) if isinstance(v, (int, float)) else str(v)\n"
                "def write_status(st, msg):\n"
                "    pass\n"
                + script_src[idx_def:idx_end]
            )
            ns: dict[str, Any] = {}
            exec(compile(helper_src, "<hfss_cnc_loop_exec>", "exec"), ns)
            ed = _MockEditor()
            des_mock = _MockDesign()
            run_sym_mode = (
                "longitudinal_h"
                if spec.get("symmetry_mode") == "longitudinal_h"
                else ("even_h" if half_sym else None)
            )
            created = ns["build_native_coax"](
                ed,
                des_mock,
                spec,
                run_sym_mode,
                _MockProject(),
            )
            expected_ports = 2 if (not half_sym or spec.get("symmetry_mode") == "longitudinal_h") else 1
            assert len(created) == expected_ports
            assert "Port1_LoopBracket" in ed.boxes and "Port1_LoopPad" in ed.boxes
            # Verify HousingBlock is hollowed BEFORE LoopBracket is united into HousingBlock
            idx_sub_housing = next(
                i for i, op in enumerate(ed.ops) if op[0] == "Subtract" and op[1] == "HousingBlock"
            )
            idx_sub_vac = next(
                i
                for i, op in enumerate(ed.ops)
                if op[0] == "Subtract" and op[1] == "VacuumCavity" and "Port1_LoopBracket" in op[2]
            )
            idx_unite_housing = next(
                i
                for i, op in enumerate(ed.ops)
                if op[0] == "Unite" and op[1] == "HousingBlock" and "Port1_LoopBracket" in op[2]
            )
            assert idx_sub_housing < idx_sub_vac < idx_unite_housing
            assert any(
                op[0] == "Subtract" and op[1] == "Port1_Feed" and "Port1_LoopBracket" in op[2]
                for op in ed.ops
            )
            assert compiled is not None

    assert {("X", -1.0), ("X", 1.0), ("Y", -1.0), ("Y", 1.0), ("Z", -1.0)}.issubset(seen_axis_signs)

    # 3. Capacitive probe at exact tap_heights_mm=(8.0, 8.0) on stepped_sir honors literal z=8.0 (no magic 0.82 jump)
    from bridge_em.geometry_3d import CoaxialCavity3DParams

    p_cap8 = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=22.0,
        cavity_height_mm=24.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=(20.0, 20.0, 20.0, 20.0),
        post_style="stepped_sir",
        top_hat_diameter_mm=10.5,
        top_hat_thickness_mm=4.0,
        iris_widths_mm=(9.0, 8.0, 9.0),
        tap_style="capacitive_probe",
        tap_heights_mm=(8.0, 8.0),
        port_heights_mm=(12.0, 12.0),
        probe_gap_mm=1.2,
        port_face="side_wall",
    )
    mdl_cap8 = build_coaxial_cavity_model(p_cap8)
    assert mdl_cap8.is_watertight
    disk1 = next(pt for pt in mdl_cap8.parts if pt.id == "port1_probe_disk")
    assert disk1.primitives[0].center_start[2] == pytest.approx(8.0, abs=1e-4)


def test_v51_screw_materials_and_waveport_deembed(tmp_path: Path) -> None:
    """Verify 5 engineering screw materials (default silver) & WavePort inner-wall de-embedding end-to-end."""
    # 1. Defaults check
    req_def = Geometry3DRequest(filter_kind="coaxial_cavity", order=4)
    assert req_def.screw_material == "silver"
    assert req_def.waveport_deembed is True

    expected_cad_map = {
        "silver": ("silver_plated_brass", "#e2e8f0", "silver"),
        "invar_silver": ("invar36_silver_plated", "#cbd5e1", "silver"),
        "copper": ("ofhc_copper", "#e2835e", "copper"),
        "brass": ("machined_brass_c360", "#eab308", "brass"),
        "stainless_steel": ("stainless_steel_304", "#94a3b8", "stainless steel"),
    }

    # 2. 5-layer propagation + 3D CAD palette separation (screws change, SMA bulkhead stays brass_gold)
    for smat, (cad_mat, cad_col, hfss_mat) in expected_cad_map.items():
        req = Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            cavity_width_mm=20.0,
            cavity_height_mm=20.0,
            wall_thickness_mm=4.0,
            rod_diameter_mm=6.0,
            rod_lengths_mm=[15.0] * 4,
            iris_widths_mm=[10.0, 9.0, 10.0],
            tuning_screw_depths_mm=[1.0] * 4,
            iris_screw_depths_mm=[1.2, 1.5, 1.2],
            housing_material="aluminum",
            resonator_material="silver",
            screw_material=smat,  # type: ignore[arg-type]
            waveport_deembed=(smat != "brass"),
        )
        payload = _resolve_geometry_payload(req)
        assert payload["screw_material"] == smat
        assert payload["waveport_deembed"] is (smat != "brass")

        params = bridge_server.build_coax_params_from_req(
            bridge_server.GeometryBuildRequest.model_validate(payload)
        )
        assert params.screw_material == smat
        assert params.waveport_deembed is (smat != "brass")

        mdl = build_coaxial_cavity_model(params)
        assert mdl.is_watertight
        assert mdl.metadata["screw_material"] == smat
        assert mdl.metadata["waveport_deembed"] is (smat != "brass")

        screw_parts = [p for p in mdl.parts if p.category == "tuning_screw"]
        assert len(screw_parts) == 7  # 4 resonator screws + 3 iris coupling screws
        assert all(p.material == cad_mat and p.color == cad_col for p in screw_parts)

        # SMA bulkhead flange/barrel must remain brass_gold regardless of screw_material
        sma_parts = [p for p in mdl.parts if p.id.endswith("_flange") or p.id.endswith("_barrel")]
        assert sma_parts and all(p.material == "brass_gold" for p in sma_parts)

        # STEP fallback port planes must de-embed from outer SMA face all the way to cavity inner wall
        planes = bridge_solvers.extract_coaxial_port_planes(mdl)
        assert len(planes) == 2
        for pl in planes:
            assert float(pl["deembed_mm"]) > 4.0 + 1.0  # wall_t (4mm) + external SMA barrel length
            assert float(pl["deembed_mm"]) == pytest.approx(
                float(pl["coax_ext_len_mm"]) + 4.0, abs=0.15
            )

        spec = bridge_solvers.extract_native_coax_hfss_spec(params, half_symmetry=False)
        assert spec["screw_material"] == smat
        assert spec["waveport_deembed"] is (smat != "brass")

        script_src = bridge_solvers.build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path=str(tmp_path / "dummy.step"),
            project_path=str(tmp_path / "dummy.aedt"),
            s2p_path=str(tmp_path / "dummy.s2p"),
            status_path=str(tmp_path / "status.json"),
            bbox_min_mm=(-40.0, -20.0, -4.0),
            bbox_max_mm=(40.0, 20.0, 24.0),
            port_planes=planes,
            housing_material="aluminum",
            resonator_material="silver",
            screw_material=smat,
            waveport_deembed=(smat != "brass"),
            native_coax_spec=spec,
        )
        compile(script_src, f"<hfss_screw_{smat}>", "exec")
        assert f'"screw_metal": "{hfss_mat}"' in script_src

    # 3. Runtime mock execution of build_native_coax for DoDeembed True/False & stainless steel fallback
    class _MockBoundary:
        def __init__(self) -> None:
            self.waveports: list[list[Any]] = []

        def AssignWavePort(self, args: list[Any]) -> None:
            self.waveports.append(list(args))

        def AssignPerfectH(self, _args: Any) -> None:
            pass

        def AssignPerfectE(self, _args: Any) -> None:
            pass

    class _MockDefMgr:
        def __init__(self, has_stainless: bool) -> None:
            self.has_stainless = has_stainless
            self.added: list[str] = []

        def DoesMaterialExist(self, name: str) -> bool:
            if name == "stainless steel":
                return self.has_stainless
            return name in self.added

        def AddMaterial(self, args: list[Any]) -> None:
            self.added.append(str(args[0]).removeprefix("NAME:"))

    class _MockProject:
        def __init__(self, def_mgr: _MockDefMgr) -> None:
            self._def_mgr = def_mgr

        def GetDefinitionManager(self) -> _MockDefMgr:
            return self._def_mgr

    class _MockDesign:
        def __init__(self, boundary: _MockBoundary, proj: _MockProject) -> None:
            self._boundary = boundary
            self._proj = proj

        def ChangeProperty(self, _args: Any) -> None:
            pass

        def SetVariableValue(self, _k: str, _v: str) -> None:
            pass

        def GetModule(self, _name: str) -> _MockBoundary:
            return self._boundary

        def GetParent(self) -> _MockProject:
            return self._proj

    class _MockEditor:
        def __init__(self) -> None:
            self.cyl_materials: dict[str, str] = {}
            self.assigned_materials: list[tuple[list[str], str]] = []

        def CreateBox(self, _p: list[Any], _a: list[Any]) -> None:
            pass

        def CreateCylinder(self, _p: list[Any], attrs: list[Any]) -> None:
            name = str(attrs[attrs.index("Name:=") + 1])
            mat = str(attrs[attrs.index("MaterialValue:=") + 1]).strip('"')
            self.cyl_materials[name] = mat

        def CreateCircle(self, _p: list[Any], _a: list[Any]) -> None:
            pass

        def Unite(self, _s: list[Any], _p: list[Any]) -> None:
            pass

        def Subtract(self, _s: list[Any], _p: list[Any]) -> None:
            pass

        def Split(self, _s: list[Any], _p: list[Any]) -> None:
            pass

        def AssignMaterial(self, sel: list[Any], props: list[Any]) -> None:
            objs = list(sel[sel.index("Selections:=") + 1].split(","))
            mat = str(props[props.index("MaterialValue:=") + 1]).strip('"')
            self.assigned_materials.append((objs, mat))

        def GetFaceIDs(self, _obj: str) -> list[int]:
            return [1]

        def GetFaceCenter(self, _fid: int) -> list[str]:
            return ["0mm", "0mm", "5mm"]

        def FitAll(self) -> None:
            pass

    req_ss = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=20.0,
        cavity_height_mm=20.0,
        wall_thickness_mm=4.0,
        rod_diameter_mm=6.0,
        rod_lengths_mm=[15.0] * 4,
        iris_widths_mm=[10.0, 9.0, 10.0],
        tuning_screw_depths_mm=[1.0] * 4,
        iris_screw_depths_mm=[1.2, 1.5, 1.2],
        screw_material="stainless_steel",
        waveport_deembed=True,
    )
    params_ss = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_ss))
    )
    spec_ss = bridge_solvers.extract_native_coax_hfss_spec(params_ss, half_symmetry=False)

    def _run_native(
        smat: str,
        deembed: bool,
        has_stainless: bool = False,
    ) -> tuple[_MockEditor, _MockBoundary, _MockDefMgr]:
        scr = bridge_solvers.build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="dummy.step",
            project_path="dummy.aedt",
            s2p_path="dummy.s2p",
            status_path="dummy.json",
            bbox_min_mm=(-40.0, -20.0, -4.0),
            bbox_max_mm=(40.0, 20.0, 24.0),
            port_planes=[],
            housing_material="aluminum",
            resonator_material="silver",
            screw_material=smat,
            waveport_deembed=deembed,
            native_coax_spec=spec_ss,
        )
        idx_cfg = scr.index("CFG = ")
        idx_cfg_end = scr.index("''')", idx_cfg) + 4
        cfg_block = scr[idx_cfg:idx_cfg_end]
        idx_def = scr.index("def define_local_vars(")
        idx_end = scr.index("def build_from_step(")
        helper_src = (
            "import json, math\n"
            + cfg_block
            + "\n"
            "def mm(v):\n"
            "    return ('%.4fmm' % v) if isinstance(v, (int, float)) else str(v)\n"
            "def write_status(st, msg):\n"
            "    pass\n"
            + scr[idx_def:idx_end]
        )
        ns: dict[str, Any] = {}
        exec(compile(helper_src, "<hfss_deembed_exec>", "exec"), ns)
        ed = _MockEditor()
        bnd = _MockBoundary()
        dm = _MockDefMgr(has_stainless=has_stainless)
        proj = _MockProject(dm)
        dsg = _MockDesign(bnd, proj)
        ns["build_native_coax"](ed, dsg, spec_ss, None, proj)
        return ed, bnd, dm

    # 3a. Silver + WavePort Deembed=True
    ed_ag, bnd_ag, _ = _run_native("silver", True)
    assert ed_ag.cyl_materials["TuningScrew_1"] == "silver"
    assert ed_ag.cyl_materials["IrisScrew_1_2"] == "silver"
    assert len(bnd_ag.waveports) == 2
    for wp in bnd_ag.waveports:
        assert wp[wp.index("DoDeembed:=") + 1] is True
        assert wp[wp.index("DeembedDist:=") + 1] == "wall_t"

    # 3b. Brass + WavePort Deembed=False
    ed_br, bnd_br, _ = _run_native("brass", False)
    assert ed_br.cyl_materials["TuningScrew_1"] == "brass"
    assert ed_br.cyl_materials["IrisScrew_1_2"] == "brass"
    for wp in bnd_br.waveports:
        assert wp[wp.index("DoDeembed:=") + 1] is False
        assert "DeembedDist:=" not in wp

    # 3c. Stainless Steel fallback (absent in syslib -> registers StainlessSteel_304)
    ed_ss0, _, dm_ss0 = _run_native("stainless_steel", True, has_stainless=False)
    assert "StainlessSteel_304" in dm_ss0.added
    assert ed_ss0.cyl_materials["TuningScrew_1"] == "StainlessSteel_304"
    assert ed_ss0.cyl_materials["IrisScrew_1_2"] == "StainlessSteel_304"

    # 3d. Stainless Steel built-in (present in syslib -> uses 'stainless steel')
    ed_ss1, _, dm_ss1 = _run_native("stainless_steel", True, has_stainless=True)
    assert "StainlessSteel_304" not in dm_ss1.added
    assert ed_ss1.cyl_materials["TuningScrew_1"] == "stainless steel"

    # 4. pyAEDT script export: compiles cleanly & executes end-to-end with mock ansys.aedt.core.Hfss
    #    verifying StainlessSteel_304 fallback AND automatic WavePort creation with deembed True/False
    import sys
    import types

    def _run_pyaedt(smat: str, deembed: bool, has_stainless: bool = False) -> dict[str, Any]:
        step_file = tmp_path / "coaxial_cavity_order4.step"
        step_file.write_text("ISO-10303-21;END-ISO-10303-21;", encoding="utf-8")
        src = bridge_solvers.build_pyaedt_hfss_script(
            filter_kind="coaxial_cavity",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            design_dict={
                "order": 4,
                "housing_material": "aluminum",
                "resonator_material": "silver",
                "screw_material": smat,
                "waveport_deembed": deembed,
                "wall_thickness_mm": 4.0,
            },
        )
        compile(src, f"<pyaedt_{smat}_{deembed}>", "exec")
        rec: dict[str, Any] = {
            "added_materials": {},
            "assigned": {},
            "waveports": [],
            "subtracts": [],
            "circles": [],
            "cylinders": [],
        }

        class _FakeMat:
            def __init__(self, name: str) -> None:
                self.name = name
                self.permittivity = 1.0
                self.permeability = 1.0
                self.conductivity = 0.0

        class _FakeMaterials:
            def checkifmaterialexists(self, name: str) -> bool:
                if name == "stainless steel":
                    return has_stainless
                return name in rec["added_materials"]

            def add_material(self, name: str) -> _FakeMat:
                m = _FakeMat(name)
                rec["added_materials"][name] = m
                return m

        class _FakeObj:
            def __init__(self, bb: list[float]) -> None:
                self.bounding_box = bb

        class _FakeModeler:
            def __init__(self) -> None:
                self.model_units = "mm"
                self._objs: dict[str, _FakeObj] = {
                    "housing_block": _FakeObj([-44.0, -14.0, -4.0, 44.0, 14.0, 24.0]),
                    "resonator_1": _FakeObj([-33.0, -3.0, 0.0, -27.0, 3.0, 15.0]),
                    "tuning_screw_1": _FakeObj([-31.0, -1.0, 18.0, -29.0, 1.0, 25.0]),
                    "port1_diel": _FakeObj([-44.0, -1.025, 9.0, -40.0, 1.025, 11.05]),
                    "port1_barrel": _FakeObj([-50.0, -2.1, 7.9, -44.0, 2.1, 12.1]),
                    "port1_pin": _FakeObj([-50.0, -0.19, 9.81, -38.0, 0.19, 10.19]),
                    "port2_diel": _FakeObj([40.0, -1.025, 9.0, 44.0, 1.025, 11.05]),
                    "port2_barrel": _FakeObj([44.0, -2.1, 7.9, 50.0, 2.1, 12.1]),
                    "port2_pin": _FakeObj([38.0, -0.19, 9.81, 50.0, 0.19, 10.19]),
                }

            @property
            def object_names(self) -> list[str]:
                return list(self._objs.keys())

            def __getitem__(self, key: str) -> _FakeObj:
                return self._objs[key]

            def import_3d_cad(self, _path: str) -> bool:
                return True

            def create_cylinder(self, **kwargs: Any) -> None:
                rec["cylinders"].append(dict(kwargs))

            def create_circle(self, **kwargs: Any) -> None:
                rec["circles"].append(dict(kwargs))

            def subtract(self, blank: Any, tools: Any, keep_originals: bool = True) -> None:
                rec["subtracts"].append((blank, tools, keep_originals))

            def create_air_region(self, **kwargs: Any) -> None:
                pass

        class _FakeSetup:
            def update(self) -> None:
                pass

            def create_linear_step_sweep(self, **kwargs: Any) -> None:
                pass

        class _FakeHfss:
            def __init__(self, **kwargs: Any) -> None:
                self.modeler = _FakeModeler()
                self.materials = _FakeMaterials()

            def assign_material(self, objs: list[str], mat: str) -> None:
                for o in objs:
                    rec["assigned"][o] = mat

            def wave_port(self, assignment: str, name: str, deembed: float = 0.0) -> None:
                rec["waveports"].append({"assignment": assignment, "name": name, "deembed": deembed})

            def create_setup(self, **kwargs: Any) -> _FakeSetup:
                return _FakeSetup()

        fake_ansys = types.ModuleType("ansys")
        fake_aedt = types.ModuleType("ansys.aedt")
        fake_core = types.ModuleType("ansys.aedt.core")
        fake_core.Hfss = _FakeHfss  # type: ignore[attr-defined]
        fake_aedt.core = fake_core  # type: ignore[attr-defined]
        fake_ansys.aedt = fake_aedt  # type: ignore[attr-defined]
        saved_mods = {k: sys.modules.get(k) for k in ("ansys", "ansys.aedt", "ansys.aedt.core")}
        try:
            sys.modules["ansys"] = fake_ansys
            sys.modules["ansys.aedt"] = fake_aedt
            sys.modules["ansys.aedt.core"] = fake_core
            exec(compile(src, f"<pyaedt_run_{smat}>", "exec"), {"__file__": str(tmp_path / "run.py")})
        finally:
            for k, old in saved_mods.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old
        rec["src"] = src
        return rec

    rec_ss_on = _run_pyaedt("stainless_steel", True, has_stainless=False)
    assert 'SCREW_MATERIAL = "stainless steel"' in rec_ss_on["src"]
    assert "WAVEPORT_DEEMBED = True" in rec_ss_on["src"]
    assert "DEEMBED_DIST_MM = 4.0000" in rec_ss_on["src"]
    assert "StainlessSteel_304" in rec_ss_on["added_materials"]
    assert rec_ss_on["added_materials"]["StainlessSteel_304"].conductivity == pytest.approx(1.1e6)
    assert rec_ss_on["assigned"]["tuning_screw_1"] == "StainlessSteel_304"
    assert rec_ss_on["assigned"]["port1_barrel"] == "brass"
    assert rec_ss_on["assigned"]["port1_diel"] == "Teflon (tm)"
    assert len(rec_ss_on["waveports"]) == 2
    # WavePort sheet radius must match exact carved coaxial dielectric bore (1.025 mm)
    assert len(rec_ss_on["circles"]) == 2
    assert all(c["radius"] == pytest.approx(1.025, abs=1e-4) for c in rec_ss_on["circles"])
    ext_cyls = [c for c in rec_ss_on["cylinders"] if str(c.get("name", "")).endswith("_Coax_Ext")]
    assert len(ext_cyls) == 2 and all(c["radius"] == pytest.approx(1.025, abs=1e-4) for c in ext_cyls)
    assert any("port1_barrel" in (s[0] if isinstance(s[0], list) else [s[0]]) and "Port1_Coax_Ext" in s[1] for s in rec_ss_on["subtracts"])
    # Outer barrel at +/-50mm, inner diel at +/-40mm -> exact 10.0mm de-embed distance!
    assert all(wp["deembed"] == pytest.approx(10.0, abs=1e-4) for wp in rec_ss_on["waveports"])

    rec_cu_off = _run_pyaedt("copper", False, has_stainless=True)
    assert rec_cu_off["assigned"]["tuning_screw_1"] == "copper"
    assert len(rec_cu_off["waveports"]) == 2
    assert all(wp["deembed"] == pytest.approx(0.0, abs=1e-6) for wp in rec_cu_off["waveports"])

    # 5. IronPython COM lock compatibility guard (AEDT IronPython msvcrt lacks locking())
    scr_lock = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
        port_planes=[],
    )
    assert "hasattr(_msvcrt, 'locking')" in scr_lock
    assert "getattr(FileShare, 'None')" in scr_lock

    # 6. Even-order canonicalized symmetry (M_NL = +M_S1, plus opposite-sign compatibility) unlocks half-symmetry + OOF rescue
    from app.services.hfss_auto_asm import _estimate_oof_resonance_mhz

    syn4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    assert syn4.matrix.matrix[0, 1] > 0.0 and syn4.matrix.matrix[4, 5] > 0.0  # canonicalized positive port signs
    assert syn4.matrix.matrix[0, 1] == pytest.approx(syn4.matrix.matrix[4, 5], abs=1e-9)
    p4 = _resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            matrix=syn4.matrix.matrix.tolist(),
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            cavity_width_mm=24.0,
            cavity_height_mm=26.5,
            rod_diameter_mm=6.68,
            rod_lengths_mm=[24.9] * 4,
            iris_widths_mm=[15.5, 14.2, 15.5],
            tap_heights_mm=(4.7, 4.7),
            port_heights_mm=(13.2, 13.2),
        )
    )
    mgr_sym = HfssAutoAsmManager(exports_root=tmp_path / "asm_sym_n4")

    class _ImmediateStopWorker:
        def start(self) -> dict[str, Any]:
            return {"ok": True}

        def init_project(self, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("stop-after-route-check")

        def solve(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def apply_vars(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def verify_full(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def close(self) -> None:
            pass

    try:
        info_sym = mgr_sym.start_job(
            payload=p4,
            target_matrix=syn4.matrix.matrix,
            topology="inline",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            half_symmetry=True,
            worker_factory=lambda _d: _ImmediateStopWorker(),
        )
        assert info_sym["half_symmetry"] is True
        assert info_sym["active_vars"] == ["rod_L1", "rod_L2", "tap_h_in", "iris_w_1_2", "iris_w_2_3"]
    finally:
        mgr_sym.shutdown_all()

    # OOF group-delay detector locates 2220 MHz resonance even when |S21| = -60 dB
    f_arr = np.linspace(2200.0, 2600.0, 161)
    s11_syn = (1j * (f_arr - 2220.0) - 8.0) / (1j * (f_arr - 2220.0) + 8.0)
    s21_syn = np.full_like(s11_syn, 1e-3, dtype=np.complex128)  # -60 dB stopband
    f_est = _estimate_oof_resonance_mhz(f_arr, s11_syn, s21_syn, 2400.0, 100.0)
    assert f_est == pytest.approx(2220.0, abs=5.0)

    # 7. Frequency-adaptive metric screw sizing (M4/M3/M2/M1.6/M1.2) + end_wall default + Stage-2 escalation plan
    from app.core.dimension import select_metric_screw_diameter_mm

    assert select_metric_screw_diameter_mm(900.0, 38.0, 10.5) == (4.0, "M4")
    assert select_metric_screw_diameter_mm(2400.0, 24.0, 6.68) == (3.0, "M3")
    assert select_metric_screw_diameter_mm(6000.0, 13.0, 3.6) == (2.0, "M2")
    assert select_metric_screw_diameter_mm(12000.0, 8.0, 2.2) == (1.6, "M1.6")
    assert select_metric_screw_diameter_mm(18000.0, 5.5, 1.5) == (1.2, "M1.2")
    # Envelope step-down: 2.4 GHz in tiny rod (2.2 mm) must step down from M3 to M1.6
    assert select_metric_screw_diameter_mm(2400.0, 10.0, 2.2) == (1.6, "M1.6")

    assert Geometry3DRequest(filter_kind="coaxial_cavity", order=4).port_face == "end_wall"
    plan_s2 = build_asm_variable_plan(
        order=4,
        cavity_w=24.0,
        cavity_h=26.5,
        rod_d=6.68,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[24.1, 23.3, 23.3, 24.1],
        screw_depths=[0.5] * 4,
        iris_widths=[22.4, 20.5, 22.4],
        iris_screw_depths=[6.0, 0.0, 6.0],
        tap_heights=(2.4, 2.4),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="design_screwless",
        half_symmetry=True,
        escalated_iris_indices={0},
    )
    assert [v.name for v in plan_s2] == ["rod_L1", "rod_L2", "tap_h_in", "iris_screw_1_2", "iris_w_2_3"]


def test_heterogeneous_screws_end_to_end_and_auto_asm_respects_user_config(tmp_path: Path) -> None:
    """Verify M1.2/M1.6/M2/M2.5/M3/M4 per-cavity & per-window heterogeneous screws across all layers."""
    from app.core.dimension import select_iris_screw_diameter_mm, select_metric_screw_diameter_mm
    from app.services.hfss_auto_asm import HfssAutoAsmManager, build_asm_variable_plan

    # 1. M2.5 included in 6-size metric series + anti-breakthrough ligament guard in select_iris_screw_diameter_mm
    assert select_metric_screw_diameter_mm(4800.0, 16.0, 4.5) == (2.5, "M2.5")
    # High-frequency narrow cavity (W=6.0mm, t_iris=1.5mm -> pitch=3.75mm, M1.6 tuning screw -> max M1.2 for ligament>=0.85)
    d_ir_hf, lbl_hf = select_iris_screw_diameter_mm(
        center_freq_mhz=12000.0,
        iris_width_mm=3.2,
        cavity_width_mm=6.0,
        iris_thickness_mm=1.5,
        tuning_screw_diameter_mm=1.6,
        min_ligament_mm=0.85,
    )
    assert (d_ir_hf, lbl_hf) == (1.6, "M1.6")
    # Tighter cavity (W=4.2mm, t=1.2mm -> pitch=2.7mm; with M1.6 tuning screw: 2.7 - 0.8 - 0.85 = 1.05 -> max d_iris <= 2.1,
    # while W=3.6mm, t=1.0mm -> pitch=2.3mm; 2.3 - 0.8 - 0.85 = 0.65 -> max d_iris <= 1.3 -> steps down to M1.2!)
    d_ir_tight, lbl_tight = select_iris_screw_diameter_mm(
        center_freq_mhz=12000.0,
        iris_width_mm=2.4,
        cavity_width_mm=3.6,
        iris_thickness_mm=1.0,
        tuning_screw_diameter_mm=1.6,
        min_ligament_mm=0.85,
    )
    assert (d_ir_tight, lbl_tight) == (1.2, "M1.2")
    # Drilled-bore clearance boundary: pitch=2.48mm gives nominal ligament 0.88mm (>=0.85),
    # but actual drilled-bore ligament is 0.809mm (<0.85), so it must step down from M1.6 to M1.2!
    assert select_iris_screw_diameter_mm(
        center_freq_mhz=12000.0,
        iris_width_mm=3.0,
        cavity_width_mm=3.96,
        iris_thickness_mm=1.0,
        tuning_screw_diameter_mm=1.6,
        min_ligament_mm=0.85,
    ) == (1.2, "M1.2")

    # 2. Full 5-layer propagation + watertight 3D CAD with heterogeneous M1.6 tuning & M1.2 coupling screws
    req_het = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=4,
        cavity_width_mm=8.0,
        cavity_height_mm=9.5,
        wall_thickness_mm=2.0,
        iris_thickness_mm=1.5,
        rod_diameter_mm=2.4,
        rod_lengths_mm=[7.5, 7.5, 7.5, 7.5],
        iris_widths_mm=[4.6, 3.8, 4.6],
        iris_screw_depths_mm=[1.2, 1.5, 1.2],
        tuning_screw_diameter_mm=1.6,
        tuning_screw_diameters_mm=[1.6, 1.2, 1.2, 1.6],
        iris_screw_diameter_mm=1.2,
        iris_screw_diameters_mm=[1.2, 1.6, 1.2],
        tuning_screw_depths_mm=[0.6, 0.6, 0.6, 0.6],
        tap_heights_mm=(2.2, 2.2),
        port_heights_mm=(4.5, 4.5),
    )
    payload_het = _resolve_geometry_payload(req_het)
    assert payload_het["tuning_screw_diameters_mm"] == [1.6, 1.2, 1.2, 1.6]
    assert payload_het["iris_screw_diameter_mm"] == 1.2
    assert payload_het["iris_screw_diameters_mm"] == [1.2, 1.6, 1.2]

    coax_het = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(payload_het)
    )
    model_het = build_coaxial_cavity_model(coax_het)
    assert model_het.is_watertight
    assert model_het.metadata["tuning_screw_diameters_mm"] == (1.6, 1.2, 1.2, 1.6)
    assert model_het.metadata["iris_screw_diameters_mm"] == (1.2, 1.6, 1.2)

    # Verify individual screw cylinder radii & lid bore clearance
    part_by_id = {p.id: p for p in model_het.parts}
    r_cav1 = next(
        pr.radius for pr in part_by_id["tuning_screw_1"].primitives if type(pr).__name__ == "CylinderPrimitive3D"
    )
    r_cav2 = next(
        pr.radius for pr in part_by_id["tuning_screw_2"].primitives if type(pr).__name__ == "CylinderPrimitive3D"
    )
    r_ir12 = next(
        pr.radius for pr in part_by_id["iris_coupling_screw_1_2"].primitives if type(pr).__name__ == "CylinderPrimitive3D"
    )
    r_ir23 = next(
        pr.radius for pr in part_by_id["iris_coupling_screw_2_3"].primitives if type(pr).__name__ == "CylinderPrimitive3D"
    )
    assert r_cav1 == pytest.approx(0.8, abs=1e-4)  # M1.6
    assert r_cav2 == pytest.approx(0.6, abs=1e-4)  # M1.2
    assert r_ir12 == pytest.approx(0.6, abs=1e-4)  # M1.2
    assert r_ir23 == pytest.approx(0.8, abs=1e-4)  # M1.6
    # Verify drilled lid clears every heterogeneous screw bore
    lid_parts = [p for p in model_het.parts if p.category == "lid"]
    assert len(lid_parts) >= 2
    screw_cyls = [
        pr
        for p in model_het.parts
        if p.category == "tuning_screw"
        for pr in p.primitives
        if type(pr).__name__ == "CylinderPrimitive3D"
    ]
    assert len(screw_cyls) == 7
    for lid_p in lid_parts:
        verts = lid_p.vertices
        for sc in screw_cyls:
            sx, sy, _ = sc.center_start
            dists = np.hypot(verts[:, 0] - sx, verts[:, 1] - sy)
            assert float(dists.min()) >= sc.radius - 1e-4

    # 3. Half-symmetry check: Even/Odd accepts symmetric heterogeneous mix & rejects asymmetric screw diameters;
    #    default auto on inline end_wall uses Y=0 longitudinal_h (valid even when left-right asymmetric!)
    ok_sym, _ = bridge_solvers.check_coax_half_symmetry(coax_het, symmetry_mode="even_odd")
    assert ok_sym is True

    req_asym_cav = req_het.model_copy(update={"tuning_screw_diameters_mm": [1.6, 1.2, 1.6, 1.6]})
    coax_asym_cav = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_asym_cav))
    )
    ok_asym_cav, reason_cav = bridge_solvers.check_coax_half_symmetry(coax_asym_cav, symmetry_mode="even_odd")
    assert ok_asym_cav is False and "直径不对称" in reason_cav

    req_asym_ir = req_het.model_copy(update={"iris_screw_diameters_mm": [1.2, 1.6, 1.6]})
    coax_asym_ir = bridge_server.build_coax_params_from_req(
        bridge_server.GeometryBuildRequest.model_validate(_resolve_geometry_payload(req_asym_ir))
    )
    ok_asym_ir, reason_ir = bridge_solvers.check_coax_half_symmetry(coax_asym_ir, symmetry_mode="even_odd")
    assert ok_asym_ir is False and "直径不对称" in reason_ir

    # 4. Native HFSS spec & script emit per-screw local variables (screw_d_1..k, iris_screw_d_1_2..)
    spec_full = bridge_solvers.extract_native_coax_hfss_spec(coax_het, half_symmetry=False)
    assert spec_full["tuning_screw_diameters_mm"] == [1.6, 1.2, 1.2, 1.6]
    assert spec_full["iris_screw_diameters_mm"] == [1.2, 1.6, 1.2]
    spec_half_eo = bridge_solvers.extract_native_coax_hfss_spec(
        coax_het, half_symmetry=True, symmetry_mode="even_odd"
    )
    assert spec_half_eo["tuning_screw_diameters_mm"] == [1.6, 1.2]
    assert spec_half_eo["iris_screw_diameters_mm"] == [1.2, 1.6]
    spec_half_long = bridge_solvers.extract_native_coax_hfss_spec(coax_het, half_symmetry=True)
    assert spec_half_long["symmetry_mode"] == "longitudinal_h"
    assert spec_half_long["tuning_screw_diameters_mm"] == [1.6, 1.2, 1.2, 1.6]
    assert spec_half_long["iris_screw_diameters_mm"] == [1.2, 1.6, 1.2]

    scr_hfss = bridge_solvers.build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        step_path="",
        project_path="het.aedt",
        s2p_path="het.s2p",
        status_path="het.json",
        bbox_min_mm=(0.0, 0.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
        port_planes=[],
        native_coax_spec=spec_full,
    )
    assert "screw_d_%d" in scr_hfss
    assert "iris_screw_d_%d_%d" in scr_hfss
    assert "0.5 * screw_d_%d" in scr_hfss
    assert "0.5 * iris_screw_d_%d_%d" in scr_hfss

    # 5. Auto-ASM strictly honors user's engineering screw diameters by default (auto_screw_sizing=False)
    #    AND scales variable sensitivity physically by screw diameter!
    plan_m12 = build_asm_variable_plan(
        order=4,
        cavity_w=8.0,
        cavity_h=9.5,
        rod_d=2.4,
        hat_d=None,
        post_style="straight_rod",
        rod_lengths=[7.5] * 4,
        screw_depths=[0.6] * 4,
        iris_widths=[4.6, 3.8, 4.6],
        iris_screw_depths=[1.2, 1.5, 1.2],
        tap_heights=(2.2, 2.2),
        cross_pairs=[],
        cross_style="capacitive_probe",
        cross_widths={},
        cross_pens={},
        mode="screw_tune",
        half_symmetry=True,
        tuning_screw_diameters=[1.6, 1.2, 1.2, 1.6],
        iris_screw_diameters=[1.2, 1.6, 1.2],
    )
    by_name = {v.name: v for v in plan_m12}
    assert by_name["screw_depth_2"].init_diag_sens < by_name["screw_depth_1"].init_diag_sens
    assert by_name["iris_screw_1_2"].init_diag_sens < by_name["iris_screw_2_3"].init_diag_sens

    # Verify start_job preserves user's M1.6/M1.2 even at 2400 MHz (does NOT overwrite to M3!)
    syn4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline")
    captured_script_path: list[str] = []

    class _CaptureWorker:
        def start(self) -> dict[str, Any]:
            return {"ok": True}

        def init_project(self, **kwargs: Any) -> dict[str, Any]:
            captured_script_path.append(str(kwargs["build_script_path"]))
            raise RuntimeError("stop-after-capture")

        def solve(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def apply_vars(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def verify_full(self, **kwargs: Any) -> dict[str, Any]:
            return {"ok": True}

        def close(self) -> None:
            pass

    mgr_keep = HfssAutoAsmManager(exports_root=tmp_path / "asm_keep_screw")
    try:
        info_keep = mgr_keep.start_job(
            payload=payload_het,
            target_matrix=syn4.matrix.matrix,
            topology="inline",
            center_freq_mhz=2400.0,  # would be M3 if auto-overwritten!
            bandwidth_mhz=100.0,
            half_symmetry=True,
            worker_factory=lambda _d: _CaptureWorker(),
        )
        # Wait briefly for worker thread to capture build_asm_model.py
        import time as _time

        for _ in range(50):
            if captured_script_path:
                break
            _time.sleep(0.02)
    finally:
        mgr_keep.shutdown_all()
    assert captured_script_path, "build_asm_model.py should be generated"
    gen_src = Path(captured_script_path[0]).read_text(encoding="utf-8")
    cfg_start = gen_src.index("CFG = json.loads(r'''") + len("CFG = json.loads(r'''")
    cfg_end = gen_src.index("''')", cfg_start)
    gen_cfg = json.loads(gen_src[cfg_start:cfg_end])
    native_spec = gen_cfg["native_coax"]
    assert native_spec["symmetry_mode"] == "longitudinal_h"
    assert native_spec["tuning_screw_diameter_mm"] == pytest.approx(1.6)
    assert native_spec["tuning_screw_diameters_mm"] == [1.6, 1.2, 1.2, 1.6]
    assert native_spec["iris_screw_diameters_mm"] == [1.2, 1.6, 1.2]
    assert info_keep["half_symmetry"] is True
    assert info_keep["symmetry_mode"] == "longitudinal_h"






