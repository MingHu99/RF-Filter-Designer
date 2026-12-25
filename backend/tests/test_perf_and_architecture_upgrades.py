"""Regression & performance tests for the 9-item deep-stack architecture upgrade."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.analysis import run_monte_carlo
from app.core.matrix import CouplingMatrix
from app.core.response import (
    simulate_coupling_matrix,
    solve_port_columns_schur_eigh,
    solve_s_params_batch_schur_eigh,
)
from app.core.synth import synthesize_coupling_matrix
from app.services.em_bridge_client import build_3d_geometry_mesh, clear_3d_mesh_cache
from app.services.planar_asm import PlanarAutoAsmManager, build_planar_asm_var_plan
from app.services.task_store import TaskStore


def test_schur_eigh_matches_lu_to_machine_epsilon_including_lossless_poles() -> None:
    """Verify exact machine-epsilon agreement for odd-order lossless poles, direct S-L, and batches."""
    # 1. Odd-order lossless Chebyshev (has exact internal resonator eigenvalue at omega = 0)
    cm5 = synthesize_coupling_matrix(
        order=5, return_loss_db=20.0, topology="inline", transmission_zeros=[]
    ).matrix
    w = np.linspace(-2.5, 2.5, 201)
    # Compare solve_port_columns_schur_eigh directly against full LU solve
    g0, gl = solve_port_columns_schur_eigh(cm5.matrix, w, sigma=0.0)
    n2 = cm5.matrix.shape[0]
    r_diag = np.zeros(n2, dtype=np.float64)
    r_diag[0] = r_diag[-1] = 1.0
    a_batch = np.broadcast_to(cm5.matrix.astype(np.complex128) - 1j * np.diag(r_diag), (len(w), n2, n2)).copy()
    a_batch[:, np.arange(1, n2 - 1), np.arange(1, n2 - 1)] += w[:, None]
    rhs = np.zeros((len(w), n2, 2), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    rhs[:, -1, 1] = 1.0
    sol_lu = np.linalg.solve(a_batch, rhs)
    np.testing.assert_allclose(g0, sol_lu[:, :, 0], atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(gl, sol_lu[:, :, 1], atol=1e-11, rtol=0.0)

    # 2. Lossy symmetric matrix with non-zero direct source-load coupling M_SL
    rng = np.random.default_rng(123)
    raw = rng.normal(0.0, 0.35, (8, 8))
    m_sym = 0.5 * (raw + raw.T)
    m_sym[0, 0] = m_sym[-1, -1] = 0.0
    m_sym[0, -1] = m_sym[-1, 0] = 0.045
    s11_b, s21_b = solve_s_params_batch_schur_eigh(m_sym[None, :, :], w, sigma=0.025)
    g0_l, _ = solve_port_columns_schur_eigh(m_sym, w, sigma=0.025)
    np.testing.assert_allclose(s11_b[0], 1.0 + 2j * g0_l[:, 0], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(s21_b[0], -2j * g0_l[:, -1], atol=1e-12, rtol=0.0)

    # 3. Monte Carlo fast path & non-uniform Q fallback both produce finite valid yield
    mc_uni = run_monte_carlo(cm5, num_samples=40, num_points=61, unloaded_q=2500.0, seed=7)
    mc_non = run_monte_carlo(
        cm5, num_samples=20, num_points=61, unloaded_q=[2000.0, 2200.0, 2500.0, 2200.0, 2000.0], seed=7
    )
    assert 0.0 <= mc_uni.yield_pct <= 100.0
    assert 0.0 <= mc_non.yield_pct <= 100.0
    # 4. Exported Schur helpers reject asymmetric matrices and handle singular decoupled dark modes
    asym = m_sym.copy()
    asym[1, 2] += 0.2
    with pytest.raises(ValueError, match="real symmetric"):
        solve_port_columns_schur_eigh(asym, w, sigma=0.0)
    with pytest.raises(ValueError, match="real symmetric"):
        solve_s_params_batch_schur_eigh(asym[None, :, :], w, sigma=0.0)

    # Decoupled lossless resonator at w=0 (singular A(0)) must yield finite S-params via 1e-15j floor
    m_dark = np.zeros((5, 5), dtype=np.float64)
    m_dark[0, 1] = m_dark[1, 0] = 1.0
    m_dark[1, 2] = m_dark[2, 1] = 0.8
    m_dark[2, 4] = m_dark[4, 2] = 1.0
    # Resonator 3 (index 3) is completely decoupled with M_33 = 0 -> singular at w=0!
    sim_dark = simulate_coupling_matrix(
        CouplingMatrix.from_array(m_dark, "custom"),
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_points=401,
        span_factor=3.0,
        unloaded_q=None,
    )
    assert np.all(np.isfinite(sim_dark.s11))
    assert np.all(np.isfinite(sim_dark.s21))


def test_vectorized_watertight_mesh_and_lru_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vectorized watertight check catches defects and 3D mesh LRU cache isolates mutations."""
    from bridge_em.geometry_3d import model_to_three_mesh_dict
    from bridge_em.model_factory import build_model_from_payload
    from bridge_em.primitives_3d import verify_mesh_watertight

    # Test modularized coaxial builders across standard + advanced layouts
    m_inline = build_model_from_payload({"filter_kind": "coaxial_cavity", "order": 4})
    m_folded = build_model_from_payload(
        {"filter_kind": "coaxial_cavity", "order": 6, "cross_iris": [(2, 5, 6.0)]}
    )
    assert m_inline.is_watertight
    assert m_folded.is_watertight

    d_true = model_to_three_mesh_dict(m_inline, verify_watertight=True)
    d_fast = model_to_three_mesh_dict(m_inline, verify_watertight=False)
    assert d_true["watertight"] is True
    assert d_fast["total_triangles"] == d_true["total_triangles"]

    # Negative watertight checks: open shell & inverted orientation must return False
    part0 = m_inline.parts[0]
    assert verify_mesh_watertight(part0.positions, part0.indices) is True
    assert verify_mesh_watertight(part0.positions, part0.indices[:-3]) is False
    flipped = np.asarray(part0.indices, dtype=np.int64).reshape(-1, 3)[:, ::-1].ravel()
    assert verify_mesh_watertight(part0.positions, flipped) is False

    # LRU cache hit & mutation isolation
    monkeypatch.setenv("RF_OFFLINE_DESKTOP", "1")
    clear_3d_mesh_cache()
    payload = {"filter_kind": "coaxial_cavity", "order": 4}
    r1 = build_3d_geometry_mesh(payload)
    r1["filter_kind"] = "mutated_locally"
    r2 = build_3d_geometry_mesh(payload)
    assert r2["filter_kind"] == "coaxial_cavity"


def test_app_main_lazy_imports_defer_scipy_skrf_and_geometry3d() -> None:
    """Verify cold app.main import defers scipy, skrf, and bridge_em.geometry_3d."""
    backend_dir = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; "
        f"sys.path.insert(0, {backend_dir!r}); "
        "import app.main; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported'; "
        "assert 'skrf' not in sys.modules, 'skrf eagerly imported'; "
        "assert 'bridge_em.geometry_3d' not in sys.modules, 'geometry_3d eagerly imported'; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "LAZY_OK" in proc.stdout


def test_task_store_wal_indexes_and_multithreaded_writes(tmp_path: Path) -> None:
    """Verify TaskStore uses WAL mode, composite indexes, and handles concurrent thread writes."""
    db_file = tmp_path / "tasks_wal.db"
    store = TaskStore(db_path=db_file, pool_connections=True)
    try:
        conn = sqlite3.connect(db_file)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        auto_vac = conn.execute("PRAGMA auto_vacuum").fetchone()[0]
        indexes = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        conn.close()
        assert str(mode).lower() == "wal"
        assert int(auto_vac) == 2  # INCREMENTAL (set before WAL initialized Page 1)
        assert "idx_tasks_kind_ts" in indexes
        assert "idx_tasks_ts" in indexes

        errors: list[Exception] = []
        created_conns: list[sqlite3.Connection] = []

        def _worker(tid: int) -> None:
            try:
                for k in range(5):
                    task_id = store.save_result("mc", {"worker": tid, "seq": k}, max_per_kind=30)
                    got = store.get_result(task_id)
                    assert got is not None and got["result"]["worker"] == tid
                c = getattr(store._local, "conn", None)
                if c is not None:
                    created_conns.append(c)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(store.list_recent(limit=50)) == 20
        # Verify eviction cap using indexed (kind, timestamp DESC) pruning
        store.save_result("mc", {"worker": 99, "seq": 0}, max_per_kind=12)
        assert len(store.list_recent(limit=50)) == 12

        # Cross-thread close() must actually close all worker handles (not swallow ProgrammingError)
        assert len(created_conns) == 4
        store.close()
        for c in created_conns:
            with pytest.raises(sqlite3.ProgrammingError):
                c.execute("SELECT 1")
        # Reusing the store after close() must seamlessly open a fresh connection
        assert len(store.list_recent(limit=50)) == 12
    finally:
        store.close()


def test_internal_shutdown_endpoint_auth_and_websocket_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify loopback-only /api/internal/shutdown auth & /ws/tune burst/error resilience."""
    import app.main as main_mod

    teardown_calls: list[int] = []
    monkeypatch.setattr(main_mod, "_graceful_teardown_services", lambda: teardown_calls.append(1))
    client = TestClient(main_mod.app)

    # Disabled when RF_API_TOKEN is unset
    monkeypatch.delenv("RF_API_TOKEN", raising=False)
    r_disabled = client.post("/api/internal/shutdown")
    assert r_disabled.status_code == 403
    assert len(teardown_calls) == 0

    # Enforced with X-RF-Auth when RF_API_TOKEN is set
    monkeypatch.setenv("RF_API_TOKEN", "test_shutdown_secret_123")
    r_unauth = client.post("/api/internal/shutdown")
    assert r_unauth.status_code == 401
    assert len(teardown_calls) == 0
    r_ok = client.post("/api/internal/shutdown", headers={"X-RF-Auth": "test_shutdown_secret_123"})
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert len(teardown_calls) == 1

    # WebSocket /ws/tune burst coalescing, dark-mode resilience, and worker survival after errors
    monkeypatch.delenv("RF_API_TOKEN", raising=False)
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline", transmission_zeros=[]).matrix
    with client.websocket_connect("/ws/tune") as ws:
        ws.send_json({"type": "ping", "client_ts": 42})
        pong = ws.receive_json()
        assert pong["type"] == "pong" and pong["client_ts"] == 42

        # Send a decoupled lossless dark-mode matrix (singular at w=0) -> must succeed without killing worker
        m_dark = np.zeros((5, 5), dtype=np.float64)
        m_dark[0, 1] = m_dark[1, 0] = 1.0
        m_dark[1, 2] = m_dark[2, 1] = 0.8
        m_dark[2, 4] = m_dark[4, 2] = 1.0
        ws.send_json(
            {
                "type": "simulate",
                "matrix": m_dark.tolist(),
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 401,
                "span_factor": 3.0,
                "req_epoch": 98,
            }
        )
        msg_dark = ws.receive_json()
        assert msg_dark["type"] == "response"
        assert msg_dark["req_epoch"] == 98
        assert len(msg_dark["data"]["s11_db"]) == 401

        # Send invalid payload -> worker must return error and stay alive for subsequent sweeps
        ws.send_json({"type": "simulate", "matrix": [[1.0]], "req_epoch": 985})
        msg_err = ws.receive_json()
        assert msg_err["type"] == "error" and msg_err["req_epoch"] == 985

        ws.send_json(
            {
                "type": "simulate",
                "matrix": cm4.matrix.tolist(),
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 101,
                "span_factor": 2.5,
                "req_epoch": 99,
            }
        )
        msg = ws.receive_json()
        assert msg["type"] == "response"
        assert msg["req_epoch"] == 99
        assert len(msg["data"]["s11_db"]) == 101


def test_planar_asm_v2_adjoint_margin_barrier_and_tolerance_report(tmp_path: Path) -> None:
    """Verify Planar Auto-ASM v2 parity: adjoint Jacobian, margin barrier LM & PCB tolerance report."""
    from app.core.siw_synth import synthesize_siw_filter

    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline", transmission_zeros=[]).matrix
    siw_res = synthesize_siw_filter(
        cm4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=500.0,
        substrate_preset="rogers_4350b",
    )
    payload: dict[str, Any] = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "center_freq_mhz": 10000.0,
        "bandwidth_mhz": 500.0,
        "substrate_preset": siw_res.substrate["preset_id"],
        "substrate_er": siw_res.substrate["er"],
        "substrate_tan_d": siw_res.substrate["tan_d"],
        "substrate_height_mm": siw_res.substrate["height_mm"],
        "copper_thickness_mm": siw_res.substrate["copper_thickness_mm"],
        "roughness_rq_um": siw_res.substrate["roughness_rq_um"],
        "z0_ohm": siw_res.z0_ohm,
        "via_diameter_mm": siw_res.via_diameter_mm,
        "via_pitch_mm": siw_res.via_pitch_mm,
        "siw_cavities": [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_res.cavities
        ],
        "siw_iris_apertures": [
            [a.i, a.j, a.aperture_width_mm] for a in siw_res.apertures if a.aperture_width_mm > 0
        ],
        "siw_cross_slots": [],
        "feed_width_mm": siw_res.feed.feed_width_mm,
        "feed_length_mm": siw_res.feed.feed_length_mm,
        "taper_width_mm": siw_res.feed.taper_width_mm,
        "taper_length_mm": siw_res.feed.taper_length_mm,
        "equivalent_wall_mode": False,
    }
    plan = build_planar_asm_var_plan(payload, cm4.matrix)
    true_opt_x = np.array([v.init_val for v in plan], dtype=np.float64)
    # Perturb initial cavity lengths slightly so ASM needs to converge
    for idx, sp in enumerate(plan):
        if sp.kind == "cav_dim":
            true_opt_x[idx] = sp.init_val + 0.08

    class _MockAdjointPlanarWorker:
        def __init__(self, _job_dir: Path) -> None:
            self.cur_vars: dict[str, float] = {}
            self.saw_compute_derivatives = False

        def start(self) -> None:
            return

        def close(self) -> None:
            return

        def _parse_vars(self, script_path: str) -> None:
            import re

            txt = Path(script_path).read_text(encoding="utf-8", errors="ignore")
            for sp in plan:
                m = re.search(rf'"{re.escape(sp.name)}"\s*:\s*"([-0-9.]+)mm"', txt)
                if m:
                    self.cur_vars[sp.name] = float(m.group(1))

        def init_project(self, *, build_script_path: str, **_kw: Any) -> dict[str, Any]:
            self._parse_vars(build_script_path)
            return {"ok": True}

        def rebuild_stage(self, *, build_script_path: str, **_kw: Any) -> dict[str, Any]:
            self._parse_vars(build_script_path)
            return {"ok": True}

        def apply_vars(self, *, variables: dict[str, str], **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def _sim_at(self, x_vec: np.ndarray) -> Any:
            m = cm4.matrix.copy()
            for i, sp in enumerate(plan):
                dx = float(x_vec[i] - true_opt_x[i])
                for r, c in sp.cm_pairs:
                    if r == c:
                        m[r, r] += 2.2 * dx
                    else:
                        sgn = -1.0 if m[r, c] < 0 else 1.0
                        m[r, c] = m[c, r] = m[r, c] + sgn * 0.35 * dx
            return simulate_coupling_matrix(
                CouplingMatrix.from_array(m, "inline"),
                center_freq_mhz=10000.0,
                bandwidth_mhz=500.0,
                num_points=101,
                span_factor=2.5,
                unloaded_q=600.0,
            )

        def solve(self, *, s2p_out: str, **kwargs: Any) -> dict[str, Any]:
            x_now = np.array([self.cur_vars.get(sp.name, sp.init_val) for sp in plan], dtype=np.float64)
            sim = self._sim_at(x_now)
            lines = ["# MHZ S RI R 50"]
            for f, s11, s21, s12, s22 in zip(sim.freq_mhz, sim.s11, sim.s21, sim.s12, sim.s22):
                lines.append(
                    f"{f:.6f} {s11.real:.8f} {s11.imag:.8f} {s21.real:.8f} {s21.imag:.8f} "
                    f"{s12.real:.8f} {s12.imag:.8f} {s22.real:.8f} {s22.imag:.8f}"
                )
            Path(s2p_out).write_text("\n".join(lines), encoding="utf-8")

            res: dict[str, Any] = {"ok": True}
            if kwargs.get("compute_derivatives"):
                self.saw_compute_derivatives = True
                eps = 1e-4
                vars_deriv: dict[str, Any] = {}
                for i, sp in enumerate(plan):
                    xp = x_now.copy()
                    xp[i] += eps
                    xm = x_now.copy()
                    xm[i] -= eps
                    sp_p = self._sim_at(xp)
                    sp_m = self._sim_at(xm)
                    ds11 = (sp_p.s11 - sp_m.s11) / (2.0 * eps)
                    ds21 = (sp_p.s21 - sp_m.s21) / (2.0 * eps)
                    ds22 = (sp_p.s22 - sp_m.s22) / (2.0 * eps)
                    vars_deriv[sp.name] = {
                        "ds11_re": ds11.real.tolist(),
                        "ds11_im": ds11.imag.tolist(),
                        "ds21_re": ds21.real.tolist(),
                        "ds21_im": ds21.imag.tolist(),
                        "ds22_re": ds22.real.tolist(),
                        "ds22_im": ds22.imag.tolist(),
                    }
                res["s_derivatives"] = {
                    "freq_mhz": sim.freq_mhz.tolist(),
                    "vars": vars_deriv,
                }
            return res

    mgr = PlanarAutoAsmManager(exports_root=tmp_path)
    created_workers: list[_MockAdjointPlanarWorker] = []

    def _factory(jdir: Path) -> _MockAdjointPlanarWorker:
        w = _MockAdjointPlanarWorker(jdir)
        created_workers.append(w)
        return w

    try:
        info = mgr.start_job(
            payload=payload,
            target_matrix=cm4.matrix,
            topology="inline",
            center_freq_mhz=10000.0,
            bandwidth_mhz=500.0,
            target_rl_db=19.0,
            max_iterations=6,
            two_stage_siw=False,
            snap_grid_mm=0.005,
            use_adjoint_derivatives=True,
            enable_margin_barrier=True,
            enable_design_centering=True,
            cnc_tolerance_mm=0.015,
            worker_factory=_factory,
        )
        job_id = info["job_id"]
        deadline = time.time() + 25.0
        st = info
        while time.time() < deadline:
            st = mgr.get_job(job_id)
            if st["status"] in ("converged", "completed", "failed", "stopped"):
                break
            time.sleep(0.05)

        assert st["status"] in ("converged", "completed"), st
        assert st["best_rl_db"] >= 19.0, st
        assert created_workers and created_workers[0].saw_compute_derivatives is True
        assert st["used_adjoint_derivatives"] is True
        assert isinstance(st["tolerance_margin_report"], dict)
        assert "worst_case_rl_db" in st["tolerance_margin_report"]
    finally:
        mgr.shutdown()


def test_binary_f32_b64_mesh_transport_roundtrip_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify f32_b64 binary mesh transport matches JSON geometry and stays cache-isolated."""
    import base64

    from app.main import app

    monkeypatch.setenv("RF_OFFLINE_DESKTOP", "1")
    clear_3d_mesh_cache()

    client = TestClient(app)
    base_req = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "verify_watertight": False,
    }
    resp_json = client.post("/api/v1/em/geometry/preview", json={**base_req, "mesh_encoding": "json"})
    assert resp_json.status_code == 200, resp_json.text
    d_json = resp_json.json()["data"]
    assert "mesh_encoding" not in d_json
    assert len(d_json["parts"]) > 0
    assert isinstance(d_json["parts"][0].get("positions"), list)

    resp_bin = client.post("/api/v1/em/geometry/preview", json={**base_req, "mesh_encoding": "f32_b64"})
    assert resp_bin.status_code == 200, resp_bin.text
    d_bin = resp_bin.json()["data"]
    assert d_bin.get("mesh_encoding") == "f32_b64"
    assert d_bin["total_triangles"] == d_json["total_triangles"]
    assert len(d_bin["parts"]) == len(d_json["parts"])

    for p_json, p_bin in zip(d_json["parts"], d_bin["parts"]):
        assert "positions" not in p_bin
        assert "positions_f32_b64" in p_bin
        assert "normals_f32_b64" in p_bin
        pos = np.frombuffer(base64.b64decode(p_bin["positions_f32_b64"]), dtype="<f4")
        nrm = np.frombuffer(base64.b64decode(p_bin["normals_f32_b64"]), dtype="<f4")
        if "indices_u16_b64" in p_bin:
            idx = np.frombuffer(base64.b64decode(p_bin["indices_u16_b64"]), dtype="<u2")
        else:
            idx = np.frombuffer(base64.b64decode(p_bin["indices_u32_b64"]), dtype="<u4")
        np.testing.assert_allclose(pos, np.asarray(p_json["positions"], dtype=np.float32), atol=1e-4, rtol=1e-5)
        np.testing.assert_allclose(nrm, np.asarray(p_json["normals"], dtype=np.float32), atol=1e-4, rtol=1e-5)
        np.testing.assert_array_equal(idx.astype(np.int64), np.asarray(p_json["indices"], dtype=np.int64))

    # Re-requesting json must still return JSON (no cache key collision with f32_b64)
    resp_json_again = client.post("/api/v1/em/geometry/preview", json={**base_req, "mesh_encoding": "json"})
    assert resp_json_again.status_code == 200
    assert "positions" in resp_json_again.json()["data"]["parts"][0]

    # Verify >65535 index count upgrades cleanly to indices_u32_b64
    from bridge_em.geometry_3d import model_to_three_mesh_dict
    from bridge_em.primitives_3d import Filter3DModel, PartMesh3D

    big_n = 65540
    big_part = PartMesh3D(
        id="big_part",
        name="BigPart",
        category="housing",
        material="silver",
        color="#cccccc",
        opacity=1.0,
        cutaway_hide=False,
        positions=np.zeros(big_n * 3, dtype=np.float64),
        normals=np.zeros(big_n * 3, dtype=np.float64),
        indices=np.array([0, 1, 65539], dtype=np.int64),
        primitives=(),
        bounds_mm=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    )
    big_model = Filter3DModel(
        filter_kind="coaxial_cavity",
        order=1,
        parts=(big_part,),
        bounding_box_mm=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        metadata={},
    )
    big_dict = model_to_three_mesh_dict(big_model, verify_watertight=False, binary_buffers=True)
    p0 = big_dict["parts"][0]
    assert "indices_u32_b64" in p0 and "indices_u16_b64" not in p0
    idx_u32 = np.frombuffer(base64.b64decode(p0["indices_u32_b64"]), dtype="<u4")
    np.testing.assert_array_equal(idx_u32, np.array([0, 1, 65539], dtype=np.uint32))


def test_apply_coarse_delta_normalizes_overlapping_cm_pairs() -> None:
    """Verify overlapping var_cm_pairs (Wong tapped microstrip) do not double-count detuning."""
    from app.core.asm_math import _apply_coarse_delta_to_matrix

    m_base = np.zeros((6, 6), dtype=np.float64)
    # Uniform +0.02 perturbation across two variables sharing interior resonators (2,2) & (3,3)
    var_cm_pairs = (
        ((1, 1), (2, 2), (3, 3), (4, 4)),
        ((2, 2), (3, 3)),
    )
    m_out = _apply_coarse_delta_to_matrix(
        m_base,
        np.array([0.02, 0.02], dtype=np.float64),
        var_kinds=("res_len", "res_len"),
        var_indices=((0,), (1,)),
        var_cm_pairs=var_cm_pairs,
    )
    np.testing.assert_allclose(np.diag(m_out)[1:5], [0.02, 0.02, 0.02, 0.02], atol=1e-12)

