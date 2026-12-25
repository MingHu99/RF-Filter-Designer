"""Phase 6 verification suite: Computer-Aided Tuning (CAT / VNA) & Tauri v2 Packaging."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.cat_vna import CatSessionManager

client = TestClient(app)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_phase6_cat_tuner_core_is_zero_io() -> None:
    """AST guard: backend/app/core/cat_tuner.py must remain strictly zero-IO."""
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os", "pyvisa"}
    path = Path(__file__).resolve().parents[1] / "app" / "core" / "cat_tuner.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden IO import '{root}' in cat_tuner.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden IO import '{root}' in cat_tuner.py"


def test_cat_blind_tuning_6th_order_cross_coupled_under_10_steps_and_500ms() -> None:
    """DoD 1 & 2: Severely detuned 6th-order cross-coupled filter (S11 > -3 dB) blindly tuned < -20 dB in <=10 steps, <500ms/frame."""
    cm6 = synthesize_coupling_matrix(
        6, 22.0, [complex(0.0, -1.45), complex(0.0, 1.45)], topology="folded"
    ).matrix
    mgr = CatSessionManager()

    for strategy in ("grouped_benefit", "linear_slope"):
        sess = mgr.start_virtual_session(
            ideal_cm=cm6,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            target_rl_db=20.0,
            strategy=strategy,
            detune_severity_pct=24.0,
            unloaded_q=4000.0,
            noise_db=-65.0,
            seed=42,
        )
        init_rl = sess.history[0]["passband_rl_db"]
        assert init_rl < 3.0, f"Initial filter was not severely detuned (RL={init_rl:.2f} dB >= 3 dB)"

        sess = mgr.auto_tune_session(sess.session_id, max_steps=10)
        assert sess.last_diagnosis is not None
        final_rl = sess.last_diagnosis.current_passband_rl_db
        assert sess.last_diagnosis.converged is True, (
            f"{strategy} failed to converge (final RL={final_rl:.2f} dB, steps={sess.step})"
        )
        assert final_rl >= 20.0, f"{strategy} final RL {final_rl:.2f} dB < 20.0 dB"
        assert 1 <= sess.step <= 10

        # Verify single-frame capture + CME + guidance latency < 500 ms (after warm-up frame 0)
        frame_latencies = [h["frame_latency_ms"] for h in sess.history[1:]]
        assert frame_latencies and max(frame_latencies) < 500.0, (
            f"{strategy} frame latency exceeded 500 ms: {frame_latencies}"
        )


def test_cat_rest_apis_interrupt_manual_step_and_tauri_v2_config() -> None:
    """Verify Phase 6 REST endpoints, stop/interrupt, manual screw step, 404/422 guards, and Tauri v2 manifest."""
    # 1. Device discovery works cleanly with or without PyVISA
    r_dev = client.get("/api/v1/cat/devices")
    assert r_dev.status_code == 200
    assert any(d["kind"] == "virtual" for d in r_dev.json()["data"])

    # 2. Start virtual VNA session on a 6th-order folded filter
    cm6 = synthesize_coupling_matrix(
        6, 22.0, [complex(0.0, -1.45), complex(0.0, 1.45)], topology="folded"
    ).matrix
    r_start = client.post(
        "/api/v1/cat/session/start",
        json={
            "matrix": cm6.matrix.tolist(),
            "topology": "folded",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_rl_db": 20.0,
            "strategy": "grouped_benefit",
            "detune_severity_pct": 24.0,
            "unloaded_q": 4000.0,
            "seed": 7,
        },
    )
    assert r_start.status_code == 200, r_start.text
    start_data = r_start.json()["data"]
    sid = start_data["session_id"]
    assert start_data["current_passband_rl_db"] < 3.0
    assert len(start_data["guidance"]) >= 6

    # 3. Single guided step + manual screw adjustment
    r_step = client.post(f"/api/v1/cat/session/{sid}/step", json={})
    assert r_step.status_code == 200
    assert r_step.json()["data"]["step"] == 1
    assert r_step.json()["data"]["frame_latency_ms"] < 500.0

    r_man = client.post(f"/api/v1/cat/session/{sid}/step", json={"manual_turns": {"R1": 0.05}})
    assert r_man.status_code == 200
    assert r_man.json()["data"]["step"] == 2

    # 4. Stop/interrupt endpoint preserves pending stop on default auto-tune, resumes only with resume=True
    r_stop = client.post(f"/api/v1/cat/session/{sid}/stop")
    assert r_stop.status_code == 200
    assert r_stop.json()["data"]["stop_requested"] is True

    r_stopped_auto = client.post(f"/api/v1/cat/session/{sid}/auto-tune", json={"max_steps": 10})
    assert r_stopped_auto.status_code == 200
    assert r_stopped_auto.json()["data"]["step"] == 2  # Pending stop was NOT lost!

    r_auto = client.post(f"/api/v1/cat/session/{sid}/auto-tune", json={"max_steps": 10, "resume": True})
    assert r_auto.status_code == 200
    auto_data = r_auto.json()["data"]
    assert auto_data["converged"] is True
    assert auto_data["current_passband_rl_db"] >= 20.0

    # 5. Session read & 404 guard
    assert client.get(f"/api/v1/cat/session/{sid}").status_code == 200
    assert client.get("/api/v1/cat/session/nonexistent-id").status_code == 404

    # 6. Tauri v2 desktop wrapper manifest & host validation
    tauri_conf = PROJECT_ROOT / "frontend" / "src-tauri" / "tauri.conf.json"
    assert tauri_conf.exists()
    conf = json.loads(tauri_conf.read_text(encoding="utf-8"))
    assert conf["productName"] == "RF Filter Designer"
    assert conf["build"]["frontendDist"] == "../dist"
    assert "nsis" in conf["bundle"]["targets"]
    resources = conf["bundle"]["resources"]
    assert (
        "resources/rf-filter-backend" in resources
        or "../../backend/pyproject.toml" in resources
    )
    assert (PROJECT_ROOT / "frontend" / "src-tauri" / "Cargo.toml").exists()
    lib_rs = (PROJECT_ROOT / "frontend" / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "resource_dir" in lib_rs
    assert "backend_status" in lib_rs
    assert "process_group" in lib_rs


def test_phase6_verification_regressions() -> None:
    """Regressions for all Phase 6 verification findings."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    # 1. Disconnected diagonal matrix & zero matrix rejected with HTTP 422 on CAT start
    diag_mat = np.diag([0.0, 1.0, 2.0, 3.0, 4.0, 0.0]).tolist()
    zero_mat = np.zeros((6, 6)).tolist()
    for bad in (diag_mat, zero_mat):
        resp = client.post(
            "/api/v1/cat/session/start",
            json={"matrix": bad, "topology": "folded", "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        )
        assert resp.status_code == 422

    # 2. Unavailable hardware VISA resource rejected cleanly with HTTP 422
    cm4_cq = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    ).matrix
    r_hw = client.post(
        "/api/v1/cat/session/start",
        json={
            "matrix": cm4_cq.matrix.tolist(),
            "topology": "cq",
            "device_resource": "TCPIP0::192.0.2.99::inst0::INSTR",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
        },
    )
    assert r_hw.status_code == 422

    # 3. 4th-order CQ guarantees severe initial detuning (RL < 3 dB) AND 20/20 blind convergence <= 10 steps
    mgr = CatSessionManager()
    for seed in range(20):
        s = mgr.start_virtual_session(
            cm4_cq, 2400.0, 100.0, target_rl_db=20.0, detune_severity_pct=24.0, unloaded_q=4000.0, seed=seed
        )
        assert s.history[0]["passband_rl_db"] < 3.0, f"Seed {seed} started at RL={s.history[0]['passband_rl_db']}"
        s = mgr.auto_tune_session(s.session_id, max_steps=10)
        assert s.last_diagnosis is not None and s.last_diagnosis.converged, (
            f"Seed {seed} did not converge (final RL={s.last_diagnosis.current_passband_rl_db if s.last_diagnosis else None})"
        )

    # 4. Unknown manual screw ID and extreme/overflow turn magnitudes rejected with HTTP 422 (no state mutation)
    r_start = client.post(
        "/api/v1/cat/session/start",
        json={
            "matrix": cm4_cq.matrix.tolist(),
            "topology": "cq",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "seed": 0,
        },
    )
    assert r_start.status_code == 200
    sid = r_start.json()["data"]["session_id"]

    assert client.post(f"/api/v1/cat/session/{sid}/step", json={"manual_turns": {"BOGUS": 1.0}}).status_code == 422
    assert client.post(f"/api/v1/cat/session/{sid}/step", json={"manual_turns": {"R1": 1e308}}).status_code == 422
    assert client.post(f"/api/v1/cat/session/{sid}/step", json={"manual_turns": {"R1": 15.0}}).status_code == 422
    # Session step must remain 0 after rejected mutations
    assert client.get(f"/api/v1/cat/session/{sid}").json()["data"]["step"] == 0

    # 5. Concurrent step_session calls serialize cleanly with strictly monotonic history [0, 1, 2]
    s_conc = mgr.start_virtual_session(cm4_cq, 2400.0, 100.0, seed=3)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(mgr.step_session, s_conc.session_id)
        f2 = pool.submit(mgr.step_session, s_conc.session_id)
        f1.result()
        f2.result()
    steps = [h["step"] for h in s_conc.history]
    assert steps == [0, 1, 2], f"Concurrent step race detected: history steps={steps}"

    # 6. Hardware VNA sessions also enforce cumulative [-25, 25] screw travel bounds atomically
    from app.services.cat_vna import CatSession, VnaSweepFrame

    class _FakeHwVna:
        def __init__(self, frame: VnaSweepFrame) -> None:
            self._frame = frame

        def configure_sweep(self, f_start_mhz: float, f_stop_mhz: float, num_points: int) -> None:
            pass

        def capture_sweep(self) -> VnaSweepFrame:
            return self._frame

    import pytest

    base_sess = mgr.start_virtual_session(cm4_cq, 2400.0, 100.0, seed=1)
    assert base_sess.last_frame is not None and base_sess.last_diagnosis is not None
    hw_sess = CatSession(
        session_id="cat-fake-hw",
        device_resource="TCPIP0::FAKE::INSTR",
        ideal_cm=cm4_cq,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        target_rl_db=20.0,
        strategy="grouped_benefit",
        vna=_FakeHwVna(base_sess.last_frame),
        screws=base_sess.screws,
        adapted_slopes=base_sess.adapted_slopes.copy(),
        tracked_screw_positions=np.zeros(len(base_sess.screws), dtype=np.float64),
        last_diagnosis=base_sess.last_diagnosis,
        last_frame=base_sess.last_frame,
    )
    mgr._sessions[hw_sess.session_id] = hw_sess
    mgr.step_session(hw_sess.session_id, manual_turns={"R1": 10.0})
    mgr.step_session(hw_sess.session_id, manual_turns={"R1": 10.0})
    with pytest.raises(ValueError, match="cumulative position"):
        mgr.step_session(hw_sess.session_id, manual_turns={"R1": 10.0})
    assert hw_sess.step == 2

    # 7. Tauri Windows & macOS origins pass CORS preflight cleanly
    for origin in ("https://tauri.localhost", "http://tauri.localhost", "tauri://localhost"):
        r_cors = client.options(
            "/api/health",
            headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
        )
        assert r_cors.status_code == 200, f"CORS preflight failed for {origin}"
        assert r_cors.headers.get("access-control-allow-origin") == origin

    # 8. Whole-directory Zero-IO AST invariant across ALL modules in backend/app/core/
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os", "pyvisa", "urllib"}
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file.name} imports {node.module}"


