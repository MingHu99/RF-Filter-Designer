"""Phase 0 acceptance tests: runtime, API health, golden benchmarks, WS latency, RF stack."""

from __future__ import annotations

import sys
import time

import mpmath
import numpy as np
import skrf as rf
from fastapi.testclient import TestClient

from app.core.benchmarks import load_golden_benchmarks
from app.main import app

client = TestClient(app)


def test_python_runtime_is_3_12() -> None:
    """Ensure backend runs in the pinned Python 3.12 scientific environment."""
    assert (sys.version_info.major, sys.version_info.minor) == (3, 12)


def test_health_endpoint_reports_scientific_stack() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["benchmarks_loaded"] == 5
    for pkg in ("numpy", "scipy", "mpmath", "scikit-rf", "fastapi"):
        assert data["packages"][pkg] != "not-installed"


def test_golden_benchmarks_loaded_and_valid() -> None:
    benchmarks = load_golden_benchmarks()
    assert len(benchmarks) == 5

    resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 5

    ids = {item["id"] for item in items}
    assert "cameron_4th_allpole_rl20" in ids
    assert "cameron_4th_cq_sym_rl20" in ids
    assert "cameron_8th_sym_4tz_rl20" in ids


def test_websocket_roundtrip_latency() -> None:
    with client.websocket_connect("/ws/tune") as ws:
        t0 = time.perf_counter()
        ws.send_json({"type": "ping", "client_ts": 12345.0})
        reply = ws.receive_json()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert reply["type"] == "pong"
    assert reply["client_ts"] == 12345.0
    assert elapsed_ms < 50.0


def test_scientific_rf_stack_sanity() -> None:
    """Verify BLAS/LAPACK matrix solve, mpmath high precision, and scikit-rf Network work."""
    # 1. Batch complex solve (1001 frequencies x 6x6 matrix)
    omega = np.linspace(-3.0, 3.0, 1001)
    n_plus_2 = 6
    eye_r = np.zeros((n_plus_2, n_plus_2), dtype=np.complex128)
    eye_r[0, 0] = -1j
    eye_r[-1, -1] = -1j
    u_mat = np.eye(n_plus_2, dtype=np.complex128)
    u_mat[0, 0] = 0.0
    u_mat[-1, -1] = 0.0
    m_mat = np.zeros((n_plus_2, n_plus_2), dtype=np.complex128)
    for i in range(n_plus_2 - 1):
        m_mat[i, i + 1] = m_mat[i + 1, i] = 0.8

    a_batch = m_mat[None, :, :] + omega[:, None, None] * u_mat[None, :, :] + eye_r[None, :, :]
    rhs = np.zeros((len(omega), n_plus_2, 1), dtype=np.complex128)
    rhs[:, 0, 0] = 1.0
    sol = np.linalg.solve(a_batch, rhs)[:, :, 0]
    s11 = 1.0 + 2j * sol[:, 0]
    s21 = -2j * sol[:, -1]

    # Lossless energy conservation: |S11|^2 + |S21|^2 == 1
    power_sum = np.abs(s11) ** 2 + np.abs(s21) ** 2
    assert np.max(np.abs(power_sum - 1.0)) < 1e-12

    # 2. mpmath high-precision sanity
    with mpmath.workdps(50):
        assert abs(mpmath.sin(mpmath.pi)) < mpmath.mpf("1e-45")

    # 3. scikit-rf Network construction
    freqs = np.linspace(1.9e9, 2.1e9, len(omega))
    s_mat = np.zeros((len(omega), 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s11
    s_mat[:, 1, 0] = s21
    s_mat[:, 0, 1] = s21
    s_mat[:, 1, 1] = s11
    ntw = rf.Network(f=freqs, s=s_mat, f_unit="Hz")
    assert ntw.nports == 2
    assert len(ntw.f) == 1001
