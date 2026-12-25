"""Regression tests for per-launch ephemeral API token authentication & production hardening."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import app


def test_api_token_enforced_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    """When RF_API_TOKEN is set, /api/* requires X-RF-Auth while /api/health stays open and docs 404."""
    secret = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    monkeypatch.setenv("RF_API_TOKEN", secret)

    client = TestClient(app)

    # Readiness probe stays open for desktop host watchdog
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Interactive Swagger/OpenAPI schema endpoints are hidden
    for doc_path in ("/docs", "/redoc", "/openapi.json"):
        doc_resp = client.get(doc_path)
        assert doc_resp.status_code == 404, f"{doc_path} must return 404 when RF_API_TOKEN is set"

    # Protected API routes reject missing or wrong token
    r_missing = client.get("/api/benchmarks")
    assert r_missing.status_code == 401

    r_wrong = client.get("/api/benchmarks", headers={"X-RF-Auth": "wrong-token"})
    assert r_wrong.status_code == 401

    # Valid X-RF-Auth succeeds
    r_ok = client.get("/api/benchmarks", headers={"X-RF-Auth": secret})
    assert r_ok.status_code == 200
    assert isinstance(r_ok.json(), list)
    assert len(r_ok.json()) > 0


def test_ws_tune_enforces_api_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """WebSocket /ws/tune rejects unauthenticated clients when RF_API_TOKEN is set."""
    secret = "ffeeddccbbaa99887766554433221100"
    monkeypatch.setenv("RF_API_TOKEN", secret)

    client = TestClient(app)

    # Missing token must be rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/tune"):
            pass

    # Wrong token must be rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/tune?token=bad"):
            pass

    # Valid query token connects and answers ping
    with client.websocket_connect(f"/ws/tune?token={secret}") as ws:
        ws.send_json({"type": "ping", "client_ts": 1234.5})
        reply = ws.receive_json()
        assert reply["type"] == "pong"
        assert reply["client_ts"] == 1234.5


def test_dev_mode_without_token_remains_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """When RF_API_TOKEN is unset (dev mode), API and WebSocket work without auth headers."""
    monkeypatch.delenv("RF_API_TOKEN", raising=False)
    monkeypatch.delenv("RF_DISABLE_DOCS", raising=False)

    client = TestClient(app)
    resp = client.get("/api/benchmarks")
    assert resp.status_code == 200
    with client.websocket_connect("/ws/tune") as ws:
        ws.send_json({"type": "ping", "client_ts": 42.0})
        reply = ws.receive_json()
        assert reply["type"] == "pong"
