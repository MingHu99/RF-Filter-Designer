"""Offline desktop bundle & Tauri packaging readiness self-check tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import _FRONTEND_DIST_DIR, app

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_health_endpoint_ok() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"


def test_offline_spa_static_serving_and_api_404_guard() -> None:
    index_file = _FRONTEND_DIST_DIR / "index.html"
    if not index_file.is_file():
        return

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers.get("content-type", "")
    assert '<div id="root"></div>' in root_res.text

    # Confirm built JS bundle referenced by index.html is served with 200
    match = re.search(r'src="(/assets/[^"]+\.js)"', root_res.text)
    assert match is not None, "Expected built entry JS script tag in dist/index.html"
    asset_res = client.get(match.group(1))
    assert asset_res.status_code == 200

    # Confirm unknown /api/* routes are NOT swallowed by the SPA fallback
    api_404 = client.get("/api/nonexistent-offline-check")
    assert api_404.status_code == 404


def test_tauri_config_and_bundled_resources_exist() -> None:
    tauri_dir = REPO_ROOT / "frontend" / "src-tauri"
    conf_path = tauri_dir / "tauri.conf.json"
    assert conf_path.is_file()

    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    assert conf["identifier"] == "com.rffilterdesigner.desktop"
    csp = conf["app"]["security"]["csp"]
    assert "ipc:" in csp
    assert "http://ipc.localhost" in csp
    assert "127.0.0.1:8000" in csp
    assert "ws://127.0.0.1:8000" in csp

    resources = conf["bundle"]["resources"]
    for rel_src in resources:
        resolved = (tauri_dir / rel_src).resolve()
        assert resolved.exists(), f"Missing Tauri bundled resource: {rel_src} -> {resolved}"

    icons = conf["bundle"].get("icon", [])
    assert "icons/icon.ico" in icons, "Windows Tauri build requires icons/icon.ico in bundle.icon"
    for rel_icon in icons:
        icon_path = (tauri_dir / rel_icon).resolve()
        assert icon_path.is_file(), f"Missing Tauri icon file: {rel_icon} -> {icon_path}"
        raw = icon_path.read_bytes()
        if icon_path.suffix == ".png":
            assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {rel_icon}"
            assert raw[25] == 6, f"Tauri icon PNG must be RGBA (color type 6): {rel_icon}"
        elif icon_path.suffix == ".ico":
            assert raw[:4] == b"\x00\x00\x01\x00", f"Invalid ICO header: {rel_icon}"
            count = int.from_bytes(raw[4:6], "little")
            assert count >= 1, f"ICO must contain at least one icon image: {rel_icon}"
