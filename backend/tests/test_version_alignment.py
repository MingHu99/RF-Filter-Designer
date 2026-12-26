"""Guard tests asserting single-source VERSION alignment across backend, frontend, and Tauri."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.version import APP_VERSION, get_app_version

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_sync_version_module():
    script_path = REPO_ROOT / "scripts" / "sync_version.py"
    spec = importlib.util.spec_from_file_location("sync_version", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_project_manifests_match_root_version() -> None:
    sync_mod = _load_sync_version_module()
    root_ver = sync_mod.read_root_version()
    versions = sync_mod.collect_versions()
    assert len(versions) == 6
    for name, ver in versions.items():
        assert ver == root_ver, f"Manifest version drift in {name}: {ver!r} != {root_ver!r}"
    assert get_app_version() == root_ver
    assert APP_VERSION == root_ver
    assert app.version == root_ver


def test_health_endpoint_exposes_aligned_app_version() -> None:
    sync_mod = _load_sync_version_module()
    root_ver = sync_mod.read_root_version()
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_version"] == root_ver


def test_tauri_windows_config_allows_clean_overwrite_from_legacy_1_0_0_installers() -> None:
    tauri_conf = json.loads(
        (REPO_ROOT / "frontend" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8")
    )
    assert tauri_conf["bundle"]["windows"].get("allowDowngrades") is True
