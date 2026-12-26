"""Unit & route tests for GitHub Releases online update checker and safe installer downloader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import app_updater


def test_semver_comparison_and_prerelease_ordering() -> None:
    assert app_updater.compare_semver("v0.1.0-alpha", "v0.1.0-beta") < 0
    assert app_updater.compare_semver("v0.1.0-beta", "v0.1.0") < 0
    assert app_updater.compare_semver("v0.1.0", "0.2.0-dev") < 0
    assert app_updater.compare_semver("0.2.0-dev", "v0.2.0-beta") < 0
    assert app_updater.compare_semver("v0.2.0-beta", "v0.2.0") < 0
    assert app_updater.compare_semver("v0.2.0", "0.2.0") == 0
    assert app_updater.is_newer_version("v0.2.0", "0.2.0-dev") is True
    assert app_updater.is_newer_version("v0.1.0-beta", "0.2.0-dev") is False


def test_asset_url_and_filename_ssrf_guards() -> None:
    good = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.2.0/RF_Filter_Designer_0.2.0_x64-setup.exe"
    assert app_updater.validate_asset_url(good, repo="MingHu99/RF-Filter-Designer") == good
    cdn = "https://objects.githubusercontent.com/github-production-release-asset/12345"
    assert app_updater.validate_asset_url(cdn, repo="MingHu99/RF-Filter-Designer") == cdn

    with pytest.raises(ValueError, match="HTTPS"):
        app_updater.validate_asset_url("http://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.2.0/a.exe")
    with pytest.raises(ValueError, match="Disallowed"):
        app_updater.validate_asset_url("https://evil.example.com/releases/download/v0.2.0/a.exe")
    with pytest.raises(ValueError, match="must belong"):
        app_updater.validate_asset_url("https://github.com/OtherUser/OtherRepo/releases/download/v0.2.0/a.exe")
    with pytest.raises(ValueError, match="Unsupported"):
        app_updater._sanitize_asset_filename("payload.bat")


def test_check_update_api_with_mocked_github_releases_and_offline_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_releases: list[dict[str, Any]] = [
        {
            "tag_name": "v0.1.0-beta",
            "name": "v0.1.0-beta",
            "draft": False,
            "prerelease": True,
            "published_at": "2026-12-25T10:00:00Z",
            "html_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/tag/v0.1.0-beta",
            "body": "Initial beta release",
            "assets": [],
        },
        {
            "tag_name": "v0.3.0",
            "name": "RF Filter Designer v0.3.0",
            "draft": False,
            "prerelease": False,
            "published_at": "2026-12-26T08:00:00Z",
            "html_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/tag/v0.3.0",
            "body": "## Highlights\n- Round 4 CAD & WebGL hardening",
            "assets": [
                {
                    "name": "RF_Filter_Designer_0.3.0_x64_portable.zip",
                    "size": 85_000_000,
                    "browser_download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.3.0/RF_Filter_Designer_0.3.0_x64_portable.zip",
                },
                {
                    "name": "RF_Filter_Designer_0.3.0_x64-setup.exe",
                    "size": 92_000_000,
                    "browser_download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.3.0/RF_Filter_Designer_0.3.0_x64-setup.exe",
                },
            ],
        },
    ]

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", lambda _repo, **_kw: sample_releases)
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()

    client = TestClient(app)
    r = client.get("/api/v1/app/update/check?force=true&include_prerelease=true")
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["status"] == "update_available"
    assert data["has_update"] is True
    assert data["latest_release"]["tag_name"] == "v0.3.0"
    assert data["latest_release"]["recommended_asset"]["kind"] == "nsis_exe"
    assert data["cached"] is False

    # Second call without force uses TTL cache
    r_cached = client.get("/api/v1/app/update/check?force=false&include_prerelease=true")
    assert r_cached.status_code == 200
    assert r_cached.json()["data"]["cached"] is True

    # Offline network error returns clean 200 status="offline" (never HTTP 500)
    def _raise_offline(_repo: str, **_kw: Any) -> list[dict[str, Any]]:
        raise OSError("Name or service not known")

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", _raise_offline)
    r_off = client.get("/api/v1/app/update/check?force=true&include_prerelease=true")
    assert r_off.status_code == 200
    assert r_off.json()["data"]["status"] == "offline"
    assert r_off.json()["data"]["has_update"] is False

    # Download route rejects disallowed host with HTTP 422
    r_bad_dl = client.post(
        "/api/v1/app/update/download",
        json={"asset_url": "https://evil.example.com/a.exe", "asset_name": "a.exe"},
    )
    assert r_bad_dl.status_code == 422


def test_launch_downloaded_installer_rejects_outside_updates_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    outside = tmp_path / "escape.exe"
    outside.write_bytes(b"MZ")
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS["upd_bad"] = {
            "download_id": "upd_bad",
            "asset_name": "escape.exe",
            "asset_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.3.0/escape.exe",
            "status": "downloaded",
            "bytes_downloaded": 2,
            "total_bytes": 2,
            "percent": 100.0,
            "saved_path": str(outside),
            "error": None,
        }
    with pytest.raises(ValueError, match="受控更新目录边界"):
        app_updater.launch_downloaded_installer("upd_bad")
