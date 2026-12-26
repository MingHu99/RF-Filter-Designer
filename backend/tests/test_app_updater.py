"""Unit & route tests for GitHub Releases online update checker and safe installer downloader."""

from __future__ import annotations

import hashlib
import io
import time
import urllib.error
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
    good = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.3.0/RF_Filter_Designer_0.3.0_x64-setup.exe"
    assert app_updater.validate_asset_url(good, repo="MingHu99/RF-Filter-Designer") == good
    cdn = "https://objects.githubusercontent.com/github-production-release-asset/12345"
    assert app_updater.validate_asset_url(cdn, repo="MingHu99/RF-Filter-Designer") == cdn

    with pytest.raises(ValueError, match="HTTPS"):
        app_updater.validate_asset_url("http://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.3.0/a.exe")
    with pytest.raises(ValueError, match="Disallowed"):
        app_updater.validate_asset_url("https://evil.example.com/releases/download/v0.3.0/a.exe")
    with pytest.raises(ValueError, match="must belong"):
        app_updater.validate_asset_url("https://github.com/OtherUser/OtherRepo/releases/download/v0.3.0/a.exe")
    with pytest.raises(ValueError, match="Unsupported"):
        app_updater._sanitize_asset_filename("payload.bat")


def test_install_flavor_aware_asset_recommendation() -> None:
    assets = [
        {
            "name": "RF_Filter_Designer_v0.4.0_Portable_win64.zip",
            "size_bytes": 80_000_000,
            "download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF_Filter_Designer_v0.4.0_Portable_win64.zip",
            "kind": "portable_zip",
            "downloadable": True,
            "sha256": None,
        },
        {
            "name": "RF.Filter.Designer_0.4.0_x64_en-US.msi",
            "size_bytes": 88_000_000,
            "download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF.Filter.Designer_0.4.0_x64_en-US.msi",
            "kind": "msi",
            "downloadable": True,
            "sha256": None,
        },
        {
            "name": "RF.Filter.Designer_0.4.0_x64-setup.exe",
            "size_bytes": 62_000_000,
            "download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF.Filter.Designer_0.4.0_x64-setup.exe",
            "kind": "nsis_exe",
            "downloadable": True,
            "sha256": None,
        },
    ]
    assert app_updater._select_recommended_asset(assets, install_flavor="portable")["kind"] == "portable_zip"
    assert app_updater._select_recommended_asset(assets, install_flavor="desktop_msi")["kind"] == "msi"
    assert app_updater._select_recommended_asset(assets, install_flavor="desktop_nsis")["kind"] == "nsis_exe"


def test_check_update_api_with_mocked_github_releases_and_offline_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    monkeypatch.setenv("RF_INSTALL_FLAVOR", "desktop_nsis")

    sample_sha = "a" * 64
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
            "tag_name": "v0.4.0",
            "name": "RF Filter Designer v0.4.0",
            "draft": False,
            "prerelease": False,
            "published_at": "2026-12-27T08:00:00Z",
            "html_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/tag/v0.4.0",
            "body": "## Highlights\n- Unified versioning",
            "assets": [
                {
                    "name": "RF_Filter_Designer_v0.4.0_Portable_win64.zip",
                    "size": 85_000_000,
                    "browser_download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF_Filter_Designer_v0.4.0_Portable_win64.zip",
                },
                {
                    "name": "RF_Filter_Designer_0.4.0_x64-setup.exe",
                    "size": 92_000_000,
                    "digest": f"sha256:{sample_sha}",
                    "browser_download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF_Filter_Designer_0.4.0_x64-setup.exe",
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
    assert data["latest_release"]["tag_name"] == "v0.4.0"
    assert data["latest_release"]["recommended_asset"]["kind"] == "nsis_exe"
    assert data["latest_release"]["recommended_asset"]["sha256"] == sample_sha
    assert data["cached"] is False

    # Second call without force uses TTL cache
    r_cached = client.get("/api/v1/app/update/check?force=false&include_prerelease=true")
    assert r_cached.status_code == 200
    assert r_cached.json()["data"]["cached"] is True

    # Offline network error returns clean 200 status="offline" with stale disk cache preserved
    def _raise_offline(_repo: str, **_kw: Any) -> list[dict[str, Any]]:
        raise OSError("Name or service not known")

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", _raise_offline)
    r_off = client.get("/api/v1/app/update/check?force=true&include_prerelease=true")
    assert r_off.status_code == 200
    off_data = r_off.json()["data"]
    assert off_data["status"] == "offline"
    assert off_data["stale_cache"] is True
    assert off_data["latest_release"]["tag_name"] == "v0.4.0"

    # Download route rejects disallowed host with HTTP 422
    r_bad_dl = client.post(
        "/api/v1/app/update/download",
        json={"asset_url": "https://evil.example.com/a.exe", "asset_name": "a.exe"},
    )
    assert r_bad_dl.status_code == 422


def test_rate_limit_403_and_429_triggers_web_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()

    def _raise_403(_repo: str, **_kw: Any) -> list[dict[str, Any]]:
        raise urllib.error.HTTPError(
            url="https://api.github.com/repos/MingHu99/RF-Filter-Designer/releases",
            code=403,
            msg="rate limit exceeded",
            hdrs={"Retry-After": "120"},  # type: ignore[arg-type]
            fp=None,
        )

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", _raise_403)
    monkeypatch.setattr(
        app_updater,
        "_fetch_github_releases_web_fallback",
        lambda _repo, **_kw: [
            {
                "tag_name": "v0.4.0",
                "name": "RF Filter Designer v0.4.0",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-27T08:00:00Z",
                "html_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/tag/v0.4.0",
                "body": "Fallback release notes",
                "assets": [],
                "_needs_web_assets": True,
            }
        ],
    )
    monkeypatch.setattr(
        app_updater,
        "_fetch_expanded_assets_web",
        lambda _repo, _tag, **_kw: [
            {
                "name": "RF_Filter_Designer_0.4.0_x64-setup.exe",
                "size": 64_000_000,
                "browser_download_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/RF_Filter_Designer_0.4.0_x64-setup.exe",
                "digest": None,
            }
        ],
    )

    res = app_updater.check_github_release_update(force=True, include_prerelease=False, current_version="0.3.0")
    assert res["status"] == "update_available"
    assert res["source"] == "github_web_fallback"
    assert res["has_update"] is True
    assert res["latest_release"]["tag_name"] == "v0.4.0"
    assert len(res["latest_release"]["assets"]) == 1


def test_etag_304_reuses_persisted_disk_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()

    def _first_fetch(_repo: str, **kw: Any) -> list[dict[str, Any]]:
        if kw.get("meta_out") is not None:
            kw["meta_out"]["etag"] = 'W/"etag-v040"'
        return [
            {
                "tag_name": "v0.4.0",
                "name": "v0.4.0",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-27T08:00:00Z",
                "html_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/tag/v0.4.0",
                "body": "ok",
                "assets": [],
            }
        ]

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", _first_fetch)
    res1 = app_updater.check_github_release_update(force=True, include_prerelease=False, current_version="0.3.0")
    assert res1["has_update"] is True

    # Simulate process restart (empty memory cache + expired disk TTL) and HTTP 304 Not Modified
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()
    disk_data = app_updater._load_disk_cache()
    for v in disk_data.values():
        v["fetched_at_epoch"] = 0.0
    app_updater._save_disk_cache(disk_data)

    seen_etag: list[str | None] = []

    def _not_modified(_repo: str, **kw: Any) -> list[dict[str, Any]]:
        seen_etag.append(kw.get("etag"))
        raise app_updater._GitHubNotModifiedError()

    monkeypatch.setattr(app_updater, "_fetch_github_releases_json", _not_modified)
    res2 = app_updater.check_github_release_update(force=False, include_prerelease=False, current_version="0.3.0")
    assert seen_etag == ['W/"etag-v040"']
    assert res2["cached"] is True
    assert res2["latest_release"]["tag_name"] == "v0.4.0"


class _FakeHttpResponse:
    def __init__(self, payload: bytes, content_length: int | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = {"Content-Length": str(content_length)} if content_length is not None else {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _wait_download_done(dl_id: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = app_updater.get_release_download_status(dl_id)
        if st["status"] in ("downloaded", "failed"):
            return st
        time.sleep(0.02)
    raise AssertionError("Download worker timed out")


def test_download_verifies_sha256_and_rejects_truncation_or_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    payload = b"MZ-valid-installer-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    url = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/setup.exe"

    class _FakeOpener:
        def __init__(self, resp_factory: Any) -> None:
            self._factory = resp_factory

        def open(self, _req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
            return self._factory()

    # 1. Valid payload + matching SHA-256 -> succeeds with sha256_verified=True
    monkeypatch.setattr(
        app_updater.urllib.request,
        "build_opener",
        lambda *_a, **_kw: _FakeOpener(lambda: _FakeHttpResponse(payload, content_length=len(payload))),
    )
    job_ok = app_updater.start_release_asset_download(
        asset_url=url,
        asset_name="setup.exe",
        expected_sha256=f"sha256:{good_sha}",
        expected_size_bytes=len(payload),
    )
    done_ok = _wait_download_done(job_ok["download_id"])
    assert done_ok["status"] == "downloaded"
    assert done_ok["sha256"] == good_sha
    assert done_ok["sha256_verified"] is True
    assert Path(done_ok["saved_path"]).read_bytes() == payload

    # 2. Mismatched SHA-256 -> fails and never commits tampered file
    job_bad_sha = app_updater.start_release_asset_download(
        asset_url=url,
        asset_name="tampered.exe",
        expected_sha256="0" * 64,
    )
    done_bad_sha = _wait_download_done(job_bad_sha["download_id"])
    assert done_bad_sha["status"] == "failed"
    assert "SHA-256" in str(done_bad_sha["error"])
    assert not (tmp_path / "updates" / "tampered.exe").exists()

    # 3. Truncated stream (Content-Length > actual bytes) -> fails cleanly
    monkeypatch.setattr(
        app_updater.urllib.request,
        "build_opener",
        lambda *_a, **_kw: _FakeOpener(lambda: _FakeHttpResponse(payload, content_length=len(payload) + 100)),
    )
    job_trunc = app_updater.start_release_asset_download(
        asset_url=url,
        asset_name="truncated.exe",
    )
    done_trunc = _wait_download_done(job_trunc["download_id"])
    assert done_trunc["status"] == "failed"
    assert "不完整" in str(done_trunc["error"])
    assert not (tmp_path / "updates" / "truncated.exe").exists()


def test_launch_downloaded_installer_rejects_outside_updates_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    outside = tmp_path / "escape.exe"
    outside.write_bytes(b"MZ")
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS["upd_bad"] = {
            "download_id": "upd_bad",
            "asset_name": "escape.exe",
            "asset_url": "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/escape.exe",
            "status": "downloaded",
            "bytes_downloaded": 2,
            "total_bytes": 2,
            "percent": 100.0,
            "saved_path": str(outside),
            "error": None,
        }
    with pytest.raises(ValueError, match="受控更新目录边界"):
        app_updater.launch_downloaded_installer("upd_bad")
