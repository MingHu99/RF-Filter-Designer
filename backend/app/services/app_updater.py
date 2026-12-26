"""GitHub Releases online update checker, safe installer downloader, and SemVer comparator.

All network requests stay strictly on the local FastAPI backend (keeping Tauri's CSP locked to
localhost) with strict HTTPS host allowlists, redirect validation, extension allowlists, and
atomic `.part` file writes inside `<exports_dir>/updates/`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from app.runtime_paths import get_exports_dir

APP_VERSION = (os.environ.get("RF_APP_VERSION") or "0.2.0").strip() or "0.2.0"
DEFAULT_UPDATE_REPO = (
    (os.environ.get("RF_UPDATE_REPO") or "MingHu99/RF-Filter-Designer").strip()
    or "MingHu99/RF-Filter-Designer"
)

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SEMVER_RE = re.compile(
    r"^[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)
_ALLOWED_ASSET_EXTS = frozenset({".exe", ".msi", ".zip"})
_MAX_ASSET_BYTES = 512 * 1024 * 1024  # 512 MiB hard safety cap
_CACHE_TTL_S = 300.0

_CACHE_LOCK = threading.Lock()
_CHECK_CACHE: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}

_DL_LOCK = threading.Lock()
_DOWNLOAD_JOBS: dict[str, dict[str, Any]] = {}


def parse_semver(raw: str) -> tuple[tuple[int, int, int], tuple[tuple[int, int | str], ...]] | None:
    """Parse a SemVer tag such as `v0.1.0-beta`, `0.2.0-dev`, or `v1.2.3`.

    Returns `((major, minor, patch), prerelease_tokens)` where empty `prerelease_tokens`
    represents a final stable release (which sorts higher than any pre-release of the same
    major.minor.patch).
    """
    text = (raw or "").strip()
    m = _SEMVER_RE.match(text)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    pre_raw = m.group(4)
    if not pre_raw:
        return (major, minor, patch), ()
    tokens: list[tuple[int, int | str]] = []
    for part in pre_raw.split("."):
        if part.isdigit():
            tokens.append((0, int(part)))
        else:
            # Give `dev` lowest ordering among common pre-release channels
            low = part.lower()
            rank = {"dev": "0_dev", "alpha": "1_alpha", "beta": "2_beta", "rc": "3_rc"}.get(low, f"4_{low}")
            tokens.append((1, rank))
    return (major, minor, patch), tuple(tokens)


def compare_semver(a: str, b: str) -> int:
    """Compare two SemVer strings. Returns -1 if a < b, 0 if equal, +1 if a > b."""
    pa = parse_semver(a)
    pb = parse_semver(b)
    if pa is None and pb is None:
        return 0
    if pa is None:
        return -1
    if pb is None:
        return 1
    core_a, pre_a = pa
    core_b, pre_b = pb
    if core_a != core_b:
        return 1 if core_a > core_b else -1
    # Same major.minor.patch: final release (empty pre) > any pre-release
    if not pre_a and not pre_b:
        return 0
    if not pre_a:
        return 1
    if not pre_b:
        return -1
    for ta, tb in zip(pre_a, pre_b, strict=False):
        if ta != tb:
            return 1 if ta > tb else -1
    if len(pre_a) != len(pre_b):
        return 1 if len(pre_a) > len(pre_b) else -1
    return 0


def is_newer_version(remote_tag: str, current_version: str = APP_VERSION) -> bool:
    """Return True strictly when `remote_tag` is newer than `current_version`."""
    return compare_semver(remote_tag, current_version) > 0


def _validate_repo(repo: str) -> str:
    clean = (repo or DEFAULT_UPDATE_REPO).strip()
    if not _REPO_RE.match(clean):
        raise ValueError(f"Invalid GitHub repository format: {clean!r}")
    return clean


def _classify_asset_kind(filename: str) -> Literal["nsis_exe", "msi", "portable_zip", "other"]:
    low = (filename or "").lower()
    if low.endswith(".exe"):
        return "nsis_exe"
    if low.endswith(".msi"):
        return "msi"
    if low.endswith(".zip"):
        return "portable_zip"
    return "other"


def _sanitize_asset_filename(filename: str) -> str:
    base = Path(filename or "").name.strip()
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    ext = Path(clean).suffix.lower()
    if not clean or ext not in _ALLOWED_ASSET_EXTS:
        raise ValueError(
            f"Unsupported update installer filename {filename!r}; allowed extensions: {sorted(_ALLOWED_ASSET_EXTS)}"
        )
    return clean


def validate_asset_url(url: str, *, repo: str = DEFAULT_UPDATE_REPO) -> str:
    """Ensure update download URL is strictly HTTPS on allowed GitHub release hosts."""
    clean_repo = _validate_repo(repo)
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme != "https":
        raise ValueError("Update download URL must use HTTPS.")
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError(f"Disallowed update download host: {host!r}")
    if host == "github.com":
        expected_prefix = f"/{clean_repo.lower()}/releases/download/"
        if not parsed.path.lower().startswith(expected_prefix):
            raise ValueError(f"GitHub download URL must belong to {clean_repo}/releases/download/.")
    return parsed.geturl()


class _SafeGitHubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that enforces the exact GitHub HTTPS host allowlist on every hop."""

    def __init__(self, repo: str) -> None:
        super().__init__()
        self._repo = repo

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        validate_asset_url(newurl, repo=self._repo)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _select_recommended_asset(assets: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not assets:
        return None
    priority = {"nsis_exe": 0, "msi": 1, "portable_zip": 2, "other": 3}
    ranked = sorted(
        (a for a in assets if a["kind"] in ("nsis_exe", "msi", "portable_zip")),
        key=lambda a: (priority.get(str(a["kind"]), 9), -int(a.get("size_bytes", 0))),
    )
    return ranked[0] if ranked else assets[0]


def _normalize_release(rel: dict[str, Any], repo: str) -> dict[str, Any]:
    assets_out: list[dict[str, Any]] = []
    for raw_a in rel.get("assets") or []:
        if not isinstance(raw_a, dict):
            continue
        name = str(raw_a.get("name") or "").strip()
        dl_url = str(raw_a.get("browser_download_url") or "").strip()
        if not name or not dl_url:
            continue
        kind = _classify_asset_kind(name)
        try:
            safe_url = validate_asset_url(dl_url, repo=repo)
        except ValueError:
            continue
        assets_out.append(
            {
                "name": name,
                "size_bytes": max(0, int(raw_a.get("size") or 0)),
                "download_url": safe_url,
                "kind": kind,
                "downloadable": Path(name).suffix.lower() in _ALLOWED_ASSET_EXTS,
            }
        )
    return {
        "tag_name": str(rel.get("tag_name") or "").strip(),
        "name": str(rel.get("name") or rel.get("tag_name") or "").strip(),
        "published_at": str(rel.get("published_at") or rel.get("created_at") or ""),
        "html_url": str(rel.get("html_url") or f"https://github.com/{repo}/releases"),
        "prerelease": bool(rel.get("prerelease", False)),
        "body": str(rel.get("body") or ""),
        "assets": assets_out,
        "recommended_asset": _select_recommended_asset(assets_out),
    }


def _fetch_github_releases_json(repo: str, *, timeout_s: float = 6.0) -> list[dict[str, Any]]:
    api_url = f"https://api.github.com/repos/{repo}/releases?per_page=10"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"RF-Filter-Designer-Updater/{APP_VERSION}",
    }
    tok = (os.environ.get("RF_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(api_url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Unexpected GitHub Releases API payload.")
    return [item for item in parsed if isinstance(item, dict)]


def check_github_release_update(
    *,
    force: bool = False,
    include_prerelease: bool = True,
    current_version: str = APP_VERSION,
    repo: str = DEFAULT_UPDATE_REPO,
) -> dict[str, Any]:
    """Query GitHub Releases for a newer version with TTL caching and graceful offline handling."""
    clean_repo = _validate_repo(repo)
    cache_key = (clean_repo, bool(include_prerelease))
    now = time.monotonic()

    if not force:
        with _CACHE_LOCK:
            cached = _CHECK_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _CACHE_TTL_S:
                res = dict(cached[1])
                res["cached"] = True
                res["current_version"] = current_version
                if res.get("latest_release"):
                    has_upd = is_newer_version(str(res["latest_release"]["tag_name"]), current_version)
                    res["has_update"] = has_upd
                    res["status"] = "update_available" if has_upd else "up_to_date"
                return res

    checked_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    releases_url = f"https://github.com/{clean_repo}/releases"
    try:
        raw_releases = _fetch_github_releases_json(clean_repo)
    except urllib.error.HTTPError as exc:
        detail = (
            "GitHub API 访问频率受限 (HTTP 403)，请稍后再试或直接访问 GitHub Releases 页面。"
            if exc.code == 403
            else f"GitHub Releases 查询返回 HTTP {exc.code}"
        )
        return {
            "current_version": current_version,
            "repo": clean_repo,
            "releases_url": releases_url,
            "status": "offline",
            "has_update": False,
            "include_prerelease": bool(include_prerelease),
            "latest_release": None,
            "checked_at": checked_at,
            "cached": False,
            "error": detail,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "current_version": current_version,
            "repo": clean_repo,
            "releases_url": releases_url,
            "status": "offline",
            "has_update": False,
            "include_prerelease": bool(include_prerelease),
            "latest_release": None,
            "checked_at": checked_at,
            "cached": False,
            "error": f"无法连接 GitHub 远程仓库（当前离线或网络受限）：{exc}",
        }

    candidates = [
        r
        for r in raw_releases
        if not r.get("draft", False)
        and (include_prerelease or not r.get("prerelease", False))
        and str(r.get("tag_name") or "").strip()
    ]
    if not candidates:
        out: dict[str, Any] = {
            "current_version": current_version,
            "repo": clean_repo,
            "releases_url": releases_url,
            "status": "no_releases",
            "has_update": False,
            "include_prerelease": bool(include_prerelease),
            "latest_release": None,
            "checked_at": checked_at,
            "cached": False,
            "error": None,
        }
        with _CACHE_LOCK:
            _CHECK_CACHE[cache_key] = (now, dict(out))
        return out

    # Pick highest SemVer release among non-draft candidates
    best_raw = candidates[0]
    for item in candidates[1:]:
        if compare_semver(str(item.get("tag_name") or ""), str(best_raw.get("tag_name") or "")) > 0:
            best_raw = item

    latest = _normalize_release(best_raw, clean_repo)
    has_upd = is_newer_version(latest["tag_name"], current_version)
    result: dict[str, Any] = {
        "current_version": current_version,
        "repo": clean_repo,
        "releases_url": releases_url,
        "status": "update_available" if has_upd else "up_to_date",
        "has_update": has_upd,
        "include_prerelease": bool(include_prerelease),
        "latest_release": latest,
        "checked_at": checked_at,
        "cached": False,
        "error": None,
    }
    with _CACHE_LOCK:
        _CHECK_CACHE[cache_key] = (now, dict(result))
    return result


def get_updates_download_dir() -> Path:
    """Return `<exports_dir>/updates`, creating it if needed."""
    d = get_exports_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def start_release_asset_download(
    *,
    asset_url: str,
    asset_name: str,
    repo: str = DEFAULT_UPDATE_REPO,
) -> dict[str, Any]:
    """Start a validated background download of a GitHub Release installer into `<exports_dir>/updates/`."""
    clean_repo = _validate_repo(repo)
    safe_url = validate_asset_url(asset_url, repo=clean_repo)
    safe_name = _sanitize_asset_filename(asset_name)
    out_dir = get_updates_download_dir()
    final_path = out_dir / safe_name

    dl_id = f"upd_{uuid.uuid4().hex[:10]}"
    job_state: dict[str, Any] = {
        "download_id": dl_id,
        "asset_name": safe_name,
        "asset_url": safe_url,
        "status": "downloading",
        "bytes_downloaded": 0,
        "total_bytes": 0,
        "percent": 0.0,
        "saved_path": str(final_path),
        "error": None,
    }
    with _DL_LOCK:
        _DOWNLOAD_JOBS[dl_id] = dict(job_state)

    def _worker() -> None:
        part_path = out_dir / f".{safe_name}.{dl_id}.part"
        try:
            opener = urllib.request.build_opener(_SafeGitHubRedirectHandler(clean_repo))
            req = urllib.request.Request(
                safe_url,
                headers={"User-Agent": f"RF-Filter-Designer-Updater/{APP_VERSION}"},
                method="GET",
            )
            with opener.open(req, timeout=30.0) as resp:  # noqa: S310
                cl_raw = resp.headers.get("Content-Length")
                total_b = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else 0
                if total_b > _MAX_ASSET_BYTES:
                    raise ValueError(f"Installer exceeds safety size cap ({_MAX_ASSET_BYTES} bytes).")
                with _DL_LOCK:
                    _DOWNLOAD_JOBS[dl_id]["total_bytes"] = total_b

                written = 0
                with part_path.open("wb") as fp:
                    while True:
                        chunk = resp.read(128 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > _MAX_ASSET_BYTES:
                            raise ValueError("Installer download exceeded 512 MiB safety cap.")
                        fp.write(chunk)
                        pct = round(min(100.0, 100.0 * written / total_b), 1) if total_b > 0 else 0.0
                        with _DL_LOCK:
                            _DOWNLOAD_JOBS[dl_id]["bytes_downloaded"] = written
                            _DOWNLOAD_JOBS[dl_id]["percent"] = pct

            os.replace(part_path, final_path)
            with _DL_LOCK:
                _DOWNLOAD_JOBS[dl_id]["status"] = "downloaded"
                _DOWNLOAD_JOBS[dl_id]["bytes_downloaded"] = written
                if _DOWNLOAD_JOBS[dl_id]["total_bytes"] <= 0:
                    _DOWNLOAD_JOBS[dl_id]["total_bytes"] = written
                _DOWNLOAD_JOBS[dl_id]["percent"] = 100.0
                _DOWNLOAD_JOBS[dl_id]["saved_path"] = str(final_path)
        except Exception as exc:  # noqa: BLE001
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            with _DL_LOCK:
                _DOWNLOAD_JOBS[dl_id]["status"] = "failed"
                _DOWNLOAD_JOBS[dl_id]["error"] = str(exc)

    threading.Thread(target=_worker, name=f"rf-updater-{dl_id}", daemon=True).start()
    return dict(job_state)


def get_release_download_status(download_id: str) -> dict[str, Any]:
    """Return a snapshot of a background release download job."""
    clean = (download_id or "").strip()
    with _DL_LOCK:
        rec = _DOWNLOAD_JOBS.get(clean)
        if rec is None:
            raise FileNotFoundError(f"Update download job '{clean}' not found.")
        return dict(rec)


def launch_downloaded_installer(download_id: str, *, reveal_only: bool = False) -> dict[str, Any]:
    """Launch a verified downloaded installer or reveal it in the OS file manager."""
    rec = get_release_download_status(download_id)
    if rec.get("status") != "downloaded":
        raise ValueError("安装包尚未下载完成，无法启动。")
    target = Path(str(rec["saved_path"]))
    updates_root = get_updates_download_dir().resolve()
    if target.is_symlink() or not target.is_file():
        raise FileNotFoundError("已下载的安装包文件不存在。")
    resolved = target.resolve()
    if not resolved.is_relative_to(updates_root):
        raise ValueError("安装包路径超出受控更新目录边界。")
    if resolved.suffix.lower() not in _ALLOWED_ASSET_EXTS:
        raise ValueError(f"禁止启动非白名单后缀文件: {resolved.suffix}")

    if os.name == "nt":
        if reveal_only or resolved.suffix.lower() == ".zip":
            subprocess.Popen(  # noqa: S603
                ["explorer.exe", f"/select,{resolved}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return {
                "launched": True,
                "mode": "reveal",
                "saved_path": str(resolved),
                "message": f"已在资源管理器中定位更新包：{resolved.name}",
            }
        os.startfile(str(resolved))  # noqa: S606
        return {
            "launched": True,
            "mode": "installer",
            "saved_path": str(resolved),
            "message": f"已启动安装向导：{resolved.name}（安装前可先关闭当前窗口以确保平滑覆盖）",
        }

    return {
        "launched": False,
        "mode": "manual",
        "saved_path": str(resolved),
        "message": f"已下载至 {resolved}，请手动打开安装。",
    }
