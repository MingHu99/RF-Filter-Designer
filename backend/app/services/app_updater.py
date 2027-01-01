"""GitHub Releases online update checker, safe installer downloader, and SemVer comparator.

All network requests stay strictly on the local FastAPI backend (keeping Tauri's CSP locked to
localhost) with strict HTTPS host allowlists, redirect validation, extension allowlists,
Content-Length + SHA-256 integrity checks, disk ETag caching, HTTP 403/429 web fallback,
and atomic `.part` file writes inside `<exports_dir>/updates/`.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from app.runtime_paths import get_exports_dir, is_frozen_bundle
from app.version import APP_VERSION as APP_VERSION  # noqa: F401
from app.version import get_app_version

DEFAULT_UPDATE_REPO = (
    (os.environ.get("RF_UPDATE_REPO") or "MingHu99/RF-Filter-Designer").strip()
    or "MingHu99/RF-Filter-Designer"
)

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_SEMVER_RE = re.compile(
    r"^[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)
_SHA256_RE = re.compile(r"^(?:sha256:)?([0-9a-fA-F]{64})$")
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
_MAX_DOWNLOAD_JOBS = 32  # bound in-memory job history to prevent unbounded growth
_HASH_CHUNK_BYTES = 1024 * 1024
_CACHE_TTL_S = 300.0
_MAX_BACKOFF_S = 3600.0

_CACHE_LOCK = threading.Lock()
_CHECK_CACHE: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}

_DL_LOCK = threading.Lock()
_DOWNLOAD_JOBS: dict[str, dict[str, Any]] = {}

InstallFlavor = Literal["desktop_nsis", "desktop_msi", "portable", "dev"]


def detect_install_flavor() -> InstallFlavor:
    """Detect whether the current process is running as NSIS, MSI, Portable, or dev."""
    explicit = (os.environ.get("RF_INSTALL_FLAVOR") or "").strip().lower()
    if explicit in ("desktop_nsis", "desktop_msi", "portable", "dev"):
        return explicit  # type: ignore[return-value]
    if is_frozen_bundle():
        exe_dir = Path(sys.executable).resolve().parent
        if os.environ.get("RF_PORTABLE_MODE") == "1" or (exe_dir / ".portable").exists():
            return "portable"
        if (exe_dir / "uninstall.exe").is_file():
            return "desktop_nsis"
        return "desktop_msi"
    if os.environ.get("RF_OFFLINE_DESKTOP") == "1":
        return "desktop_nsis"
    return "dev"


def parse_semver(raw: str) -> tuple[tuple[int, int, int], tuple[tuple[int, int | str], ...]] | None:
    """Parse a SemVer tag such as `v0.1.0-beta`, `0.3.0-dev`, or `v1.2.3`.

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
            low = part.lower()
            rank = {"dev": "0_dev", "alpha": "1_alpha", "beta": "2_beta", "rc": "3_rc"}.get(
                low, f"4_{low}"
            )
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


def is_newer_version(remote_tag: str, current_version: str | None = None) -> bool:
    """Return True strictly when `remote_tag` is newer than `current_version`."""
    cur = current_version if current_version is not None else get_app_version()
    return compare_semver(remote_tag, cur) > 0


def _validate_repo(repo: str) -> str:
    clean = (repo or DEFAULT_UPDATE_REPO).strip()
    if not _REPO_RE.match(clean):
        raise ValueError(f"Invalid GitHub repository format: {clean!r}")
    return clean


def _parse_sha256_digest(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _SHA256_RE.match(str(raw).strip())
    return m.group(1).lower() if m else None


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


def _select_recommended_asset(
    assets: list[dict[str, Any]],
    install_flavor: InstallFlavor | None = None,
) -> dict[str, Any] | None:
    if not assets:
        return None
    flavor = install_flavor or detect_install_flavor()
    if flavor == "portable":
        priority = {"portable_zip": 0, "nsis_exe": 1, "msi": 2, "other": 3}
    elif flavor == "desktop_msi":
        priority = {"msi": 0, "nsis_exe": 1, "portable_zip": 2, "other": 3}
    else:
        priority = {"nsis_exe": 0, "msi": 1, "portable_zip": 2, "other": 3}
    ranked = sorted(
        (a for a in assets if a["kind"] in ("nsis_exe", "msi", "portable_zip")),
        key=lambda a: (priority.get(str(a["kind"]), 9), -int(a.get("size_bytes", 0))),
    )
    return ranked[0] if ranked else assets[0]


def _normalize_release(
    rel: dict[str, Any],
    repo: str,
    *,
    install_flavor: InstallFlavor | None = None,
) -> dict[str, Any]:
    assets_out: list[dict[str, Any]] = []
    for raw_a in rel.get("assets") or []:
        if not isinstance(raw_a, dict):
            continue
        name = str(raw_a.get("name") or "").strip()
        dl_url = str(raw_a.get("browser_download_url") or raw_a.get("download_url") or "").strip()
        if not name or not dl_url:
            continue
        kind = _classify_asset_kind(name)
        try:
            safe_url = validate_asset_url(dl_url, repo=repo)
        except ValueError:
            continue
        sha256_hex = _parse_sha256_digest(raw_a.get("digest") or raw_a.get("sha256"))
        assets_out.append(
            {
                "name": name,
                "size_bytes": max(0, int(raw_a.get("size") or raw_a.get("size_bytes") or 0)),
                "download_url": safe_url,
                "kind": kind,
                "downloadable": Path(name).suffix.lower() in _ALLOWED_ASSET_EXTS,
                "sha256": sha256_hex,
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
        "recommended_asset": _select_recommended_asset(assets_out, install_flavor=install_flavor),
    }


def _disk_cache_path() -> Path:
    return get_updates_download_dir() / "update_check_cache.json"


def _load_disk_cache() -> dict[str, Any]:
    path = _disk_cache_path()
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _save_disk_cache(data: dict[str, Any]) -> None:
    try:
        path = _disk_cache_path()
        tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def _disk_cache_key(repo: str, include_prerelease: bool) -> str:
    return f"{repo}|pre={1 if include_prerelease else 0}"


def _parse_rate_limit_retry_after(headers: Any) -> float | None:
    """Compute backoff seconds from Retry-After or X-RateLimit-Reset HTTP headers."""
    if headers is None:
        return None
    ra = headers.get("Retry-After")
    if ra:
        try:
            sec = float(str(ra).strip())
            if sec > 0:
                return min(_MAX_BACKOFF_S, sec)
        except ValueError:
            pass
    rem = headers.get("X-RateLimit-Remaining")
    reset = headers.get("X-RateLimit-Reset")
    if reset and (rem is None or str(rem).strip() == "0"):
        try:
            wait = float(str(reset).strip()) - time.time()
            if wait > 0:
                return min(_MAX_BACKOFF_S, max(15.0, wait))
        except ValueError:
            pass
    return None


class _GitHubNotModifiedError(Exception):
    """Raised internally when GitHub REST API responds HTTP 304 Not Modified."""


def _fetch_github_releases_json(
    repo: str,
    *,
    timeout_s: float = 6.0,
    etag: str | None = None,
    meta_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    api_url = f"https://api.github.com/repos/{repo}/releases?per_page=10"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"RF-Filter-Designer-Updater/{get_app_version()}",
    }
    if etag:
        headers["If-None-Match"] = etag
    tok = (os.environ.get("RF_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(api_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            if meta_out is not None:
                resp_etag = resp.headers.get("ETag")
                if resp_etag:
                    meta_out["etag"] = str(resp_etag).strip()
            raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            raise _GitHubNotModifiedError() from exc
        if meta_out is not None and exc.code in (403, 429):
            retry_s = _parse_rate_limit_retry_after(exc.headers)
            if retry_s is not None:
                meta_out["retry_after_s"] = retry_s
        raise
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Unexpected GitHub Releases API payload.")
    return [item for item in parsed if isinstance(item, dict)]


def _parse_human_size(text: str) -> int:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB|KB|Bytes|B)\b", text or "", re.IGNORECASE)
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2).upper()
    scale = {"B": 1, "BYTES": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3}.get(unit, 1)
    return int(round(val * scale))


def _strip_html_tags(raw_html: str) -> str:
    txt = re.sub(r"<br\s*/?>", "\n", raw_html or "", flags=re.IGNORECASE)
    txt = re.sub(r"</(?:p|div|li|h[1-6]|tr)>", "\n", txt, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = html.unescape(txt)
    lines = [ln.strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln)[:4000]


def _fetch_expanded_assets_web(repo: str, tag_name: str, *, timeout_s: float = 6.0) -> list[dict[str, Any]]:
    """Fetch public GitHub expanded_assets HTML fragment (exempt from REST API rate limits)."""
    url = f"https://github.com/{repo}/releases/expanded_assets/{urllib.parse.quote(tag_name, safe='')}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "text/html",
            "User-Agent": f"RF-Filter-Designer-Updater/{get_app_version()}",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            body = resp.read(1024 * 1024).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []

    href_re = re.compile(
        rf'href="(/{re.escape(repo)}/releases/download/[^"]+)"',
        re.IGNORECASE,
    )
    seen: set[str] = set()
    assets: list[dict[str, Any]] = []
    for m in href_re.finditer(body):
        rel_href = html.unescape(m.group(1))
        full_url = f"https://github.com{rel_href}"
        if full_url in seen:
            continue
        seen.add(full_url)
        fname = urllib.parse.unquote(rel_href.rsplit("/", 1)[-1])
        if Path(fname).suffix.lower() not in _ALLOWED_ASSET_EXTS:
            continue
        snippet = body[m.end() : m.end() + 700]
        sha_m = re.search(r"sha256:([0-9a-fA-F]{64})", snippet)
        assets.append(
            {
                "name": fname,
                "size": _parse_human_size(snippet),
                "browser_download_url": full_url,
                "digest": f"sha256:{sha_m.group(1).lower()}" if sha_m else None,
            }
        )
    return assets


def _fetch_github_releases_web_fallback(repo: str, *, timeout_s: float = 6.0) -> list[dict[str, Any]]:
    """Fallback release discovery via public GitHub Atom feed + expanded_assets (no API quota)."""
    atom_url = f"https://github.com/{repo}/releases.atom"
    req = urllib.request.Request(
        atom_url,
        headers={
            "Accept": "application/atom+xml, application/xml;q=0.9, */*;q=0.1",
            "User-Agent": f"RF-Filter-Designer-Updater/{get_app_version()}",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        xml_bytes = resp.read(1024 * 1024)
    root = ET.fromstring(xml_bytes)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    releases: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ns)[:10]:
        href = ""
        for link in entry.findall("a:link", ns):
            cand = str(link.attrib.get("href") or "").strip()
            if "/releases/tag/" in cand:
                href = cand
                break
        if not href:
            continue
        tag_name = urllib.parse.unquote(href.split("/releases/tag/", 1)[1].split("?", 1)[0].strip("/"))
        if not tag_name:
            continue
        title = (entry.findtext("a:title", default="", namespaces=ns) or tag_name).strip()
        updated = (entry.findtext("a:updated", default="", namespaces=ns) or "").strip()
        content_raw = entry.findtext("a:content", default="", namespaces=ns) or ""
        parsed_sv = parse_semver(tag_name)
        is_pre = bool(parsed_sv and parsed_sv[1])
        releases.append(
            {
                "tag_name": tag_name,
                "name": title,
                "draft": False,
                "prerelease": is_pre,
                "published_at": updated,
                "html_url": href,
                "body": _strip_html_tags(content_raw),
                "assets": [],
                "_needs_web_assets": True,
            }
        )
    return releases


def _finalize_cached_result(
    res: dict[str, Any],
    *,
    current_version: str,
    install_flavor: InstallFlavor,
    cached: bool,
    stale_cache: bool = False,
    error: str | None = None,
) -> dict[str, Any]:
    out = dict(res)
    out["cached"] = cached
    out["stale_cache"] = stale_cache
    out["current_version"] = current_version
    out["install_flavor"] = install_flavor
    if error is not None:
        out["error"] = error
    latest = out.get("latest_release")
    if isinstance(latest, dict) and latest.get("tag_name"):
        latest_copy = dict(latest)
        assets = list(latest_copy.get("assets") or [])
        latest_copy["recommended_asset"] = _select_recommended_asset(assets, install_flavor=install_flavor)
        out["latest_release"] = latest_copy
        has_upd = is_newer_version(str(latest_copy["tag_name"]), current_version)
        out["has_update"] = has_upd
        if not stale_cache:
            out["status"] = "update_available" if has_upd else "up_to_date"
        else:
            out["status"] = "offline"
    return out


def check_github_release_update(
    *,
    force: bool = False,
    include_prerelease: bool = False,
    current_version: str | None = None,
    repo: str = DEFAULT_UPDATE_REPO,
) -> dict[str, Any]:
    """Query GitHub Releases with disk+memory ETag caching, 403/429 web fallback, and offline handling."""
    clean_repo = _validate_repo(repo)
    cur_ver = current_version if current_version is not None else get_app_version()
    flavor = detect_install_flavor()
    cache_key = (clean_repo, bool(include_prerelease))
    dkey = _disk_cache_key(clean_repo, bool(include_prerelease))
    now_mono = time.monotonic()
    now_epoch = time.time()

    if not force:
        with _CACHE_LOCK:
            cached_mem = _CHECK_CACHE.get(cache_key)
            if cached_mem is not None and (now_mono - cached_mem[0]) < _CACHE_TTL_S:
                return _finalize_cached_result(
                    cached_mem[1],
                    current_version=cur_ver,
                    install_flavor=flavor,
                    cached=True,
                )

    disk_all = _load_disk_cache()
    disk_entry = disk_all.get(dkey) if isinstance(disk_all.get(dkey), dict) else None
    if (
        not force
        and disk_entry is not None
        and isinstance(disk_entry.get("result"), dict)
        and (now_epoch - float(disk_entry.get("fetched_at_epoch") or 0.0)) < _CACHE_TTL_S
    ):
        res = _finalize_cached_result(
            disk_entry["result"],
            current_version=cur_ver,
            install_flavor=flavor,
            cached=True,
        )
        with _CACHE_LOCK:
            _CHECK_CACHE[cache_key] = (now_mono, dict(res))
        return res

    checked_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    releases_url = f"https://github.com/{clean_repo}/releases"
    prev_etag = str(disk_entry.get("etag") or "").strip() if disk_entry else ""
    prev_result = disk_entry.get("result") if (disk_entry and isinstance(disk_entry.get("result"), dict)) else None
    rate_limited_until = float(disk_entry.get("rate_limited_until_epoch") or 0.0) if disk_entry else 0.0

    raw_releases: list[dict[str, Any]] | None = None
    source: Literal["github_api", "github_web_fallback", "disk_cache", "offline"] = "github_api"
    api_meta: dict[str, Any] = {}
    rate_limit_note: str | None = None

    skip_api_due_to_backoff = (not force) and (rate_limited_until > now_epoch)
    if skip_api_due_to_backoff:
        try:
            raw_releases = _fetch_github_releases_web_fallback(clean_repo)
            source = "github_web_fallback"
            rate_limit_note = "GitHub API 处于限流冷却期，已自动通过公开网页通道检查更新。"
        except Exception:  # noqa: BLE001
            raw_releases = None

    if raw_releases is None:
        try:
            if prev_etag and not force:
                raw_releases = _fetch_github_releases_json(clean_repo, etag=prev_etag, meta_out=api_meta)
            else:
                try:
                    raw_releases = _fetch_github_releases_json(clean_repo, meta_out=api_meta)
                except TypeError:
                    # Backwards compatibility with tests that monkeypatch a 1-arg or (**kw) stub
                    raw_releases = _fetch_github_releases_json(clean_repo)
            source = "github_api"
        except _GitHubNotModifiedError:
            if prev_result is not None:
                refreshed = _finalize_cached_result(
                    prev_result,
                    current_version=cur_ver,
                    install_flavor=flavor,
                    cached=True,
                )
                refreshed["checked_at"] = checked_at
                disk_all[dkey] = {
                    "fetched_at_epoch": now_epoch,
                    "etag": prev_etag,
                    "rate_limited_until_epoch": 0.0,
                    "result": refreshed,
                }
                _save_disk_cache(disk_all)
                with _CACHE_LOCK:
                    _CHECK_CACHE[cache_key] = (now_mono, dict(refreshed))
                return refreshed
            raw_releases = []
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 429):
                retry_s = float(api_meta.get("retry_after_s") or 300.0)
                backoff_until = now_epoch + retry_s
                if disk_entry is not None:
                    disk_entry["rate_limited_until_epoch"] = backoff_until
                    disk_all[dkey] = disk_entry
                    _save_disk_cache(disk_all)
                try:
                    raw_releases = _fetch_github_releases_web_fallback(clean_repo)
                    source = "github_web_fallback"
                    rate_limit_note = (
                        f"GitHub REST API 频率受限 (HTTP {exc.code})，已自动切换至公开网页通道完成检查。"
                    )
                except Exception as fb_exc:  # noqa: BLE001
                    detail = (
                        f"GitHub API 访问频率受限 (HTTP {exc.code})，且公开网页降级通道不可达（{fb_exc}）；"
                        "请稍后再试或直接访问 GitHub Releases 页面。"
                    )
                    if prev_result is not None:
                        return _finalize_cached_result(
                            prev_result,
                            current_version=cur_ver,
                            install_flavor=flavor,
                            cached=True,
                            stale_cache=True,
                            error=detail,
                        )
                    return {
                        "current_version": cur_ver,
                        "install_flavor": flavor,
                        "repo": clean_repo,
                        "releases_url": releases_url,
                        "status": "offline",
                        "source": "offline",
                        "has_update": False,
                        "include_prerelease": bool(include_prerelease),
                        "latest_release": None,
                        "checked_at": checked_at,
                        "cached": False,
                        "stale_cache": False,
                        "error": detail,
                    }
            else:
                detail = f"GitHub Releases 查询返回 HTTP {exc.code}"
                if prev_result is not None:
                    return _finalize_cached_result(
                        prev_result,
                        current_version=cur_ver,
                        install_flavor=flavor,
                        cached=True,
                        stale_cache=True,
                        error=detail,
                    )
                return {
                    "current_version": cur_ver,
                    "install_flavor": flavor,
                    "repo": clean_repo,
                    "releases_url": releases_url,
                    "status": "offline",
                    "source": "offline",
                    "has_update": False,
                    "include_prerelease": bool(include_prerelease),
                    "latest_release": None,
                    "checked_at": checked_at,
                    "cached": False,
                    "stale_cache": False,
                    "error": detail,
                }
        except Exception as exc:  # noqa: BLE001
            detail = f"无法连接 GitHub 远程仓库（当前离线或网络受限）：{exc}"
            if prev_result is not None:
                return _finalize_cached_result(
                    prev_result,
                    current_version=cur_ver,
                    install_flavor=flavor,
                    cached=True,
                    stale_cache=True,
                    error=detail,
                )
            return {
                "current_version": cur_ver,
                "install_flavor": flavor,
                "repo": clean_repo,
                "releases_url": releases_url,
                "status": "offline",
                "source": "offline",
                "has_update": False,
                "include_prerelease": bool(include_prerelease),
                "latest_release": None,
                "checked_at": checked_at,
                "cached": False,
                "stale_cache": False,
                "error": detail,
            }

    candidates = [
        r
        for r in (raw_releases or [])
        if not r.get("draft", False)
        and (include_prerelease or not r.get("prerelease", False))
        and str(r.get("tag_name") or "").strip()
    ]
    if not candidates:
        out: dict[str, Any] = {
            "current_version": cur_ver,
            "install_flavor": flavor,
            "repo": clean_repo,
            "releases_url": releases_url,
            "status": "no_releases",
            "source": source,
            "has_update": False,
            "include_prerelease": bool(include_prerelease),
            "latest_release": None,
            "checked_at": checked_at,
            "cached": False,
            "stale_cache": False,
            "error": rate_limit_note,
        }
        with _CACHE_LOCK:
            _CHECK_CACHE[cache_key] = (now_mono, dict(out))
        return out

    best_raw = candidates[0]
    for item in candidates[1:]:
        if compare_semver(str(item.get("tag_name") or ""), str(best_raw.get("tag_name") or "")) > 0:
            best_raw = item

    if best_raw.get("_needs_web_assets"):
        best_raw = dict(best_raw)
        best_raw["assets"] = _fetch_expanded_assets_web(clean_repo, str(best_raw["tag_name"]))

    latest = _normalize_release(best_raw, clean_repo, install_flavor=flavor)
    has_upd = is_newer_version(latest["tag_name"], cur_ver)
    result: dict[str, Any] = {
        "current_version": cur_ver,
        "install_flavor": flavor,
        "repo": clean_repo,
        "releases_url": releases_url,
        "status": "update_available" if has_upd else "up_to_date",
        "source": source,
        "has_update": has_upd,
        "include_prerelease": bool(include_prerelease),
        "latest_release": latest,
        "checked_at": checked_at,
        "cached": False,
        "stale_cache": False,
        "error": rate_limit_note,
    }
    with _CACHE_LOCK:
        _CHECK_CACHE[cache_key] = (now_mono, dict(result))
    disk_all[dkey] = {
        "fetched_at_epoch": now_epoch,
        "etag": str(api_meta.get("etag") or prev_etag),
        "rate_limited_until_epoch": (
            now_epoch + float(api_meta.get("retry_after_s") or 300.0)
            if source == "github_web_fallback"
            else 0.0
        ),
        "result": result,
    }
    _save_disk_cache(disk_all)
    return result


def get_updates_download_dir() -> Path:
    """Return `<exports_dir>/updates`, creating it if needed."""
    d = get_exports_dir() / "updates"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256_file(path: Path) -> str:
    """Recompute SHA-256 of an on-disk file in bounded chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _prune_download_jobs_locked() -> list[str]:
    """Evict oldest finished download records so `_DOWNLOAD_JOBS` stays bounded.

    Active downloads are never evicted; only terminal (`downloaded`/`failed`) records are
    removed, oldest first, until there is room for the incoming job.
    """
    evicted: list[str] = []
    while len(_DOWNLOAD_JOBS) >= _MAX_DOWNLOAD_JOBS:
        terminal = [
            (job_id, rec)
            for job_id, rec in _DOWNLOAD_JOBS.items()
            if rec.get("status") != "downloading"
        ]
        if not terminal:
            break
        oldest_id, _oldest = min(
            terminal,
            key=lambda kv: (float(kv[1].get("created_at") or 0.0), kv[0]),
        )
        _DOWNLOAD_JOBS.pop(oldest_id, None)
        evicted.append(oldest_id)
    return evicted


def _cleanup_orphan_part_files(out_dir: Path, active_download_ids: set[str]) -> int:
    """Remove stale `.part` files whose download job is no longer active."""
    removed = 0
    try:
        part_files = list(out_dir.rglob("*.part"))
    except OSError:
        return 0
    for part in part_files:
        try:
            if not part.is_file():
                continue
            name = part.name
            parent_name = part.parent.name
            belongs_to_active = any(
                dl_id == parent_name or dl_id in name for dl_id in active_download_ids
            )
            if belongs_to_active:
                continue
            part.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed


def start_release_asset_download(
    *,
    asset_url: str,
    asset_name: str,
    repo: str = DEFAULT_UPDATE_REPO,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Start a validated background download of a GitHub Release installer into `<exports_dir>/updates/`."""
    clean_repo = _validate_repo(repo)
    safe_url = validate_asset_url(asset_url, repo=clean_repo)
    safe_name = _sanitize_asset_filename(asset_name)
    clean_sha256: str | None = None
    if expected_sha256 is not None and str(expected_sha256).strip():
        clean_sha256 = _parse_sha256_digest(expected_sha256)
        if clean_sha256 is None:
            raise ValueError("Invalid expected_sha256 format; expected 64 hex characters.")
    if expected_size_bytes is not None and (expected_size_bytes < 0 or expected_size_bytes > _MAX_ASSET_BYTES):
        raise ValueError(f"Invalid expected_size_bytes: {expected_size_bytes}")

    dl_id = f"upd_{uuid.uuid4().hex[:10]}"
    out_dir = get_updates_download_dir()
    # Download-id-isolated subdirectory prevents concurrent same-name downloads from
    # overwriting each other's final installer or `.part` files.
    job_dir = out_dir / dl_id
    final_path = job_dir / safe_name
    job_state: dict[str, Any] = {
        "download_id": dl_id,
        "asset_name": safe_name,
        "asset_url": safe_url,
        "status": "downloading",
        "bytes_downloaded": 0,
        "total_bytes": int(expected_size_bytes or 0),
        "percent": 0.0,
        "saved_path": str(final_path),
        "sha256": None,
        "expected_sha256": clean_sha256,
        "sha256_verified": False,
        "error": None,
        "created_at": time.time(),
    }
    with _DL_LOCK:
        _prune_download_jobs_locked()
        _DOWNLOAD_JOBS[dl_id] = dict(job_state)
        active_ids = {
            jid for jid, rec in _DOWNLOAD_JOBS.items() if rec.get("status") == "downloading"
        }
    _cleanup_orphan_part_files(out_dir, active_ids)

    def _worker() -> None:
        part_path = job_dir / f".{safe_name}.{dl_id}.part"
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            opener = urllib.request.build_opener(_SafeGitHubRedirectHandler(clean_repo))
            req = urllib.request.Request(
                safe_url,
                headers={"User-Agent": f"RF-Filter-Designer-Updater/{get_app_version()}"},
                method="GET",
            )
            hasher = hashlib.sha256()
            with opener.open(req, timeout=30.0) as resp:  # noqa: S310
                cl_raw = resp.headers.get("Content-Length")
                total_b = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else 0
                if total_b > _MAX_ASSET_BYTES:
                    raise ValueError(f"Installer exceeds safety size cap ({_MAX_ASSET_BYTES} bytes).")
                if total_b > 0:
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
                        hasher.update(chunk)
                        denom = total_b if total_b > 0 else int(expected_size_bytes or 0)
                        pct = round(min(100.0, 100.0 * written / denom), 1) if denom > 0 else 0.0
                        with _DL_LOCK:
                            _DOWNLOAD_JOBS[dl_id]["bytes_downloaded"] = written
                            _DOWNLOAD_JOBS[dl_id]["percent"] = pct

            if total_b > 0 and written != total_b:
                raise ValueError(
                    f"安装包下载不完整（已接收 {written} B，期望 {total_b} B），已中止并清理临时文件。"
                )
            if expected_size_bytes and expected_size_bytes > 0 and written != expected_size_bytes:
                raise ValueError(
                    f"安装包字节数与发布元数据不一致（实际 {written} B，期望 {expected_size_bytes} B），已中止。"
                )
            actual_sha256 = hasher.hexdigest()
            if clean_sha256 and actual_sha256 != clean_sha256:
                raise ValueError(
                    f"安装包 SHA-256 校验失败（期望 {clean_sha256[:12]}…，实际 {actual_sha256[:12]}…），已删除损坏文件。"
                )

            os.replace(part_path, final_path)
            with _DL_LOCK:
                _DOWNLOAD_JOBS[dl_id]["status"] = "downloaded"
                _DOWNLOAD_JOBS[dl_id]["bytes_downloaded"] = written
                if _DOWNLOAD_JOBS[dl_id]["total_bytes"] <= 0:
                    _DOWNLOAD_JOBS[dl_id]["total_bytes"] = written
                _DOWNLOAD_JOBS[dl_id]["percent"] = 100.0
                _DOWNLOAD_JOBS[dl_id]["saved_path"] = str(final_path)
                _DOWNLOAD_JOBS[dl_id]["sha256"] = actual_sha256
                _DOWNLOAD_JOBS[dl_id]["sha256_verified"] = bool(clean_sha256)
        except Exception as exc:  # noqa: BLE001
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                if job_dir.is_dir() and not any(job_dir.iterdir()):
                    job_dir.rmdir()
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

    suffix = resolved.suffix.lower()
    if suffix in (".exe", ".msi") and not reveal_only:
        recorded_sha = _parse_sha256_digest(str(rec.get("sha256") or ""))
        expected_raw = str(rec.get("expected_sha256") or "").strip()
        expected_sha = _parse_sha256_digest(expected_raw) if expected_raw else None
        expected_mismatch = bool(expected_raw) and expected_sha != recorded_sha
        if (
            rec.get("sha256_verified") is not True
            or recorded_sha is None
            or expected_mismatch
        ):
            msg = (
                "安装包缺少有效的 SHA-256 校验摘要或尚未完成完整性校验，已禁止启动安装器；"
                "仅允许打开所在目录手动核验后再安装。"
            )
            with _DL_LOCK:
                if download_id in _DOWNLOAD_JOBS:
                    _DOWNLOAD_JOBS[download_id]["sha256_verified"] = False
                    _DOWNLOAD_JOBS[download_id]["error"] = msg
            raise ValueError(msg)
        try:
            actual_sha = _sha256_file(resolved)
        except OSError as exc:
            raise ValueError(f"无法读取安装包以复核 SHA-256：{exc}") from exc
        if actual_sha != recorded_sha:
            msg = (
                f"安装包磁盘文件 SHA-256 与记录不一致（期望 {recorded_sha[:12]}…，"
                f"实际 {actual_sha[:12]}…），可能已被篡改或损坏，已阻止启动；"
                "仅允许打开所在目录手动核验。"
            )
            with _DL_LOCK:
                if download_id in _DOWNLOAD_JOBS:
                    _DOWNLOAD_JOBS[download_id]["sha256_verified"] = False
                    _DOWNLOAD_JOBS[download_id]["error"] = msg
            raise ValueError(msg)

    if os.name == "nt":
        if reveal_only or suffix == ".zip":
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
            "message": f"已启动安装向导：{resolved.name}（覆盖安装前请先保存工程并关闭当前窗口）",
        }

    return {
        "launched": False,
        "mode": "manual",
        "saved_path": str(resolved),
        "message": f"已下载至 {resolved}，请手动打开安装。",
    }
