"""Standalone entry point for RF Filter Designer backend (Tauri sidecar & Portable offline EXE).

Usage:
    # Tauri v2 managed sidecar (headless, fixed or dynamic port):
    rf-filter-backend.exe --host 127.0.0.1 --port 8000 --no-browser

    # Portable double-click offline app (serves frontend/dist and auto-opens browser):
    RF_Filter_Designer.exe
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Ensure both backend/ and repo/bundle root are on sys.path before importing app.*
_THIS_FILE = Path(__file__).resolve()
_BACKEND_DIR = _THIS_FILE.parent
_REPO_ROOT = _BACKEND_DIR.parent
for _p in (str(_BACKEND_DIR), str(_REPO_ROOT)):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)


def _is_healthy_rf_backend(host: str, port: int, timeout: float = 0.6) -> bool:
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return data.get("status") == "ok" and "benchmarks_loaded" in data
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _is_port_free(host: str, port: int) -> bool:
    hosts_to_check = [host]
    if host not in ("0.0.0.0", ""):
        hosts_to_check.append("0.0.0.0")
    for bind_host in hosts_to_check:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            elif os.name != "nt":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((bind_host, port))
            except OSError:
                return False
    return True


def pick_available_port(host: str, preferred_port: int) -> int:
    """Return preferred_port if free; otherwise pick an OS-assigned ephemeral port."""
    if preferred_port > 0 and _is_port_free(host, preferred_port):
        return preferred_port
    for cand in range(max(preferred_port + 1, 8001), max(preferred_port + 20, 8021)):
        if _is_port_free(host, cand):
            return cand
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _open_browser_when_ready(host: str, port: int, timeout_sec: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_sec
    url = f"http://{host}:{port}"
    while time.monotonic() < deadline:
        if _is_healthy_rf_backend(host, port, timeout=0.5):
            try:
                webbrowser.open(url)
            except Exception:
                pass
            return
        time.sleep(0.3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RF Filter Designer standalone server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000; pass 0 for auto free port)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override writable user data directory (sets RF_DATA_DIR)",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Auto-open default web browser once server is healthy",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Never auto-open browser (sidecar / headless mode)",
    )
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=("critical", "error", "warning", "info", "debug"),
        help="Uvicorn log level (default: warning)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = parse_args(argv)

    if args.data_dir:
        os.environ["RF_DATA_DIR"] = str(Path(args.data_dir).resolve())

    # Portable double-click heuristic: when frozen, not launched by Tauri (RF_OFFLINE_DESKTOP!=1),
    # and user did not pass --no-browser, automatically open browser and reuse/fallback port cleanly.
    is_tauri_sidecar = os.environ.get("RF_OFFLINE_DESKTOP") == "1"
    is_portable_double_click = (
        getattr(sys, "frozen", False) and (not is_tauri_sidecar) and (not args.no_browser)
    )
    should_open_browser = bool(args.open_browser or is_portable_double_click) and not args.no_browser

    host = str(args.host)
    port = int(args.port)

    if should_open_browser and port > 0 and _is_healthy_rf_backend(host, port):
        url = f"http://{host}:{port}"
        print(f"[RF Filter Designer] Backend already running at {url}, opening browser...")
        webbrowser.open(url)
        return 0

    if port == 0 or (should_open_browser and not _is_port_free(host, port)):
        port = pick_available_port(host, port if port > 0 else 8000)

    # Import app object directly so frozen PyInstaller never tries dynamic string import
    from app.main import app
    from app.runtime_paths import get_data_root, get_frontend_dist_dir

    data_root = get_data_root()
    data_root.mkdir(parents=True, exist_ok=True)
    dist_dir = get_frontend_dist_dir()
    print(f"[RF Filter Designer] Listening on http://{host}:{port}")
    print(f"[RF Filter Designer] Data directory : {data_root}")
    print(
        f"[RF Filter Designer] Static UI      : {dist_dir} "
        f"({'ready' if (dist_dir / 'index.html').is_file() else 'api-only'})"
    )
    sys.stdout.flush()

    if should_open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            daemon=True,
        ).start()

    import uvicorn

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=args.log_level,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
