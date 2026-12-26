"""FastAPI application entry point for RF Filter Designer."""

from __future__ import annotations

import hmac
import math
import os
import signal
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from typing import Any

from app.runtime_paths import (
    ensure_bundle_root_on_sys_path,
    get_frontend_dist_dir,
    is_frozen_bundle,
)

ensure_bundle_root_on_sys_path()

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.benchmarks import load_golden_benchmarks
from app.routers.app_updates import router as _app_updates_router
from app.routers.cme_extract import router as _cme_extract_router
from app.routers.delivery_revisions import router as _delivery_router
from app.routers.dimension_cal import router as _dimension_cal_router
from app.routers.em_hfss import router as _em_hfss_router
from app.routers.p1_engineering import router as _p1_router
from app.routers.p2_families import router as _p2_router
from app.routers.projects_cat import router as _projects_cat_router
from app.routers.reliability_tasks import router as _reliability_tasks_router
from app.routers.synth_response import (
    _serialize_response,  # noqa: F401 (re-exported for backward compatibility)
    router as _synth_response_router,
)
from app.routers.wave_b_tools import router as _wave_b_router
from app.schemas import (
    Geometry3DRequest,  # noqa: F401 (re-exported for backward compatibility)
    HealthResponse,
)
from app.services.geometry_resolver import (
    resolve_geometry_payload as _resolve_geometry_payload,  # noqa: F401
)
from app.services.hfss_auto_asm import auto_asm_manager
from app.services.logging_config import (
    configure_backend_logging,
    get_log_file_path,
    read_recent_log_tail,
)
from app.services.planar_asm import planar_asm_manager
from app.services.task_store import task_store
from app.version import APP_VERSION

_logger = configure_backend_logging()


def _graceful_teardown_services() -> None:
    """Idempotently stop managed HFSS/Planar/OpenSource EM workers, VNA handles, and flush SQLite."""
    auto_asm_manager.shutdown_all()
    planar_asm_manager.shutdown()
    cat_mod = sys.modules.get("app.services.cat_vna")
    if cat_mod is not None and hasattr(cat_mod, "cat_manager"):
        try:
            cat_mod.cat_manager.shutdown_all()
        except Exception as exc:
            _logger.warning("CAT VNA teardown warning: %s", exc)
    # Stop active openEMS / Gmsh / Palace subprocess trees without eagerly importing bridge_em
    os_mod = sys.modules.get("bridge_em.opensource_runner")
    if os_mod is not None and hasattr(os_mod, "shutdown_all_opensource_em_jobs"):
        try:
            os_mod.shutdown_all_opensource_em_jobs()
        except Exception as exc:
            _logger.warning("Open-source EM teardown warning: %s", exc)
    task_store.close()


@asynccontextmanager
async def _app_lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    _graceful_teardown_services()


_HIDE_API_DOCS = (
    is_frozen_bundle()
    or os.environ.get("RF_OFFLINE_DESKTOP") == "1"
    or bool(os.environ.get("RF_API_TOKEN", "").strip())
    or os.environ.get("RF_DISABLE_DOCS") == "1"
)

app = FastAPI(
    title="RF Filter Designer API",
    version=APP_VERSION,
    description="Open-source RF/Microwave filter synthesis, 3D EM modeling, simulation, and diagnostics engine.",
    lifespan=_app_lifespan,
    docs_url=None if _HIDE_API_DOCS else "/docs",
    redoc_url=None if _HIDE_API_DOCS else "/redoc",
    openapi_url=None if _HIDE_API_DOCS else "/openapi.json",
)

# Register domain routers
app.include_router(_app_updates_router)
app.include_router(_p1_router)
app.include_router(_p2_router)
app.include_router(_delivery_router)
app.include_router(_projects_cat_router)
app.include_router(_wave_b_router)
app.include_router(_synth_response_router)
app.include_router(_reliability_tasks_router)
app.include_router(_dimension_cal_router)
app.include_router(_cme_extract_router)
app.include_router(_em_hfss_router)


_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"})


@app.middleware("http")
async def _ephemeral_token_auth_middleware(request: Request, call_next: Any) -> Any:
    """Enforce per-launch X-RF-Auth token on /api/* and hide docs when hardened."""
    expected_token = os.environ.get("RF_API_TOKEN", "").strip()
    path = request.url.path

    if (
        _HIDE_API_DOCS
        or expected_token
        or os.environ.get("RF_DISABLE_DOCS") == "1"
    ) and path in _DOCS_PATHS:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    if expected_token and request.method != "OPTIONS":
        if path.startswith("/api/") and path != "/api/health":
            provided = request.headers.get("x-rf-auth", "").strip()
            if not provided or not hmac.compare_digest(provided, expected_token):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid X-RF-Auth token."},
                )

    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if response.status_code >= 500:
        _logger.error("HTTP %d %s %s (%.1f ms)", response.status_code, request.method, path, elapsed_ms)
    elif elapsed_ms >= 2000.0 and path.startswith("/api/"):
        _logger.info("Slow API %s %s -> %d (%.1f ms)", request.method, path, response.status_code, elapsed_ms)
    return response

_extra_cors = [
    o.strip() for o in os.environ.get("RF_CORS_ORIGINS", "").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
        *_extra_cors,
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sanitize_for_json(obj: Any) -> Any:
    """Replace non-finite floats and Exception values so 422 JSON encoding never crashes."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return clean HTTP 422 even when invalid payloads contain NaN/Inf floats."""
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_for_json(exc.errors())},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Guarantee unhandled backend failures return structured JSON instead of plain-text 500."""
    _logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "detail": f"Internal server error ({type(exc).__name__}): {exc}",
            "error": str(exc),
        },
    )


def _safe_pkg_version(name: str) -> str:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return "not-installed"


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Report backend status, Python runtime, and scientific library versions."""
    benchmarks = load_golden_benchmarks()
    return HealthResponse(
        status="ok",
        app_version=APP_VERSION,
        phase="Phase 6 — Computer-Aided Tuning (CAT / VNA) & Tauri v2 Desktop Ready",
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        packages={
            "numpy": _safe_pkg_version("numpy"),
            "scipy": _safe_pkg_version("scipy"),
            "mpmath": _safe_pkg_version("mpmath"),
            "scikit-rf": _safe_pkg_version("scikit-rf"),
            "fastapi": _safe_pkg_version("fastapi"),
        },
        benchmarks_loaded=len(benchmarks),
    )


@app.get("/api/v1/diagnostics/bundle")
def get_diagnostics_bundle(max_log_lines: int = 200) -> dict[str, Any]:
    """Return a sanitized offline support diagnostic bundle (runtime, versions, job states, log tail)."""
    from app.runtime_paths import get_data_root, get_projects_dir

    coax_jobs = []
    try:
        coax_jobs = auto_asm_manager.snapshot_recent_jobs(limit=10)
    except Exception as exc:
        _logger.debug("Diagnostics coax jobs summary failed: %s", exc)

    planar_jobs = []
    try:
        planar_jobs = planar_asm_manager.snapshot_recent_jobs(limit=10)
    except Exception as exc:
        _logger.debug("Diagnostics planar jobs summary failed: %s", exc)

    return {
        "ok": True,
        "data": {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": sys.platform,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "frozen": is_frozen_bundle(),
            "data_root": str(get_data_root()),
            "projects_dir": str(get_projects_dir()),
            "log_file": str(get_log_file_path()),
            "packages": {
                "numpy": _safe_pkg_version("numpy"),
                "scipy": _safe_pkg_version("scipy"),
                "mpmath": _safe_pkg_version("mpmath"),
                "scikit-rf": _safe_pkg_version("scikit-rf"),
                "fastapi": _safe_pkg_version("fastapi"),
            },
            "recent_coax_asm_jobs": coax_jobs,
            "recent_planar_asm_jobs": planar_jobs,
            "recent_logs": read_recent_log_tail(max_lines=max_log_lines),
        },
    }


@app.post("/api/internal/shutdown", include_in_schema=False)
def internal_graceful_shutdown(request: Request) -> dict[str, Any]:
    """Loopback-only authenticated graceful shutdown hook invoked by the Tauri desktop host."""
    expected_token = os.environ.get("RF_API_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=403,
            detail="Internal shutdown endpoint is only enabled when RF_API_TOKEN is configured.",
        )
    client_host = (request.client.host if request.client else "").strip().lower()
    if client_host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="Loopback access only.")

    _graceful_teardown_services()

    # Schedule clean process termination only when running as an actual managed server
    # (skip killing the process when invoked inside Starlette/FastAPI TestClient).
    if client_host != "testclient":
        def _exit_later() -> None:
            # Start a fallback watchdog first so the sidecar cannot hang indefinitely
            # if Uvicorn's event loop does not exit after SIGINT.
            watchdog = threading.Timer(2.0, lambda: os._exit(0))
            watchdog.daemon = True
            watchdog.start()
            try:
                # signal.raise_signal invokes Python/Uvicorn's in-process SIGINT handler
                # cleanly on Windows (unlike os.kill(pid, SIGINT) which calls TerminateProcess).
                signal.raise_signal(signal.SIGINT)
            except (OSError, ValueError):
                os._exit(0)

        timer = threading.Timer(0.08, _exit_later)
        timer.daemon = True
        timer.start()

    return {"ok": True, "shutting_down": True}


# --- Offline Standalone Static Frontend Mount (serves prebuilt frontend/dist when present) ---
_FRONTEND_DIST_DIR = get_frontend_dist_dir()
if (_FRONTEND_DIST_DIR / "index.html").is_file():
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    _assets_dir = _FRONTEND_DIST_DIR / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def _serve_spa_root() -> FileResponse:
        return FileResponse(str(_FRONTEND_DIST_DIR / "index.html"))

    @app.get("/{full_path:path}", include_in_schema=False)
    def _serve_spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = (_FRONTEND_DIST_DIR / full_path).resolve()
        dist_root = _FRONTEND_DIST_DIR.resolve()
        if candidate.is_file() and (dist_root == candidate.parent or dist_root in candidate.parents):
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST_DIR / "index.html"))
