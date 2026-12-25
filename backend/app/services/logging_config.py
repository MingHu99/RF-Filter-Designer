"""Structured rotating file logging and diagnostic tail helper for RF Filter Designer.

Zero heavy dependencies (stdlib only) so importing at FastAPI startup never affects
the lazy-import budget (`scipy`, `skrf`, `bridge_em.geometry_3d` remain deferred).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.runtime_paths import get_data_root

_INIT_LOCK = threading.Lock()
_CONFIGURED = False
_LOG_FILE_PATH: Path | None = None

LOGGER_NAME = "rf_filter"


def get_logs_dir() -> Path:
    """Return writable logs directory under the active runtime data root."""
    env_logs = os.environ.get("RF_LOGS_DIR", "").strip()
    if env_logs:
        return Path(env_logs).resolve()
    return (get_data_root() / "logs").resolve()


def get_log_file_path() -> Path:
    """Return path to the primary rotating backend log file."""
    return _LOG_FILE_PATH if _LOG_FILE_PATH is not None else (get_logs_dir() / "rf_filter_backend.log")


def configure_backend_logging() -> logging.Logger:
    """Idempotently configure the ``rf_filter`` logger with a 5 MB x 3 rotating UTF-8 file handler."""
    global _CONFIGURED, _LOG_FILE_PATH
    logger = logging.getLogger(LOGGER_NAME)
    if _CONFIGURED:
        return logger

    with _INIT_LOCK:
        if _CONFIGURED:
            return logger
        level_name = os.environ.get("RF_LOG_LEVEL", "INFO").strip().upper()
        level = getattr(logging, level_name, logging.INFO)
        logger.setLevel(level)

        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        try:
            logs_dir = get_logs_dir()
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = logs_dir / "rf_filter_backend.log"
            handler = RotatingFileHandler(
                filename=str(log_file),
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
                delay=True,
            )
            handler.setFormatter(fmt)
            handler.setLevel(level)
            logger.addHandler(handler)
            _LOG_FILE_PATH = log_file
        except OSError:
            # Read-only or sandboxed runtime: degrade gracefully to stderr stream handler
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(fmt)
            stream_handler.setLevel(level)
            logger.addHandler(stream_handler)

        _CONFIGURED = True
        return logger


def get_logger(subname: str | None = None) -> logging.Logger:
    """Return a child logger under ``rf_filter``."""
    configure_backend_logging()
    return logging.getLogger(f"{LOGGER_NAME}.{subname}" if subname else LOGGER_NAME)


_AUTH_HEADER_RE = re.compile(
    r"(X-RF-Auth\s*[:=]\s*|RF_API_TOKEN\s*[:=]\s*|[?&]token=)[^&\s]+",
    re.IGNORECASE,
)


def read_recent_log_tail(max_lines: int = 200) -> list[str]:
    """Read up to the last ``max_lines`` log lines, scrubbing any ephemeral auth token."""
    path = get_log_file_path()
    if not path.is_file():
        return []
    limit = max(1, min(1000, int(max_lines)))
    token = os.environ.get("RF_API_TOKEN", "").strip()
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    tail = raw_lines[-limit:]
    scrubbed: list[str] = []
    for line in tail:
        out = line.replace(token, "[REDACTED]") if token else line
        out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
        scrubbed.append(out)
    return scrubbed
