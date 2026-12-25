"""Shared bounded LRU + TTL eviction utilities for in-memory session/job stores and disk job directories."""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
_LOG = logging.getLogger(__name__)


def prune_terminal_dict(
    store: dict[str, T],
    *,
    max_terminal: int = 50,
    ttl_s: float = 86400.0,
    is_terminal: Callable[[T], bool],
    get_timestamp: Callable[[T], float],
    on_evict: Callable[[str, T], None] | None = None,
    now: float | None = None,
) -> list[str]:
    """Evict expired (TTL) and oldest excess (LRU) terminal items from an in-memory store.

    Caller must hold the store's lock if shared across threads.
    Active (non-terminal) items are never evicted.
    """
    t_now = time.time() if now is None else float(now)
    max_keep = max(0, int(max_terminal))
    ttl = max(0.0, float(ttl_s))

    terminal_items: list[tuple[str, float]] = []
    for key, val in list(store.items()):
        try:
            if is_terminal(val):
                ts = float(get_timestamp(val))
                terminal_items.append((key, ts))
        except Exception:  # noqa: BLE001
            continue

    to_evict: list[str] = []
    survivors: list[tuple[str, float]] = []
    for key, ts in terminal_items:
        if ttl > 0.0 and (t_now - ts) > ttl:
            to_evict.append(key)
        else:
            survivors.append((key, ts))

    if len(survivors) > max_keep:
        survivors.sort(key=lambda pair: pair[1])  # oldest timestamp first
        overflow = len(survivors) - max_keep
        to_evict.extend(k for k, _ in survivors[:overflow])

    evicted: list[str] = []
    for key in to_evict:
        val = store.pop(key, None)
        if val is None:
            continue
        if on_evict is not None:
            try:
                on_evict(key, val)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("Eviction callback failed for %s: %s", key, exc)
        evicted.append(key)
    return evicted


def prune_terminal_directories(
    root_dir: Path,
    *,
    glob_pattern: str = "*",
    max_terminal: int = 50,
    ttl_s: float = 86400.0,
    is_terminal_dir: Callable[[Path], bool] | None = None,
    now: float | None = None,
) -> list[str]:
    """Evict expired or excess terminal job directories under ``root_dir``."""
    if not root_dir.exists() or not root_dir.is_dir():
        return []
    t_now = time.time() if now is None else float(now)
    max_keep = max(0, int(max_terminal))
    ttl = max(0.0, float(ttl_s))

    candidates: list[tuple[Path, float]] = []
    for path in root_dir.glob(glob_pattern):
        if not path.is_dir():
            continue
        if is_terminal_dir is not None:
            try:
                if not is_terminal_dir(path):
                    continue
            except Exception:  # noqa: BLE001
                continue
        try:
            mtime = float(path.stat().st_mtime)
        except OSError:
            continue
        candidates.append((path, mtime))

    to_remove: list[Path] = []
    survivors: list[tuple[Path, float]] = []
    for path, mtime in candidates:
        if ttl > 0.0 and (t_now - mtime) > ttl:
            to_remove.append(path)
        else:
            survivors.append((path, mtime))

    if len(survivors) > max_keep:
        survivors.sort(key=lambda pair: pair[1])
        overflow = len(survivors) - max_keep
        to_remove.extend(p for p, _ in survivors[:overflow])

    removed: list[str] = []
    for path in to_remove:
        try:
            shutil.rmtree(path, ignore_errors=False)
            removed.append(path.name)
        except OSError as exc:
            _LOG.debug("Failed to prune directory %s: %s", path, exc)
    return removed
