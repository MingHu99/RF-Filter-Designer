"""Asynchronous EM bridge job records and queue management."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BridgeJob:
    """Async EM bridge job record."""

    job_id: str
    solver: str
    status: str  # queued | running | completed | failed
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class BridgeJobManager:
    """Thread-safe async EM simulation job queue with bounded LRU + TTL eviction."""

    def __init__(self, *, max_terminal_jobs: int = 50, terminal_ttl_s: float = 86400.0) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, BridgeJob] = {}
        self._max_terminal_jobs = max(0, int(max_terminal_jobs))
        self._terminal_ttl_s = max(0.0, float(terminal_ttl_s))

    def _prune_terminal_locked(self, now: float | None = None) -> list[str]:
        t_now = time.time() if now is None else float(now)
        terminal: list[tuple[str, float]] = []
        for jid, j in list(self._jobs.items()):
            if j.status in ("completed", "failed"):
                ts = float(j.finished_at if j.finished_at is not None else j.created_at)
                terminal.append((jid, ts))
        to_evict: list[str] = []
        survivors: list[tuple[str, float]] = []
        for jid, ts in terminal:
            if self._terminal_ttl_s > 0.0 and (t_now - ts) > self._terminal_ttl_s:
                to_evict.append(jid)
            else:
                survivors.append((jid, ts))
        if len(survivors) > self._max_terminal_jobs:
            survivors.sort(key=lambda pair: pair[1])
            to_evict.extend(k for k, _ in survivors[: len(survivors) - self._max_terminal_jobs])
        for jid in to_evict:
            self._jobs.pop(jid, None)
        return to_evict

    def submit(self, solver: str, fn: Any) -> BridgeJob:
        job_id = f"em-{uuid.uuid4().hex[:10]}"
        job = BridgeJob(job_id=job_id, solver=solver, status="queued")
        with self._lock:
            self._jobs[job_id] = job
            self._prune_terminal_locked()

        def _worker() -> None:
            with self._lock:
                job.status = "running"
            try:
                out = fn()
                with self._lock:
                    job.result = out
                    job.status = "completed"
                    job.finished_at = time.time()
                    self._prune_terminal_locked()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job.error = str(exc)
                    job.status = "failed"
                    job.finished_at = time.time()
                    self._prune_terminal_locked()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return job

    def get(self, job_id: str) -> BridgeJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_recent(self, limit: int = 20) -> list[BridgeJob]:
        with self._lock:
            items = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return items[:limit]
