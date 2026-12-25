"""Lightweight SQLite task result cache (tasks table storing JSON payloads)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.runtime_paths import get_tasks_db_path

DEFAULT_DB_PATH = get_tasks_db_path()


class TaskStore:
    """SQLite-backed task cache allowing idempotent result retrieval across reloads.

    Uses WAL mode, composite `(kind, timestamp DESC)` indexing, and thread-local
    pooled connections for low-latency concurrent reads/writes.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        pool_connections: bool = False,
    ) -> None:
        self.db_path = db_path if db_path is not None else get_tasks_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pool_connections = bool(pool_connections)
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._open_conns: dict[int, tuple[weakref.ref[threading.Thread] | None, sqlite3.Connection]] = {}
        self._init_schema()

    def _open_configured_connection(
        self, *, set_incremental_vacuum: bool = False
    ) -> sqlite3.Connection:
        # check_same_thread=False allows TaskStore.close() on MainThread / shutdown threads
        # to close worker-thread WAL handles cleanly without raising ProgrammingError;
        # per-thread exclusive query usage is enforced by self._local.
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        if set_incremental_vacuum:
            # Must execute before journal_mode=WAL initializes Page 1 on a fresh DB.
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA temp_store=MEMORY")
        return conn

    def _prune_dead_thread_conns_locked(self) -> list[sqlite3.Connection]:
        stale: list[sqlite3.Connection] = []
        dead_tids: list[int] = []
        for tid, (tref, conn) in self._open_conns.items():
            t = tref() if tref is not None else None
            if tref is not None and (t is None or not t.is_alive()):
                dead_tids.append(tid)
                stale.append(conn)
        for tid in dead_tids:
            self._open_conns.pop(tid, None)
        return stale

    def _get_connection(self) -> sqlite3.Connection:
        if not self._pool_connections:
            return self._open_configured_connection()
        local = self._local
        conn: sqlite3.Connection | None = getattr(local, "conn", None)
        if conn is not None:
            return conn
        conn = self._open_configured_connection()
        cur_thread = threading.current_thread()
        tid = threading.get_ident()
        try:
            tref: weakref.ref[threading.Thread] | None = weakref.ref(cur_thread)
        except TypeError:
            tref = None
        stale_conns: list[sqlite3.Connection] = []
        with self._conn_lock:
            stale_conns = self._prune_dead_thread_conns_locked()
            prev = self._open_conns.get(tid)
            if prev is not None and prev[1] is not conn:
                stale_conns.append(prev[1])
            self._open_conns[tid] = (tref, conn)
            # Re-bind on the current self._local in case close() swapped it concurrently
            self._local.conn = conn
        for stale in stale_conns:
            try:
                stale.close()
            except sqlite3.Error:
                pass
        return conn

    def close(self) -> None:
        """Close all tracked SQLite connections safely across threads."""
        with self._conn_lock:
            conns = [c for _ref, c in self._open_conns.values()]
            self._open_conns.clear()
            # Atomically replace thread-local storage so surviving worker threads
            # drop references to closed connections instead of hitting closed DB handles.
            self._local = threading.local()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            if not self._pool_connections:
                conn.close()

    def _init_schema(self) -> None:
        is_new_db = not self.db_path.exists() or self.db_path.stat().st_size == 0
        conn = self._open_configured_connection(set_incremental_vacuum=is_new_db)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    result TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_kind_ts ON tasks(kind, timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tasks_ts ON tasks(timestamp DESC)"
            )
            conn.commit()
        finally:
            conn.close()

    def save_result(
        self,
        kind: str,
        payload: dict[str, Any],
        task_id: str | None = None,
        max_per_kind: int = 30,
    ) -> str:
        tid = task_id or f"{kind}_{uuid.uuid4().hex[:10]}"
        ts = time.time()
        encoded = json.dumps(payload, allow_nan=False)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tasks (id, kind, result, timestamp) VALUES (?, ?, ?, ?)",
                (tid, kind, encoded, ts),
            )
            if max_per_kind > 0:
                conn.execute(
                    """
                    DELETE FROM tasks
                    WHERE kind = ?
                      AND id NOT IN (
                          SELECT id FROM tasks
                          WHERE kind = ?
                          ORDER BY timestamp DESC
                          LIMIT ?
                      )
                    """,
                    (kind, kind, max_per_kind),
                )
            conn.commit()
        return tid

    def get_result(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, kind, result, timestamp FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "kind": row[1],
            "result": json.loads(row[2]),
            "timestamp": row[3],
        }

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, kind, timestamp FROM tasks ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [{"id": r[0], "kind": r[1], "timestamp": r[2]} for r in rows]


task_store = TaskStore(pool_connections=True)
