"""Tests for unified runtime path resolution (dev, frozen portable, Tauri desktop) and standalone launcher."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from app import runtime_paths
from app.services.project_workspace import get_projects_root
from app.services.task_store import TaskStore
from bridge_em.hfss_storage import get_hfss_jobs_root
from bridge_em.opensource_runner import get_opensource_jobs_root


def test_rf_data_dir_redirects_all_writable_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "user_data"
    monkeypatch.setenv("RF_DATA_DIR", str(data_dir))
    monkeypatch.delenv("RF_PROJECTS_DIR", raising=False)
    monkeypatch.delenv("RF_EXPORTS_DIR", raising=False)
    monkeypatch.delenv("RF_OPENSOURCE_JOBS_DIR", raising=False)

    assert runtime_paths.get_data_root() == data_dir.resolve()
    assert runtime_paths.get_projects_dir() == (data_dir / "projects").resolve()
    assert get_projects_root() == (data_dir / "projects").resolve()
    assert runtime_paths.get_exports_dir() == (data_dir / "exports").resolve()
    assert runtime_paths.get_hfss_jobs_dir() == (data_dir / "exports" / "hfss_jobs").resolve()
    assert get_hfss_jobs_root() == (data_dir / "exports" / "hfss_jobs").resolve()
    assert get_opensource_jobs_root() == (data_dir / "projects" / "_opensource_jobs").resolve()
    assert runtime_paths.get_tasks_db_path() == (data_dir / "data" / "tasks.db").resolve()
    assert runtime_paths.get_topology_library_dir() == (
        data_dir / "data" / "topology_library"
    ).resolve()

    store = TaskStore()
    assert store.db_path == (data_dir / "data" / "tasks.db").resolve()
    assert store.db_path.is_file()


def test_frozen_portable_and_desktop_bundle_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bundle_dir = tmp_path / "bundle_internal"
    (bundle_dir / "frontend_dist").mkdir(parents=True)
    (bundle_dir / "frontend_dist" / "index.html").write_text("<div id='root'></div>", encoding="utf-8")
    (bundle_dir / "bridge_em").mkdir(parents=True)
    (bundle_dir / "bridge_em" / "aedt_worker.py").write_text("# worker\n", encoding="utf-8")

    exe_dir = tmp_path / "portable_app"
    exe_dir.mkdir(parents=True)
    fake_exe = exe_dir / "RF_Filter_Designer.exe"
    fake_exe.write_bytes(b"MZ")
    (exe_dir / ".portable").write_text("portable", encoding="utf-8")

    monkeypatch.delenv("RF_DATA_DIR", raising=False)
    monkeypatch.delenv("RF_BUNDLE_ROOT", raising=False)
    monkeypatch.delenv("RF_FRONTEND_DIST_DIR", raising=False)
    monkeypatch.delenv("RF_OFFLINE_DESKTOP", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert runtime_paths.is_frozen_bundle() is True
    assert runtime_paths.get_bundle_root() == bundle_dir.resolve()
    assert runtime_paths.get_frontend_dist_dir() == (bundle_dir / "frontend_dist").resolve()
    assert runtime_paths.get_aedt_worker_script() == (bundle_dir / "bridge_em" / "aedt_worker.py").resolve()
    assert runtime_paths.get_data_root() == (exe_dir / "workspace_data").resolve()

    # Removing .portable marker switches writable data root to OS user data dir (never _MEIPASS)
    (exe_dir / ".portable").unlink()
    local_app = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.setenv("XDG_DATA_HOME", str(local_app))
    desktop_data = runtime_paths.get_data_root()
    assert desktop_data != bundle_dir.resolve()
    assert local_app.resolve() in desktop_data.parents or desktop_data.parent == local_app.resolve()


def test_run_server_pick_available_port_avoids_bound_port() -> None:
    import run_server

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = int(sock.getsockname()[1])
        chosen = run_server.pick_available_port("127.0.0.1", busy_port)
        assert chosen != busy_port
        assert chosen > 0
