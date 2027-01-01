"""Wave C backend reliability hardening + Wave D Windows build/CI modernization tests."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from app.core.synth import synthesize_coupling_matrix
from app.core.response import simulate_coupling_matrix
from app.services import aedt_worker_client, app_updater, external_asm_session
from app.services.aedt_worker_client import PersistentAedtWorker
from app.services.cat_vna import CatSessionManager
from app.services.external_asm_session import ExternalAsmSessionManager
from app.services.hfss_auto_asm_state import (
    AutoAsmJobState,
    recover_stale_auto_asm_states,
)
from app.services.project_workspace import (
    ProjectDataCorruptionError,
    load_managed_project,
    save_managed_project,
)
from app.services.scpi_vna import TcpSocketScpiVna
from app.services.touchstone import export_touchstone_s2p_string

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _reset_updater_module_state() -> Any:
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS.clear()
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()
    yield
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS.clear()
    with app_updater._CACHE_LOCK:
        app_updater._CHECK_CACHE.clear()


# --------------------------------------------------------------------------- #
# 1. app_updater: forced SHA-256 launch guard, tamper detection, concurrency
# --------------------------------------------------------------------------- #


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


class _FakeOpener:
    def __init__(self, responses: dict[str, bytes], default_payload: bytes | None = None) -> None:
        self._responses = responses
        self._default = default_payload

    def open(self, req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
        url = getattr(req, "full_url", "")
        payload = self._responses.get(url, self._default)
        if payload is None:
            raise FileNotFoundError(url)
        return _FakeHttpResponse(payload, content_length=len(payload))


def _wait_download_done(dl_id: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = app_updater.get_release_download_status(dl_id)
        if st["status"] in ("downloaded", "failed"):
            return st
        time.sleep(0.02)
    raise AssertionError("Download worker timed out")


def test_updater_launch_requires_verified_sha_and_detects_disk_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    payload = b"MZ-installer-payload"
    sha = hashlib.sha256(payload).hexdigest()
    url = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/setup.exe"
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_kw: _FakeOpener({}, default_payload=payload),
    )
    started_calls: list[str] = []
    monkeypatch.setattr(
        app_updater.os,
        "startfile",
        lambda p: started_calls.append(str(p)),
        raising=False,
    )

    # 1. Downloaded without any SHA-256 digest -> launching .exe must be refused.
    no_sha_job = app_updater.start_release_asset_download(asset_url=url, asset_name="nosha.exe")
    no_sha_done = _wait_download_done(no_sha_job["download_id"])
    assert no_sha_done["status"] == "downloaded"
    assert no_sha_done["sha256_verified"] is False
    with pytest.raises(ValueError) as exc_no_sha:
        app_updater.launch_downloaded_installer(no_sha_job["download_id"])
    msg_no_sha = str(exc_no_sha.value)
    assert "SHA-256" in msg_no_sha and "仅允许打开" in msg_no_sha and "手动核验" in msg_no_sha
    assert started_calls == []

    # 2. Verified download launches normally.
    ok_job = app_updater.start_release_asset_download(
        asset_url=url,
        asset_name="setup.exe",
        expected_sha256=f"sha256:{sha}",
    )
    ok_done = _wait_download_done(ok_job["download_id"])
    assert ok_done["status"] == "downloaded"
    assert ok_done["sha256_verified"] is True
    saved_path = Path(ok_done["saved_path"])
    assert saved_path.read_bytes() == payload
    launched = app_updater.launch_downloaded_installer(ok_job["download_id"])
    expected_starts = 1 if os.name == "nt" else 0
    if os.name == "nt":
        assert launched["launched"] is True and launched["mode"] == "installer"
    else:
        assert launched["launched"] is False and launched["mode"] == "manual"
    assert len(started_calls) == expected_starts

    # 3. Tampering with the on-disk installer after download must block launch.
    saved_path.write_bytes(b"tampered-on-disk-bytes")
    with pytest.raises(ValueError) as exc_tamper:
        app_updater.launch_downloaded_installer(ok_job["download_id"])
    assert "SHA-256" in str(exc_tamper.value) and "篡改" in str(exc_tamper.value)
    assert len(started_calls) == expected_starts
    assert app_updater.get_release_download_status(ok_job["download_id"])["sha256_verified"] is False


def test_updater_download_isolation_eviction_and_orphan_part_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_updater, "get_exports_dir", lambda: tmp_path)
    payload_a = b"installer-version-A"
    payload_b = b"installer-version-B-longer"
    sha_a = hashlib.sha256(payload_a).hexdigest()
    sha_b = hashlib.sha256(payload_b).hexdigest()
    url_a = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.4.0/setup.exe"
    url_b = "https://github.com/MingHu99/RF-Filter-Designer/releases/download/v0.5.0/setup.exe"
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a, **_kw: _FakeOpener({url_a: payload_a, url_b: payload_b}),
    )

    # Pre-existing orphan .part files must be cleaned; an active job's .part must survive.
    updates_dir = tmp_path / "updates"
    (updates_dir / "upd_orphan").mkdir(parents=True, exist_ok=True)
    orphan_part = updates_dir / "upd_orphan" / ".setup.exe.upd_orphan.part"
    orphan_part.write_bytes(b"orphan")
    active_part = updates_dir / "upd_active" / ".setup.exe.upd_active.part"
    active_part.parent.mkdir(parents=True, exist_ok=True)
    active_part.write_bytes(b"active")
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS["upd_active"] = {
            "download_id": "upd_active",
            "status": "downloading",
            "created_at": time.time(),
        }

    job_a = app_updater.start_release_asset_download(
        asset_url=url_a,
        asset_name="setup.exe",
        expected_sha256=sha_a,
    )
    job_b = app_updater.start_release_asset_download(
        asset_url=url_b,
        asset_name="setup.exe",
        expected_sha256=sha_b,
    )
    done_a = _wait_download_done(job_a["download_id"])
    done_b = _wait_download_done(job_b["download_id"])
    assert done_a["status"] == "downloaded" and done_b["status"] == "downloaded"
    path_a = Path(done_a["saved_path"])
    path_b = Path(done_b["saved_path"])
    assert path_a != path_b
    assert path_a.parent.name == job_a["download_id"]
    assert path_b.parent.name == job_b["download_id"]
    assert path_a.name == path_b.name == "setup.exe"
    assert path_a.read_bytes() == payload_a
    assert path_b.read_bytes() == payload_b
    assert not orphan_part.exists()
    assert active_part.exists()

    # Bounded _DOWNLOAD_JOBS evicts oldest terminal records before adding new jobs.
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS.clear()
    monkeypatch.setattr(app_updater, "_MAX_DOWNLOAD_JOBS", 2)
    with app_updater._DL_LOCK:
        app_updater._DOWNLOAD_JOBS["upd_old_1"] = {
            "download_id": "upd_old_1",
            "status": "failed",
            "created_at": 1.0,
        }
        app_updater._DOWNLOAD_JOBS["upd_old_2"] = {
            "download_id": "upd_old_2",
            "status": "failed",
            "created_at": 2.0,
        }
    job_c = app_updater.start_release_asset_download(
        asset_url=url_a,
        asset_name="setup.exe",
        expected_sha256=sha_a,
    )
    _wait_download_done(job_c["download_id"])
    with app_updater._DL_LOCK:
        assert "upd_old_1" not in app_updater._DOWNLOAD_JOBS
        assert "upd_old_2" in app_updater._DOWNLOAD_JOBS
        assert len(app_updater._DOWNLOAD_JOBS) <= 2


# --------------------------------------------------------------------------- #
# 2. aedt_worker_client: owned Ansys PID cleanup on timeout / crash / force
# --------------------------------------------------------------------------- #


class _RecordingStdin(io.StringIO):
    """StringIO that keeps its captured text readable after close()."""

    def close(self) -> None:
        return None


class _FakeAedtProc:
    def __init__(
        self,
        *,
        initially_exited: bool = False,
        wait_timeout: bool = False,
        block_readline: bool = False,
        clean_quit: bool = False,
    ) -> None:
        self.returncode: int | None = 7 if initially_exited else None
        self._wait_timeout = wait_timeout
        self._clean_quit = clean_quit
        self.stdin = _RecordingStdin()
        self.stdout = self
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        if block_readline:
            self._readline = self._blocking_readline
        else:
            self._readline = self._empty_readline

    def _blocking_readline(self) -> str:
        time.sleep(0.4)
        return ""

    def _empty_readline(self) -> str:
        return ""

    def readline(self) -> str:
        return self._readline()

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self._wait_timeout and self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout or 0)
        if self._clean_quit and self.returncode is None:
            self.returncode = 0
        if self.terminated or self.killed:
            if self.returncode is None:
                self.returncode = 1
        return int(self.returncode or 0)

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = 1

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = 9

    def close(self) -> None:
        return None


def _make_worker_with_proc(proc: _FakeAedtProc, owned_pid: int = 4321) -> PersistentAedtWorker:
    worker = PersistentAedtWorker(Path("python.exe"), Path("worker.py"), Path("."))
    worker._proc = proc  # type: ignore[assignment]
    worker._owned_aedt_pid = owned_pid
    return worker


def test_aedt_worker_close_cleans_owned_pid_on_crash_force_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_calls: list[int] = []

    def _fake_cleanup(pid: int) -> bool:
        cleanup_calls.append(pid)
        return True

    monkeypatch.setattr(aedt_worker_client, "_terminate_owned_aedt_process", _fake_cleanup)

    # 1. Worker crashed before close (poll() is not None, no clean quit).
    crash_proc = _FakeAedtProc(initially_exited=True)
    _make_worker_with_proc(crash_proc).close()
    assert cleanup_calls == [4321]

    # 2. force=True always performs fallback cleanup.
    cleanup_calls.clear()
    force_proc = _FakeAedtProc()
    _make_worker_with_proc(force_proc, owned_pid=5555).close(force=True)
    assert force_proc.terminated is True
    assert cleanup_calls == [5555]

    # 3. Quit wait timeout -> force-kill tree.
    cleanup_calls.clear()
    timeout_proc = _FakeAedtProc(wait_timeout=True)
    _make_worker_with_proc(timeout_proc, owned_pid=6666).close(quit_timeout_s=0.05)
    assert timeout_proc.terminated is True
    assert cleanup_calls == [6666]

    # 4. Clean quit handshake must NOT call taskkill fallback.
    cleanup_calls.clear()
    clean_proc = _FakeAedtProc(clean_quit=True)
    _make_worker_with_proc(clean_proc, owned_pid=7777).close()
    assert "quit" in clean_proc.stdin.getvalue()
    assert cleanup_calls == []

    # 5. Orphaned owned PID with no proc object is still cleaned up.
    cleanup_calls.clear()
    orphan_worker = PersistentAedtWorker(Path("python.exe"), Path("worker.py"), Path("."))
    orphan_worker._owned_aedt_pid = 8888
    orphan_worker.close()
    assert cleanup_calls == [8888]


def test_aedt_worker_send_timeout_and_crash_trigger_owned_pid_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_calls: list[int] = []
    monkeypatch.setattr(
        aedt_worker_client,
        "_terminate_owned_aedt_process",
        lambda pid: (cleanup_calls.append(pid), True)[1],
    )

    timeout_proc = _FakeAedtProc(block_readline=True)
    worker = _make_worker_with_proc(timeout_proc, owned_pid=9001)
    with pytest.raises(TimeoutError):
        worker._send({"cmd": "solve"}, timeout_s=0.05)
    assert cleanup_calls == [9001]
    assert timeout_proc.terminated is True
    assert worker._owned_aedt_pid is None

    cleanup_calls.clear()
    crash_proc = _FakeAedtProc(initially_exited=True)
    crash_worker = _make_worker_with_proc(crash_proc, owned_pid=9002)
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        crash_worker._send({"cmd": "solve"}, timeout_s=1.0)
    assert cleanup_calls == [9002]


def test_aedt_terminate_owned_process_revalidates_image_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aedt_worker_client.os, "name", "nt")
    run_calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        run_calls.append(list(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(aedt_worker_client.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        aedt_worker_client.subprocess,
        "check_output",
        lambda *_a, **_kw: '"ansysedt.exe","4242","Console","1","100,000 K"\n',
    )
    assert aedt_worker_client._terminate_owned_aedt_process(4242) is True
    assert run_calls and run_calls[0][:2] == ["taskkill", "/PID"]
    assert "/T" in run_calls[0] and "/F" in run_calls[0]

    run_calls.clear()
    monkeypatch.setattr(
        aedt_worker_client.subprocess,
        "check_output",
        lambda *_a, **_kw: '"notepad.exe","4242","Console","1","10,000 K"\n',
    )
    assert aedt_worker_client._terminate_owned_aedt_process(4242) is False
    assert run_calls == []


# --------------------------------------------------------------------------- #
# 3. project_workspace: manifest SHA-256, .bak recovery, no silent {}
# --------------------------------------------------------------------------- #


def test_project_workspace_manifest_checksums_backup_recovery_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    bundle_v1 = {
        "name": "Integrity Test",
        "structure": {
            "spec": {"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
            "cavity_config": {"filterKind": "v1-kind"},
        },
        "data": {"em_space_mapping": {"tag": "v1"}},
    }
    bundle_v2 = {
        "name": "Integrity Test",
        "structure": {
            "spec": {"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
            "cavity_config": {"filterKind": "v2-kind"},
        },
        "data": {"em_space_mapping": {"tag": "v2"}},
    }
    m1 = save_managed_project("integrity_proj", bundle_v1)
    assert m1["generation"] == 1
    pdir = tmp_path / "projects" / "integrity_proj"
    # Leftover staging dir from a simulated crash must be cleaned automatically on save.
    stale_staging = pdir / ".staging_deadbeef"
    stale_staging.mkdir(parents=True, exist_ok=True)
    (stale_staging / "junk.txt").write_text("junk", encoding="utf-8")
    m2 = save_managed_project("integrity_proj", bundle_v2)
    assert m2["generation"] == 2
    assert not stale_staging.exists()
    assert not list(pdir.glob(".staging_*"))

    # Manifest records SHA-256 for every JSON shard and generation counter.
    manifest = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
    assert manifest["generation"] == 2
    file_sha = manifest["file_sha256"]
    for rel_key in (
        "structure/spec.json",
        "structure/matrix.json",
        "structure/cavity_config.json",
        "data/synthesis.json",
        "data/em_sim.json",
        "data/bench_cat_cme.json",
        "data/reliability.json",
    ):
        assert rel_key in file_sha
        assert hashlib.sha256((pdir / rel_key).read_bytes()).hexdigest() == file_sha[rel_key]

    # Previous generation retained as .bak (manifest and shards).
    assert (pdir / "project.json.bak").is_file()
    assert (pdir / "structure" / "spec.json.bak").is_file()
    assert (pdir / "data" / "em_sim.json.bak").is_file()
    assert (pdir / "data" / "em_sim.json.bak").read_text(encoding="utf-8") != (
        pdir / "data" / "em_sim.json"
    ).read_text(encoding="utf-8")

    # 1. JSON syntax corruption -> recover silently from sibling .bak, restore file + manifest hash.
    (pdir / "data" / "em_sim.json").write_text("{corrupt json", encoding="utf-8")
    recovered = load_managed_project("integrity_proj")
    assert recovered["cached_results"]["em_space_mapping"] == {"tag": "v1"}
    restored_em = pdir / "data" / "em_sim.json"
    json.loads(restored_em.read_text(encoding="utf-8"))
    manifest_after = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
    assert manifest_after["file_sha256"]["data/em_sim.json"] == hashlib.sha256(
        restored_em.read_bytes()
    ).hexdigest()
    assert "data/em_sim.json" in manifest_after["recovered_from_backup"]

    # 2. Valid JSON with tampered content (hash mismatch) -> also recover from .bak.
    cavity_target = pdir / "structure" / "cavity_config.json"
    original_live = cavity_target.read_text(encoding="utf-8")
    assert json.loads(original_live)["cavity_config"] == {"filterKind": "v2-kind"}
    tampered_doc = json.loads(original_live)
    tampered_doc["cavity_config"] = {"filterKind": "tampered-kind"}
    cavity_target.write_text(json.dumps(tampered_doc), encoding="utf-8")
    recovered2 = load_managed_project("integrity_proj")
    assert recovered2["cavity_config"] == {"filterKind": "v1-kind"}

    # 3. Unrecoverable corruption (no valid .bak) must raise a readable error with filename.
    (pdir / "data" / "em_sim.json.bak").unlink()
    (pdir / "data" / "em_sim.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ProjectDataCorruptionError) as exc_info:
        load_managed_project("integrity_proj")
    assert "data/em_sim.json" in str(exc_info.value)
    assert isinstance(exc_info.value, ValueError)


# --------------------------------------------------------------------------- #
# 4. hfss_auto_asm_state stale healing + external_asm_session caps/checkpoint
# --------------------------------------------------------------------------- #


def test_hfss_auto_asm_state_recovers_stale_running_jobs(tmp_path: Path) -> None:
    now = time.time()

    def _write_job(name: str, status: str) -> Path:
        job_dir = tmp_path / name
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "auto_asm_state.json").write_text(
            json.dumps(
                {
                    "job_id": name,
                    "job_dir": str(job_dir),
                    "status": status,
                    "stage": "solving",
                    "message": "old",
                    "started_at": now - 600.0,
                }
            ),
            encoding="utf-8",
        )
        return job_dir

    stale_dir = _write_job("job_stale", "running")
    _write_job("job_starting", "starting")
    active_lease_dir = _write_job("job_active_lease", "running")
    (active_lease_dir / ".job_lease.json").write_text(
        json.dumps({"job_id": "job_active_lease", "pid": os.getpid(), "updated_at": now}),
        encoding="utf-8",
    )
    _write_job("job_active_arg", "verifying_full")
    _write_job("job_done", "completed")

    recovered = recover_stale_auto_asm_states(
        tmp_path,
        active_job_ids=["job_active_arg"],
        now=now,
    )
    recovered_ids = sorted(str(doc["job_id"]) for doc in recovered)
    assert recovered_ids == ["job_stale", "job_starting"]

    stale_doc = json.loads((stale_dir / "auto_asm_state.json").read_text(encoding="utf-8"))
    assert stale_doc["status"] == "interrupted"
    assert stale_doc["previous_status"] == "running"
    assert stale_doc["finished_at"] == pytest.approx(now)
    assert "interrupted" in str(stale_doc["message"])
    active_doc = json.loads(
        (active_lease_dir / "auto_asm_state.json").read_text(encoding="utf-8")
    )
    assert active_doc["status"] == "running"
    done_doc = json.loads((tmp_path / "job_done" / "auto_asm_state.json").read_text(encoding="utf-8"))
    assert done_doc["status"] == "completed"

    state = AutoAsmJobState(job_id="x", job_dir=tmp_path, status="completed")
    as_dict = state.to_dict()
    assert "started_at" in as_dict and "finished_at" in as_dict


def _start_waveguide_session(manager: ExternalAsmSessionManager) -> dict[str, Any]:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    return manager.start_session(
        filter_kind="waveguide_iris",
        target_matrix=cm.matrix.tolist(),
        topology="inline",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        base_payload={"filter_kind": "waveguide_iris", "band_name": "WR-90"},
        target_rl_db=20.0,
    )


def test_external_asm_session_caps_history_snapshots_and_persists_iteration_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(external_asm_session, "_MAX_HISTORY", 2)
    monkeypatch.setattr(external_asm_session, "_MAX_SNAPSHOTS", 2)
    storage = tmp_path / "ckpt_hist"
    manager = ExternalAsmSessionManager(storage_dir=storage)
    started = _start_waveguide_session(manager)
    sid = started["session_id"]
    assert started["matrix_hash"] and started["design_signature"]
    assert started["checkpoint_persisted"] is True

    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    sim = simulate_coupling_matrix(cm, center_freq_mhz=10000.0, bandwidth_mhz=300.0, num_points=101)
    base_s2p = export_touchstone_s2p_string(sim, name="wave_d_hist")
    for idx in range(4):
        step = manager.step_session(sid, s2p_text=f"! step {idx}\n{base_s2p}")
        assert step["iteration_count"] == idx + 1
        assert len(step["history"]) <= 2
        assert step["checkpoint_persisted"] is True
        doc = json.loads((storage / f"{sid}.json").read_text(encoding="utf-8"))
        assert doc["iteration_count"] == idx + 1
        assert doc["history"] and len(doc["history"]) <= 2
        assert len(doc["snapshots"]) <= 2
        assert doc["matrix_hash"] == started["matrix_hash"]
        assert doc["design_signature"] == started["design_signature"]


def test_external_asm_session_checkpoint_failure_is_exposed_and_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = tmp_path / "ckpt_fail"
    manager = ExternalAsmSessionManager(storage_dir=storage)
    orig_replace = external_asm_session.os.replace

    def _boom_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(external_asm_session.os, "replace", _boom_replace)
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    mat = cm.matrix.tolist()
    payload = {
        "filter_kind": "microstrip_hairpin",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "matrix": mat,
    }
    with caplog.at_level(logging.WARNING, logger="rf_filter.external_asm_session"):
        started = manager.start_session(
            filter_kind="microstrip_hairpin",
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            topology="folded",
            target_matrix=mat,
            base_payload=payload,
            target_rl_db=20.0,
        )
    assert started["checkpoint_persisted"] is False
    assert "simulated disk full" in str(started["checkpoint_error"])
    assert any("checkpoint persist failed" in rec.getMessage() for rec in caplog.records)
    assert not list(storage.glob("*.tmp"))
    assert not (storage / f"{started['session_id']}.json").exists()

    # Once disk writes recover, next checkpoint save flips the exposed flag back to True.
    monkeypatch.setattr(external_asm_session.os, "replace", orig_replace)
    rolled = manager.rollback_session(started["session_id"], target_iteration=0)
    assert rolled["checkpoint_persisted"] is True
    assert rolled["checkpoint_error"] is None
    assert (storage / f"{started['session_id']}.json").is_file()


def test_external_asm_session_prunes_stale_and_overlimit_disk_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(external_asm_session, "_MAX_CHECKPOINTS", 2)
    monkeypatch.setattr(external_asm_session, "_CHECKPOINT_TTL_S", 100.0)
    monkeypatch.setattr(external_asm_session, "_CHECKPOINT_TMP_MAX_AGE_S", 10.0)
    storage = tmp_path / "ckpt_prune"
    manager = ExternalAsmSessionManager(storage_dir=storage)

    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    mat = cm.matrix.tolist()
    payload = {
        "filter_kind": "microstrip_hairpin",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "matrix": mat,
    }
    s_active = manager.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=mat,
        base_payload=payload,
        target_rl_db=20.0,
    )["session_id"]
    s_evict = manager.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=mat,
        base_payload=payload,
        target_rl_db=20.0,
    )["session_id"]
    now = time.time()

    def _fake_ckpt(name: str, updated_at: float) -> Path:
        fp = storage / f"{name}.json"
        fp.write_text(
            json.dumps({"session_id": name, "updated_at": updated_at, "history": []}),
            encoding="utf-8",
        )
        return fp

    stale1 = _fake_ckpt("asm_stale_1", now - 1000.0)
    fresh1 = _fake_ckpt("asm_fresh_1", now - 1.0)
    fresh2 = _fake_ckpt("asm_fresh_2", now - 2.0)
    fresh3 = _fake_ckpt("asm_fresh_3", now - 3.0)
    old_tmp = storage / "asm_orphan.123.tmp"
    old_tmp.write_text("tmp", encoding="utf-8")
    os.utime(old_tmp, (now - 100.0, now - 100.0))
    fresh_tmp = storage / "asm_new.456.tmp"
    fresh_tmp.write_text("tmp", encoding="utf-8")

    # Expire only s_evict; s_active stays in memory and must never be pruned.
    assert s_evict in manager._sessions and s_active in manager._sessions
    manager._sessions[s_evict].last_access = time.monotonic() - (
        external_asm_session._IDLE_TTL_S + 100.0
    )
    manager._evict_expired()

    assert not stale1.exists()
    assert not old_tmp.exists()
    assert fresh_tmp.exists()
    assert (storage / f"{s_active}.json").is_file()
    assert s_evict not in manager._sessions
    # Expired session's fresh checkpoint + fresh1 are the 2 newest survivors; fresh2/fresh3 pruned.
    assert (storage / f"{s_evict}.json").is_file()
    assert fresh1.exists()
    assert not fresh2.exists()
    assert not fresh3.exists()


# --------------------------------------------------------------------------- #
# 5. SCPI TCP timeout -> close bad socket -> reconnect + replay init/sweep
# --------------------------------------------------------------------------- #


class _FlakyScpiTcpServer:
    def __init__(self, idn: str = "Ceyear,3672C,SN0042,V2.1", delay_s: float = 0.8) -> None:
        self.idn = idn
        self.delay_s = delay_s
        self.n_pts = 21
        self.f_start_hz = 2.3e9
        self.f_stop_hz = 2.5e9
        self.selected_param = "S11"
        self.drop_next_freq_query = True
        self.connections: list[list[str]] = []
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2.0)
                idx = len(self.connections)
                cmds: list[str] = []
                self.connections.append(cmds)
                buf = b""
                while not self._stop.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except (TimeoutError, OSError):
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        cmd = raw_line.decode("ascii", errors="replace").strip()
                        if not cmd:
                            continue
                        cmds.append(cmd)
                        reply = self._handle_cmd(idx, cmd)
                        if reply == "__DROP__":
                            # Simulate a stalled instrument longer than the client timeout.
                            time.sleep(self.delay_s)
                            break
                        if reply is not None:
                            try:
                                conn.sendall((reply + "\n").encode("ascii"))
                            except OSError:
                                break

    def _handle_cmd(self, conn_idx: int, cmd: str) -> str | None:
        up = cmd.upper()
        if up == "*IDN?":
            return self.idn
        if up.endswith("CORR:STAT?"):
            return "1"
        if "FREQ:STAR" in up:
            self.f_start_hz = float(cmd.split()[-1])
            return None
        if "FREQ:STOP" in up:
            self.f_stop_hz = float(cmd.split()[-1])
            return None
        if "SWE:POIN" in up:
            self.n_pts = int(float(cmd.split()[-1]))
            return None
        if "PAR:SEL" in up:
            if "S21" in up or "PAR2" in up:
                self.selected_param = "S21"
            elif "S22" in up or "PAR3" in up:
                self.selected_param = "S22"
            else:
                self.selected_param = "S11"
            return None
        if "FREQ:DATA?" in up or "DATA:STIM?" in up:
            if self.drop_next_freq_query:
                self.drop_next_freq_query = False
                return "__DROP__"
            freqs = np.linspace(self.f_start_hz, self.f_stop_hz, self.n_pts)
            return ",".join(f"{f:.3f}" for f in freqs)
        if "SDATA" in up or "SDAT?" in up:
            re_val, im_val = (0.85, -0.15) if self.selected_param == "S21" else (0.05, 0.03)
            pairs = [f"{re_val:.6f},{im_val:.6f}" for _ in range(self.n_pts)]
            return ",".join(pairs)
        if "?" in cmd:
            return "1"
        return None

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def test_tcp_scpi_vna_reconnects_and_replays_init_sweep_after_timeout() -> None:
    srv = _FlakyScpiTcpServer()
    try:
        with TcpSocketScpiVna("127.0.0.1", srv.port, timeout_s=0.6) as vna:
            vna.configure_sweep(2350.0, 2450.0, 25)
            frame = vna.capture_sweep()
        assert frame.freq_mhz.size == 25
        assert abs(float(frame.freq_mhz[0]) - 2350.0) < 1e-3
        assert abs(float(frame.freq_mhz[-1]) - 2450.0) < 1e-3
        assert len(srv.connections) >= 2
        second_cmds = srv.connections[1]
        second_up = [c.upper() for c in second_cmds]
        assert any("FREQ:STAR" in c for c in second_up)
        assert any("SWE:POIN" in c for c in second_up)
        init_cmd = vna.dialect.init_trace_cmds[0]
        all_cmds = [cmd for conn in srv.connections for cmd in conn]
        assert all_cmds.count(init_cmd) >= 2
    finally:
        srv.close()


def test_cat_session_resilient_capture_retries_once_on_transient_timeout() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=51)
    frame = SimpleNamespace(
        freq_mhz=sim.freq_mhz,
        s11=sim.s11,
        s21=sim.s21,
        s22=sim.s22,
        timestamp=time.time(),
    )

    class _FlakyVna:
        def __init__(self) -> None:
            self.calls = 0
            self.reconnects = 0

        def capture_sweep(self) -> Any:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("transient stall")
            return frame

        def reconnect(self) -> None:
            self.reconnects += 1

    vna = _FlakyVna()
    mgr = CatSessionManager()
    captured = mgr._capture_sweep_resilient(SimpleNamespace(vna=vna))  # type: ignore[arg-type]
    assert captured is frame
    assert vna.calls == 2
    assert vna.reconnects == 1


# --------------------------------------------------------------------------- #
# 6. build_cython_core: recursive discovery, SHA-256 fingerprints, incremental
# --------------------------------------------------------------------------- #


def _load_build_cython_module() -> Any:
    script_path = REPO_ROOT / "packaging" / "build_cython_core.py"
    spec = importlib.util.spec_from_file_location("build_cython_core_wave_d", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cython_discovery_is_recursive_and_audit_checks_subpackages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bc = _load_build_cython_module()
    stage = tmp_path / "stage"
    files = [
        "app/core/__init__.py",
        "app/core/alpha.py",
        "app/core/nested/__init__.py",
        "app/core/nested/beta.py",
        "app/core/nested/deep/gamma.py",
        "app/core/__pycache__/ignored.py",
        "app/services/__init__.py",
        "app/services/svc.py",
        "app/services/__pycache__/ignored_svc.py",
        "bridge_em/__init__.py",
        "bridge_em/geom.py",
        "bridge_em/server.py",
        "bridge_em/aedt_worker.py",
        "bridge_em/sub/__init__.py",
        "bridge_em/sub/mod.py",
    ]
    for rel in files:
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")

    targets = dict(bc._discover_targets(stage))
    assert set(targets) == {
        "app.core.alpha",
        "app.core.nested.beta",
        "app.core.nested.deep.gamma",
        "app.services.svc",
        "bridge_em.geom",
        "bridge_em.sub.mod",
    }
    assert targets["app.core.nested.deep.gamma"].as_posix() == "app/core/nested/deep/gamma.py"
    assert all("__pycache__" not in p.as_posix() for p in targets.values())

    # Repo-tree discovery uses the same recursive ignore rules.
    repo = tmp_path / "repo"
    backend = repo / "backend"
    for rel in (
        "app/core/a.py",
        "app/core/sub/b.py",
        "app/core/__pycache__/skip.py",
        "app/services/s.py",
        "bridge_em/g.py",
        "bridge_em/server.py",
        "bridge_em/sub/h.py",
    ):
        target = backend / rel if rel.startswith("app/") else repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(bc, "BACKEND_DIR", backend)
    monkeypatch.setattr(bc, "REPO_ROOT", repo)
    repo_files = {p.relative_to(repo).as_posix() for p in bc._discover_repo_source_files()}
    assert "backend/app/core/sub/b.py" in repo_files
    assert "bridge_em/sub/h.py" in repo_files
    assert "backend/app/core/__pycache__/skip.py" not in repo_files
    assert "bridge_em/server.py" not in repo_files

    # --audit-bundle recursive plain-.py leak scan catches nested subpackage leaks.
    bundle_dir = tmp_path / "bundle"
    internal = bundle_dir / "_internal"
    for rel in (
        "app/services/leak.py",
        "app/services/nested/deep/leak2.py",
        "bridge_em/server.py",
        "bridge_em/aedt_worker.py",
        "app/core/__init__.py",
        "app/core/__pycache__/pyc_only.py",
    ):
        target = internal / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
    leaked = bc._find_leaked_protected_py_files(internal, bundle_dir)
    assert sorted(leaked) == [
        str(Path("_internal/app/services/leak.py")),
        str(Path("_internal/app/services/nested/deep/leak2.py")),
    ]


def test_cython_module_sha256_fingerprints_and_incremental_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bc = _load_build_cython_module()
    stage = tmp_path / "stage"
    a_py = stage / "app" / "core" / "a.py"
    b_py = stage / "app" / "core" / "b.py"
    a_py.parent.mkdir(parents=True, exist_ok=True)
    a_py.write_text("value = 1\n", encoding="utf-8")
    b_py.write_text("value = 2\n", encoding="utf-8")
    a_pyd = a_py.parent / "a.cp312-win_amd64.pyd"
    a_pyd.write_bytes(b"fake-pyd")

    fp = bc._compute_build_fingerprint(["/O1", "/GL-", "/DNDEBUG"], [])
    fp_hash = bc._fingerprint_hash(fp)
    assert "cython_version" in fp and "python_version" in fp
    assert fp["compile_args"] == ["/O1", "/GL-", "/DNDEBUG"]

    # VERSION content must never affect module cache keys.
    monkeypatch.setattr(bc, "REPO_ROOT", tmp_path)
    (tmp_path / "VERSION").write_text("1.2.3", encoding="utf-8")
    fp_a1 = bc._compute_module_fingerprint(a_py, fp)
    assert fp_a1["source_sha256"] == hashlib.sha256(a_py.read_bytes()).hexdigest()
    assert fp_a1["build_fingerprint"] == fp_hash
    assert len(fp_a1["cache_key"]) == 64
    (tmp_path / "VERSION").write_text("9.9.9", encoding="utf-8")
    fp_a2 = bc._compute_module_fingerprint(a_py, fp)
    assert fp_a2["cache_key"] == fp_a1["cache_key"]

    targets = [("app.core.a", Path("app/core/a.py")), ("app.core.b", Path("app/core/b.py"))]
    current_fps = {
        mod: bc._compute_module_fingerprint(stage / rel, fp) for mod, rel in targets
    }
    prev_manifest = {
        "module_fingerprints": {
            "app.core.a": current_fps["app.core.a"],
            "app.core.b": current_fps["app.core.b"],
        }
    }
    reused, recompile = bc._select_incremental_targets(targets, stage, prev_manifest, current_fps)
    assert [m for m, _ in reused] == ["app.core.a"]
    assert [m for m, _ in recompile] == ["app.core.b"]

    # Source content change -> only that module is recompiled.
    a_py.write_text("value = 42\n", encoding="utf-8")
    changed_fps = {
        mod: bc._compute_module_fingerprint(stage / rel, fp) for mod, rel in targets
    }
    reused2, recompile2 = bc._select_incremental_targets(
        targets,
        stage,
        {
            "module_fingerprints": {
                "app.core.a": current_fps["app.core.a"],
                "app.core.b": current_fps["app.core.b"],
            }
        },
        changed_fps,
    )
    assert reused2 == []
    assert sorted(m for m, _ in recompile2) == ["app.core.a", "app.core.b"]

    # Toolchain/compile-arg fingerprint change invalidates even unchanged sources.
    b_pyd = b_py.parent / "b.cp312-win_amd64.pyd"
    b_pyd.write_bytes(b"fake-pyd-b")
    fp_changed = bc._compute_build_fingerprint(["/O2"], [])
    new_fps = {
        mod: bc._compute_module_fingerprint(stage / rel, fp_changed) for mod, rel in targets
    }
    reused3, recompile3 = bc._select_incremental_targets(
        targets,
        stage,
        {
            "module_fingerprints": {
                "app.core.a": changed_fps["app.core.a"],
                "app.core.b": changed_fps["app.core.b"],
            }
        },
        new_fps,
    )
    assert reused3 == []
    assert sorted(m for m, _ in recompile3) == ["app.core.a", "app.core.b"]

    # Legacy manifests without module_fingerprints force a full rebuild.
    reused4, recompile4 = bc._select_incremental_targets(targets, stage, {"compiled_modules": []}, new_fps)
    assert reused4 == []
    assert len(recompile4) == 2

    # Removed modules have their stale binaries pruned from an incremental stage.
    stale_pyd = a_py.parent / "gone.cp312-win_amd64.pyd"
    stale_pyd.write_bytes(b"stale")
    pruned = bc._prune_removed_module_binaries(
        stage,
        {"module_fingerprints": {"app.core.gone": {"cache_key": "x"}}},
        {"app.core.a", "app.core.b"},
    )
    assert not stale_pyd.exists()
    assert any("gone" in p for p in pruned)


# --------------------------------------------------------------------------- #
# 7. Workflow YAML & PowerShell syntax validation
# --------------------------------------------------------------------------- #


def test_github_workflows_yaml_valid_and_modern_node24_actions() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    parsed: dict[str, Any] = {}
    for wf in sorted(workflows_dir.glob("*.yml")):
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(doc, dict), wf.name
        assert "jobs" in doc and isinstance(doc["jobs"], dict), wf.name
        parsed[wf.name] = doc

    release_text = (workflows_dir / "release-windows.yml").read_text(encoding="utf-8")
    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    for expected in (
        "actions/checkout@v6",
        "pnpm/action-setup@v5",
        "actions/setup-node@v6",
        "astral-sh/setup-uv@v7",
        "actions/upload-artifact@v7",
        "softprops/action-gh-release@v3",
        "actions/cache@v5",
        "uv sync --frozen --no-dev",
        "build_pkg/cython_stage",
        "-ReuseCythonStage",
        "compression-level: 0",
        "restore-keys:",
    ):
        assert expected in release_text, expected
    for legacy in (
        "actions/checkout@v4",
        "pnpm/action-setup@v4",
        "actions/setup-node@v4",
        "astral-sh/setup-uv@v5",
        "actions/upload-artifact@v4",
        "actions/download-artifact@v4",
        "softprops/action-gh-release@v2",
    ):
        assert legacy not in release_text, legacy
        assert legacy not in ci_text, legacy
    for expected_ci in (
        "actions/checkout@v6",
        "pnpm/action-setup@v5",
        "actions/setup-node@v6",
        "astral-sh/setup-uv@v7",
        "actions/upload-artifact@v7",
        "actions/download-artifact@v7",
    ):
        assert expected_ci in ci_text, expected_ci

    # Cython cache key depends on protected sources + build script + uv.lock, never VERSION.
    cache_line = next(
        line for line in release_text.splitlines() if line.strip().startswith("key: cython-stage-")
    )
    assert "hashFiles(" in cache_line
    assert "backend/app/core/**/*.py" in cache_line
    assert "backend/app/services/**/*.py" in cache_line
    assert "bridge_em/**/*.py" in cache_line
    assert "packaging/build_cython_core.py" in cache_line
    assert "backend/uv.lock" in cache_line
    assert "VERSION" not in cache_line
    assert {"release-windows.yml", "ci.yml"} <= set(parsed)


def test_build_release_ps1_parses_and_uses_safe_tauri_config_override() -> None:
    script_path = REPO_ROOT / "scripts" / "build_release.ps1"
    script_text = script_path.read_text(encoding="utf-8")
    assert "--incremental" in script_text
    assert "-ReuseCythonStage" in script_text or "$ReuseCythonStage" in script_text
    assert "tauri_build_override.json" in script_text
    assert '{"build":{"beforeBuildCommand":""}}' in script_text
    assert "pnpm dlx @tauri-apps/cli@2 build --config $tauriOverrideConfig" in script_text
    assert "pnpm run tauri:build -- --config" not in script_text
    assert "UTF8Encoding($false)" in script_text
    assert "Complete-StageTimer" in script_text and "Write-TimingSummary" in script_text

    powershell = shutil.which("powershell") or shutil.which("pwsh")
    assert powershell, "PowerShell executable not found for syntax validation"
    ps_command = (
        "$tokens=$null; $errors=$null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{script_path}', "
        "[ref]$tokens, [ref]$errors) | Out-Null; "
        "if ($errors -and $errors.Count -gt 0) { "
        "$errors | ForEach-Object { Write-Output $_.Message }; exit 1 "
        "} else { Write-Output 'PS_SYNTAX_OK' }"
    )
    proc = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_command],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"PowerShell syntax errors:\n{proc.stdout}\n{proc.stderr}"
    assert "PS_SYNTAX_OK" in proc.stdout


def test_packaging_spec_slims_excludes_and_solver_payload() -> None:
    spec_text = (REPO_ROOT / "packaging" / "rf_filter_backend.spec").read_text(encoding="utf-8")
    for excluded in ('"Cython"', '"setuptools"', '"pkg_resources"'):
        assert excluded in spec_text
    assert "_OPENEMS_SKIP_DIRS" in spec_text and '"ctb"' in spec_text
    assert '".lib"' in spec_text
    assert '== "bridge_em/server.py"' in spec_text
