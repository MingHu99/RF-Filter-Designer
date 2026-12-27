"""Regression tests for AEDT worker UTF-8 IPC and safe per-iteration design rebuilds."""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.core.waveguide_synth import synthesize_waveguide_iris_filter
from app.services import aedt_worker_client
from app.services.aedt_worker_client import PersistentAedtWorker
from app.services.planar_asm import PlanarAutoAsmManager
from bridge_em import aedt_worker


def test_emit_outputs_pure_ascii_json_for_chinese_com_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chinese COM errors whose GBK bytes include 0xb7 must be \\uXXXX-escaped on stdout."""
    msg = "服务器出现意外情况。"
    assert b"\xb7" in msg.encode("gbk")
    payload = {"ok": False, "error": msg, "traceback": f"错误: {msg}"}
    buf = io.StringIO()
    monkeypatch.setattr(aedt_worker.sys, "stdout", buf)

    aedt_worker._emit(payload)
    out = buf.getvalue()

    assert out.endswith("\n")
    assert all(ord(ch) < 128 for ch in out)
    assert msg not in out
    assert "\\u670d\\u52a1\\u5668" in out
    assert json.loads(out) == payload


def test_reconfigure_stdio_utf8_is_defensive(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Reconfigurable:
        def __init__(self) -> None:
            self.calls: list[dict[str, str]] = []

        def reconfigure(self, **kwargs: str) -> None:
            self.calls.append(dict(kwargs))

    out, inp = _Reconfigurable(), _Reconfigurable()
    monkeypatch.setattr(aedt_worker.sys, "stdout", out)
    monkeypatch.setattr(aedt_worker.sys, "stdin", inp)
    aedt_worker._reconfigure_stdio_utf8()
    assert out.calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert inp.calls == [{"encoding": "utf-8", "errors": "replace"}]

    # Streams without a reconfigure() method must not break worker startup.
    monkeypatch.setattr(aedt_worker.sys, "stdout", io.StringIO())
    monkeypatch.setattr(aedt_worker.sys, "stdin", io.StringIO())
    aedt_worker._reconfigure_stdio_utf8()


def test_worker_client_start_forces_utf8_and_replacement_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setenv("RF_AEDT_TEST_SENTINEL", "keep-me")
    captured: dict[str, Any] = {}

    class _ReadyStdout:
        def readline(self) -> str:
            return (
                json.dumps(
                    {
                        "ok": True,
                        "event": "started",
                        "owned_desktop": False,
                        "owned_aedt_pid": None,
                    }
                )
                + "\n"
            )

    class _FakeProcess:
        def __init__(self) -> None:
            self.stdout = _ReadyStdout()
            self.stdin = io.StringIO()
            self.returncode = None

        def poll(self) -> None:
            return None

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _FakeProcess()

    monkeypatch.setattr(aedt_worker_client.subprocess, "Popen", _fake_popen)
    client = PersistentAedtWorker(Path("python.exe"), Path("aedt_worker.py"), Path("."))
    resp = client.start(start_timeout_s=5.0)

    assert resp["ok"] is True
    kwargs = captured["kwargs"]
    env = kwargs["env"]
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert env["RF_AEDT_TEST_SENTINEL"] == "keep-me"
    assert "PYTHONUTF8" not in os.environ
    assert "PYTHONIOENCODING" not in os.environ
    assert aedt_worker_client.PersistentAedtWorkerClient is PersistentAedtWorker


def test_planar_asm_uses_distinct_design_name_per_iteration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Iter-1 rebuild must use a new design name so the old design is deleted only after activation."""
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    cm6 = synthesize_coupling_matrix(
        order=6,
        return_loss_db=20.0,
        transmission_zeros=[],
        topology="inline",
    ).matrix
    wg = synthesize_waveguide_iris_filter(
        cm6,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        band_name="WR-90",
    )
    payload: dict[str, Any] = {
        "filter_kind": "waveguide_iris",
        "order": 6,
        "band_name": wg["band"],
        "a_mm": wg["a_mm"],
        "b_mm": wg["b_mm"],
        "cavity_lengths_mm": wg["cavity_lengths_mm"],
        "iris_widths_mm": wg["iris_widths_mm"],
        "iris_thickness_mm": wg["iris_thickness_mm"],
        "wall_thickness_mm": wg["wall_thickness_mm"],
        "port_stub_length_mm": wg["port_stub_length_mm"],
        "housing_material": "silver",
        "cross_iris": wg["cross_iris"],
        "negative_cross_pairs": wg["negative_cross_pairs"],
        "center_freq_mhz": 10000.0,
        "bandwidth_mhz": 400.0,
    }

    # Deliberately detuned response vs. target so the loop must run at least one rebuild iteration.
    detuned = cm6.matrix.copy()
    detuned[1:-1, 1:-1] += np.eye(6) * 0.08
    sim = simulate_coupling_matrix(
        detuned,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        num_points=101,
        span_factor=3.0,
    )
    s2p_lines = ["# MHZ S RI R 50"]
    for f, s11, s21, s12, s22 in zip(sim.freq_mhz, sim.s11, sim.s21, sim.s12, sim.s22):
        s2p_lines.append(
            f"{f:.6f} {s11.real:.8f} {s11.imag:.8f} {s21.real:.8f} {s21.imag:.8f} "
            f"{s12.real:.8f} {s12.imag:.8f} {s22.real:.8f} {s22.imag:.8f}"
        )
    s2p_text = "\n".join(s2p_lines)
    events: list[dict[str, Any]] = []

    class _MockWgWorker:
        def __init__(self, _job_dir: Path) -> None:
            pass

        def start(self) -> dict[str, Any]:
            return {"ok": True}

        def _record(
            self,
            op: str,
            build_script_path: str,
            full_name: str,
            delete_prev: bool | None,
        ) -> None:
            script_path = Path(build_script_path)
            events.append(
                {
                    "op": op,
                    "script_name": script_path.name,
                    "full_name": full_name,
                    "script_text": script_path.read_text(encoding="utf-8"),
                    "delete_previous_designs": delete_prev,
                }
            )

        def init_project(
            self,
            *,
            build_script_path: str,
            full_name: str,
            **_kw: Any,
        ) -> dict[str, Any]:
            self._record("init", build_script_path, full_name, None)
            return {"ok": True}

        def rebuild_stage(
            self,
            *,
            build_script_path: str,
            full_name: str,
            delete_previous_designs: bool = False,
            **_kw: Any,
        ) -> dict[str, Any]:
            self._record("rebuild", build_script_path, full_name, bool(delete_previous_designs))
            return {"ok": True}

        def solve(self, *, s2p_out: str, **_kw: Any) -> dict[str, Any]:
            Path(s2p_out).write_text(s2p_text, encoding="utf-8")
            return {"ok": True}

        def close(self) -> None:
            return None

    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "hfss_jobs")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm6.matrix,
            topology="inline",
            center_freq_mhz=10000.0,
            bandwidth_mhz=400.0,
            target_rl_db=39.0,
            max_iterations=2,
            two_stage_siw=False,
            worker_factory=_MockWgWorker,
        )
        job_id = started["job_id"]
        deadline = time.time() + 20.0
        st = started
        while time.time() < deadline:
            st = mgr.get_job(job_id)
            if st["status"] in ("converged", "completed", "stopped", "failed"):
                break
            time.sleep(0.05)
    finally:
        mgr.shutdown()

    assert st["status"] in ("converged", "completed"), st
    assert len(events) >= 2, f"Expected Pass-0 init + Iter-1 rebuild, got {events}"

    zero = events[0]
    assert zero["op"] == "init"
    assert zero["script_name"] == "build_iter_0_planar_fine.py"
    assert zero["full_name"] == "RF_Filter_waveguide_iris_N6_ASM_Full_i0"
    assert zero["full_name"] in zero["script_text"]

    one = events[1]
    assert one["op"] == "rebuild"
    assert one["script_name"] == "build_iter_1_planar_fine.py"
    assert one["full_name"] == "RF_Filter_waveguide_iris_N6_ASM_Full_i1"
    assert one["full_name"] in one["script_text"]
    assert one["delete_previous_designs"] is True
    assert zero["full_name"] != one["full_name"]
    # Rebuild script must not try to delete the previous iteration's design itself.
    assert zero["full_name"] not in one["script_text"]

    full_names = [str(ev["full_name"]) for ev in events]
    assert len(full_names) == len(set(full_names)), (
        f"Design names must never be reused across rebuilds: {full_names}"
    )
    assert all(
        ev["delete_previous_designs"] is True for ev in events[1:] if ev["op"] == "rebuild"
    )
