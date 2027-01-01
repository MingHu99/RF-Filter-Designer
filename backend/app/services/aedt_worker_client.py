"""Persistent Ansys Electronics Desktop (AEDT) COM worker subprocess client.

Shared by 3D coaxial Auto-ASM (``hfss_auto_asm.py``) and planar/SIW/waveguide
Auto-ASM (``planar_asm.py``). Communicates over UTF-8 JSON-lines with an isolated
Ansys CPython process so COM apartments stay cleanly separated from FastAPI threads.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Protocol

_ANSYS_IMAGE_NAMES = frozenset({"ansysedt.exe", "hfss.exe"})


def _terminate_owned_aedt_process(owned_pid: int) -> bool:
    """Revalidate an owned Ansys PID image and terminate its full process tree.

    Returns True only when the PID was confirmed to be ``ansysedt.exe`` or ``hfss.exe``
    and ``taskkill /T /F`` was launched successfully.
    """
    if owned_pid <= 0:
        return False
    if os.name != "nt":
        return False
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        chk = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {owned_pid}", "/FO", "CSV", "/NH"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=4.0,
            creationflags=creation_flags,
        )
    except Exception:
        return False
    image_ok = False
    for line in (chk or "").splitlines():
        first = line.split(",", 1)[0].strip().strip('"').strip().lower()
        if first in _ANSYS_IMAGE_NAMES:
            image_ok = True
            break
    if not image_ok:
        low = (chk or "").lower()
        image_ok = any(name in low for name in _ANSYS_IMAGE_NAMES)
    if not image_ok:
        return False
    try:
        res = subprocess.run(
            ["taskkill", "/PID", str(owned_pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=6.0,
            creationflags=creation_flags,
            check=False,
        )
        return int(getattr(res, "returncode", 0)) == 0
    except Exception:
        return False


class AedtWorkerProtocol(Protocol):
    """Protocol implemented by PersistentAedtWorker and mock workers in unit tests."""

    def start(self) -> dict[str, Any]: ...
    def init_project(
        self,
        *,
        project_path: str,
        build_script_path: str,
        half_symmetry: bool,
        even_name: str,
        odd_name: str,
        full_name: str,
    ) -> dict[str, Any]: ...
    def rebuild_stage(
        self,
        *,
        build_script_path: str,
        half_symmetry: bool,
        even_name: str,
        odd_name: str,
        full_name: str,
        delete_previous_designs: bool = False,
    ) -> dict[str, Any]: ...
    def solve(
        self,
        *,
        variables: dict[str, str],
        s2p_out: str,
        max_delta_s: float | None = None,
        max_passes: int | None = None,
        enable_derivatives: bool = False,
        derivative_vars: list[str] | None = None,
        derivatives_out: str | None = None,
    ) -> dict[str, Any]: ...
    def apply_vars(self, *, variables: dict[str, str]) -> dict[str, Any]: ...
    def prune_non_nominal(self) -> dict[str, Any]: ...
    def verify_full(
        self,
        *,
        full_script_path: str,
        full_design_name: str,
        s2p_out: str,
    ) -> dict[str, Any]: ...
    def close(self) -> None: ...


class PersistentAedtWorker:
    """Manages an isolated Ansys CPython COM worker subprocess over JSON-lines."""

    def __init__(
        self,
        aedt_python: Path,
        worker_script: Path,
        cwd: Path,
        *,
        show_gui: bool = False,
    ) -> None:
        self.aedt_python = aedt_python
        self.worker_script = worker_script
        self.cwd = cwd
        self.show_gui = bool(show_gui)
        self._proc: subprocess.Popen[str] | None = None
        self._owned_aedt_pid: int | None = None
        self._lock = threading.RLock()

    def _send(self, req: dict[str, Any], timeout_s: float = 3600.0) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise RuntimeError("AEDT worker process is not running.")
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                self.close(force=True)
                raise RuntimeError(f"AEDT worker exited unexpectedly (rc={rc}).")
            self._proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            # Read response line with simple polling timeout on Windows pipes
            result_box: list[str] = []
            err_box: list[Exception] = []

            def _reader() -> None:
                try:
                    assert self._proc is not None and self._proc.stdout is not None
                    line = self._proc.stdout.readline()
                    result_box.append(line)
                except Exception as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            t.join(timeout=timeout_s)
            if t.is_alive():
                self.close(force=True)
                raise TimeoutError(f"AEDT worker timed out after {int(timeout_s)}s on cmd={req.get('cmd')}.")
            if err_box:
                self.close(force=True)
                raise err_box[0]
            line = result_box[0] if result_box else ""
            if not line:
                self.close(force=True)
                raise RuntimeError("AEDT worker closed stdout unexpectedly.")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error") or "AEDT worker command failed"))
            return resp

    def start(self, *, start_timeout_s: float = 120.0) -> dict[str, Any]:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        worker_cmd = [str(self.aedt_python), str(self.worker_script)]
        if self.show_gui:
            worker_cmd.append("--show-gui")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self._proc = subprocess.Popen(
            worker_cmd,
            cwd=str(self.cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creation_flags,
        )
        try:
            assert self._proc.stdout is not None
            result_box: list[str] = []
            err_box: list[Exception] = []

            def _read_ready() -> None:
                try:
                    assert self._proc is not None and self._proc.stdout is not None
                    result_box.append(self._proc.stdout.readline())
                except Exception as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_read_ready, daemon=True)
            t.start()
            t.join(timeout=max(5.0, float(start_timeout_s)))
            if t.is_alive():
                raise TimeoutError(
                    f"Persistent AEDT COM worker startup timed out after {int(start_timeout_s)}s."
                )
            if err_box:
                raise err_box[0]
            line = result_box[0] if result_box else ""
            if not line:
                raise RuntimeError("Failed to start persistent AEDT COM worker.")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(str(resp.get("error") or "AEDT COM worker startup failed"))
            if (
                (not self.show_gui)
                and resp.get("owned_desktop") is True
                and isinstance(resp.get("owned_aedt_pid"), int)
                and resp["owned_aedt_pid"] > 0
            ):
                self._owned_aedt_pid = int(resp["owned_aedt_pid"])
            else:
                self._owned_aedt_pid = None
            return resp
        except Exception:
            self.close(force=True)
            raise

    def init_project(
        self,
        *,
        project_path: str,
        build_script_path: str,
        half_symmetry: bool,
        even_name: str,
        odd_name: str,
        full_name: str,
    ) -> dict[str, Any]:
        return self._send(
            {
                "cmd": "init",
                "project_path": project_path,
                "build_script_path": build_script_path,
                "half_symmetry": half_symmetry,
                "even_name": even_name,
                "odd_name": odd_name,
                "full_name": full_name,
            },
            timeout_s=300.0,
        )

    def rebuild_stage(
        self,
        *,
        build_script_path: str,
        half_symmetry: bool,
        even_name: str,
        odd_name: str,
        full_name: str,
        delete_previous_designs: bool = False,
    ) -> dict[str, Any]:
        return self._send(
            {
                "cmd": "rebuild_stage",
                "build_script_path": build_script_path,
                "half_symmetry": half_symmetry,
                "even_name": even_name,
                "odd_name": odd_name,
                "full_name": full_name,
                "delete_previous_designs": bool(delete_previous_designs),
            },
            timeout_s=300.0,
        )

    def solve(
        self,
        *,
        variables: dict[str, str],
        s2p_out: str,
        max_delta_s: float | None = None,
        max_passes: int | None = None,
        enable_derivatives: bool = False,
        compute_derivatives: bool = False,
        derivative_vars: list[str] | None = None,
        derivatives_out: str | None = None,
    ) -> dict[str, Any]:
        req_body: dict[str, Any] = {
            "cmd": "solve",
            "variables": variables,
            "s2p_out": s2p_out,
            "max_delta_s": max_delta_s,
            "max_passes": max_passes,
        }
        if (enable_derivatives or compute_derivatives) and derivative_vars:
            req_body["enable_derivatives"] = True
            req_body["derivative_vars"] = [str(v) for v in derivative_vars]
            if derivatives_out:
                req_body["derivatives_out"] = str(derivatives_out)
        return self._send(req_body, timeout_s=3600.0)

    def apply_vars(self, *, variables: dict[str, str]) -> dict[str, Any]:
        return self._send({"cmd": "apply_vars", "variables": variables}, timeout_s=120.0)

    def prune_non_nominal(self) -> dict[str, Any]:
        return self._send({"cmd": "prune_non_nominal"}, timeout_s=120.0)

    def verify_full(
        self,
        *,
        full_script_path: str,
        full_design_name: str,
        s2p_out: str,
    ) -> dict[str, Any]:
        return self._send(
            {
                "cmd": "verify_full",
                "full_script_path": full_script_path,
                "full_design_name": full_design_name,
                "s2p_out": s2p_out,
            },
            timeout_s=3600.0,
        )

    def close(self, *, force: bool = False, quit_timeout_s: float = 5.0) -> None:
        proc = self._proc
        owned_pid = self._owned_aedt_pid
        self._proc = None
        self._owned_aedt_pid = None
        clean_quit = False
        try:
            if proc is not None:
                if (not force) and proc.poll() is None and proc.stdin is not None:
                    acquired = self._lock.acquire(blocking=False)
                    if acquired:
                        try:
                            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                            proc.stdin.flush()
                            try:
                                proc.wait(timeout=max(0.5, float(quit_timeout_s)))
                                clean_quit = proc.poll() is not None
                            except subprocess.TimeoutExpired:
                                clean_quit = False
                        except Exception:
                            clean_quit = False
                        finally:
                            self._lock.release()
                    else:
                        clean_quit = False
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
            # Any close where a clean COM quit was NOT completed (startup timeout, worker
            # crash with poll() != None, force=True, or orphaned PID with no proc) must
            # revalidate the owned Ansys PID image and terminate its process tree.
            if owned_pid is not None and owned_pid > 0 and not clean_quit:
                _terminate_owned_aedt_process(int(owned_pid))
        finally:
            if proc is not None:
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass


PersistentAedtWorkerClient = PersistentAedtWorker
