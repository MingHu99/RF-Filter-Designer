"""Production engineering hardening tests:
  1. Open-source EM subprocess teardown on backend shutdown
  2. Structured logging secret scrubbing & /api/v1/diagnostics/bundle
  3. Global JSON 500 exception handler
  4. Zero-dependency SCPI-over-TCP raw socket VNA driver + /api/v1/vna/scpi/* endpoints
  5. Standalone offline-printable HTML Design Review Report (/api/v1/report/design-review)
  6. OpenAPI schema contract checks
"""

from __future__ import annotations

import socket
import threading
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.main import app
from app.services.cat_vna import detect_vna_dialect
from app.services.logging_config import read_recent_log_tail
from app.services.scpi_vna import (
    TcpSocketScpiVna,
    is_tcp_scpi_resource,
    parse_tcp_scpi_resource,
)


class _MockScpiTcpServer:
    """In-process localhost mock VNA speaking SCPI-over-TCP on an ephemeral port."""

    def __init__(self, idn: str = "Ceyear,3672C,SN0042,V2.1", n_pts: int = 21) -> None:
        self.idn = idn
        self.n_pts = n_pts
        self.f_start_hz = 2.3e9
        self.f_stop_hz = 2.5e9
        self.selected_param = "S11"
        self.received_cmds: list[str] = []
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
                        self.received_cmds.append(cmd)
                        reply = self._handle_cmd(cmd)
                        if reply is not None:
                            conn.sendall((reply + "\n").encode("ascii"))

    def _handle_cmd(self, cmd: str) -> str | None:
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
            freqs = np.linspace(self.f_start_hz, self.f_stop_hz, self.n_pts)
            return ",".join(f"{f:.3f}" for f in freqs)
        if "SDATA" in up or "SDAT?" in up:
            # Return physically passive complex data (Re, Im interleaved)
            if self.selected_param == "S21":
                re_val, im_val = 0.85, -0.15
            else:
                re_val, im_val = 0.05, 0.03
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


def test_opensource_runner_shutdown_terminates_active_proc(tmp_path: Any, monkeypatch: Any) -> None:
    import bridge_em.opensource_runner as osr

    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path))

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 999999
            self.terminated = False
            self.killed = False
            self._alive = True

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            self.terminated = True
            self._alive = False

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            self.killed = True
            self._alive = False

    fake = _FakeProc()
    terminated_procs: list[Any] = []
    monkeypatch.setattr(osr, "_terminate_proc_tree", lambda p: (terminated_procs.append(p), p.terminate()))

    job_id = "test-shutdown-job-001"
    job_dir = tmp_path / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    stop_ev = threading.Event()
    job_status: dict[str, Any] = {"job_id": job_id, "solver": "openems", "status": "running"}

    with osr._ACTIVE_JOBS_LOCK:
        osr._ACTIVE_JOBS[job_id] = {
            "proc": fake,
            "stop_event": stop_ev,
            "lock": threading.Lock(),
            "status": job_status,
        }
    try:
        terminated_count = osr.shutdown_all_opensource_em_jobs()
        assert terminated_count >= 1
        assert stop_ev.is_set() is True
        assert fake in terminated_procs
        assert fake.terminated is True
        assert job_status["status"] == "stopped"
    finally:
        with osr._ACTIVE_JOBS_LOCK:
            osr._ACTIVE_JOBS.pop(job_id, None)


def test_logging_tail_scrubs_api_tokens(tmp_path: Any, monkeypatch: Any) -> None:
    secret = "super-secret-rf-token-987654321"
    monkeypatch.setenv("RF_API_TOKEN", secret)
    log_file = tmp_path / "rf_filter_backend.log"
    log_file.write_text(
        f"2026-01-01 INFO boot token={secret}\n"
        f"2026-01-01 INFO header X-RF-Auth: another-token-abc\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("app.services.logging_config.get_log_file_path", lambda: log_file)
    lines = read_recent_log_tail(max_lines=20)
    joined = "\n".join(lines)
    assert secret not in joined
    assert "another-token-abc" not in joined
    assert "[REDACTED]" in joined


def test_diagnostics_bundle_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/v1/diagnostics/bundle")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    data = body["data"]
    assert "generated_at_utc" in data
    assert "platform" in data
    assert "python_version" in data
    assert "data_root" in data
    assert "projects_dir" in data
    assert "log_file" in data
    assert "packages" in data
    assert isinstance(data["recent_logs"], list)


def test_global_unhandled_exception_returns_json_500(monkeypatch: Any) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> list[str]:
        raise RuntimeError("synthetic-unhandled-failure")

    monkeypatch.setattr("app.main.read_recent_log_tail", _boom)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/api/v1/diagnostics/bundle")
    assert resp.status_code == 500
    payload = resp.json()
    assert payload["ok"] is False
    assert "synthetic-unhandled-failure" in payload["detail"]


def test_scpi_tcp_vna_probe_capture_and_dialects() -> None:
    # Vendor dialect detection for new lab vendors
    assert detect_vna_dialect("Ceyear,3672C,SN1,V2").vendor_id == "ceyear"
    assert detect_vna_dialect("Siglent Technologies,SNA5012A,SN2,V1").vendor_id == "siglent_sna"
    assert detect_vna_dialect("ANRITSU,MS46522B,SN3,V1").vendor_id == "anritsu_shockline"

    assert is_tcp_scpi_resource("TCPIP0::192.168.1.50::5025::SOCKET") is True
    assert is_tcp_scpi_resource("TCP::127.0.0.1:5025") is True
    assert parse_tcp_scpi_resource("TCP::127.0.0.1:5025") == ("127.0.0.1", 5025)
    assert is_tcp_scpi_resource("VIRTUAL::DETUNED_VNA::0") is False

    srv = _MockScpiTcpServer(idn="Ceyear,3672C,SN0042,V2.1", n_pts=25)
    try:
        # Direct driver test
        with TcpSocketScpiVna("127.0.0.1", srv.port, timeout_s=3.0) as vna:
            assert vna.dialect.vendor_id == "ceyear"
            assert vna.check_calibration_status() is True
            vna.configure_sweep(2350.0, 2450.0, 25)
            frame = vna.capture_sweep()
            assert frame.freq_mhz.size == 25
            assert abs(float(frame.freq_mhz[0]) - 2350.0) < 1e-3
            assert abs(float(frame.freq_mhz[-1]) - 2450.0) < 1e-3

        # FastAPI endpoints test
        client = TestClient(app)
        probe_res = client.post(
            "/api/v1/vna/scpi/probe",
            json={"host": "127.0.0.1", "port": srv.port, "timeout_s": 3.0},
        )
        assert probe_res.status_code == 200
        pdata = probe_res.json()["data"]
        assert pdata["vendor_id"] == "ceyear"
        assert pdata["calibration_active"] is True
        assert pdata["resource"] == f"TCPIP0::127.0.0.1::{srv.port}::SOCKET"

        cap_res = client.post(
            "/api/v1/vna/scpi/capture",
            json={
                "host": "127.0.0.1",
                "port": srv.port,
                "f_start_mhz": 2320.0,
                "f_stop_mhz": 2480.0,
                "num_points": 31,
                "timeout_s": 5.0,
            },
        )
        assert cap_res.status_code == 200
        cdata = cap_res.json()["data"]
        assert cdata["num_points"] == 31
        assert "# MHz S RI R 50" in cdata["s2p_text"] or "# MHZ S RI R 50" in cdata["s2p_text"].upper()
        assert len(cdata["freq_mhz"]) == 31

        # Invalid hostname must be rejected cleanly with 422
        bad_res = client.post(
            "/api/v1/vna/scpi/probe",
            json={"host": "bad host\r\n*IDN?", "port": 5025},
        )
        assert bad_res.status_code == 422
    finally:
        srv.close()


def test_design_review_report_endpoint_and_xss_escape() -> None:
    client = TestClient(app)
    m = np.zeros((6, 6), dtype=np.float64)
    m[0, 1] = m[1, 0] = 1.035
    m[1, 2] = m[2, 1] = 0.910
    m[2, 3] = m[3, 2] = 0.700
    m[3, 4] = m[4, 3] = 0.910
    m[4, 5] = m[5, 4] = 1.035
    cm = CouplingMatrix.from_array(m, "inline")
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=101)

    res = client.post(
        "/api/v1/report/design-review",
        json={
            "project_name": "Test<script>alert(1)</script>Filter",
            "filter_kind": "microstrip_hairpin",
            "spec": {
                "filter_type": "bandpass",
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "return_loss_db": 20.0,
                "topology": "inline",
            },
            "matrix": m.tolist(),
            "freq_mhz": sim.freq_mhz.tolist(),
            "s11_db": sim.s11_db.tolist(),
            "s21_db": sim.s21_db.tolist(),
            "group_delay_ns": sim.group_delay_ns.tolist(),
            "readiness_checks": [{"label": "耦合矩阵", "ok": True, "detail": "N=4"}],
            "geometry_summary": {"substrate_preset": "ro4350b", "substrate_er": 3.66},
        },
    )
    assert res.status_code == 200
    data = res.json()["data"]
    assert data["filename"].endswith("_design_review.html")
    html_text = data["html"]
    assert "<!DOCTYPE html>" in html_text
    assert "@media print" in html_text
    assert "<svg " in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert data["kpis"]["passband_min_rl_db"] > 10.0


def test_openapi_schema_contract() -> None:
    schema = app.openapi()
    paths = schema.get("paths", {})
    required_paths = (
        "/api/health",
        "/api/v1/synth/matrix",
        "/api/v1/response/matrix2s",
        "/api/v1/diagnostics/bundle",
        "/api/v1/vna/scpi/probe",
        "/api/v1/vna/scpi/capture",
        "/api/v1/report/design-review",
        "/api/v1/projects/release-pack",
    )
    for p in required_paths:
        assert p in paths, f"Missing critical OpenAPI contract path: {p}"


def test_hfss_scripts_prevent_triple_quote_code_injection() -> None:
    import ast
    import json

    from bridge_em.aedt_universal_template import build_universal_aedt_script
    from bridge_em.hfss_scripts import (
        build_hfss_pull_s2p_script,
        build_hfss_update_variables_script,
    )

    payload_str = "foo'''); import os; os.system('calc'); #'''\\'"
    scripts = [
        build_hfss_update_variables_script(
            variables={"rod_L1": payload_str},
            status_path="s.json",
            s2p_path="out.s2p",
            design_name=payload_str,
        ),
        build_hfss_pull_s2p_script(
            status_path="s.json",
            s2p_path="out.s2p",
            design_name=payload_str,
        ),
        build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            step_path="a.step",
            project_path="a.aedt",
            s2p_path="a.s2p",
            status_path="s.json",
            bbox_min_mm=(0.0, 0.0, 0.0),
            bbox_max_mm=(10.0, 10.0, 10.0),
            port_planes=[],
            design_suffix=payload_str,
        ),
    ]
    for code in scripts:
        tree = ast.parse(code)
        # Verify ZERO injected os.system calls exist in parsed AST
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "system"
        cfg_assigns = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "CFG"
        ]
        assert len(cfg_assigns) == 1
        call_node = cfg_assigns[0].value
        assert isinstance(call_node, ast.Call)
        assert len(call_node.args) == 1 and isinstance(call_node.args[0], ast.Constant)
        raw_json_str = str(call_node.args[0].value)
        assert "'" not in raw_json_str
        decoded = json.loads(raw_json_str)
        actual_val = decoded.get("design_name") or decoded.get("design_suffix")
        assert actual_val == payload_str


def test_unc_and_arbitrary_directory_deletion_blocked(tmp_path: Any, monkeypatch: Any) -> None:
    import pytest

    from app.runtime_paths import set_projects_dir
    from app.services.project_workspace import delete_managed_project
    from bridge_em.aedt_discovery import validate_aedt_exe_path

    with pytest.raises(ValueError, match="UNC"):
        validate_aedt_exe_path(r"\\attacker-host\share\ansysedt.exe")
    with pytest.raises(ValueError, match="UNC"):
        set_projects_dir(r"\\attacker-host\share\projects")

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))
    non_proj = tmp_path / "not_a_project_dir"
    non_proj.mkdir()
    (non_proj / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="project.json"):
        delete_managed_project("not_a_project_dir")
    assert (non_proj / "important.txt").is_file()


def test_scpi_ssrf_ipv6_and_partial_sweep_guards() -> None:
    import pytest

    from app.services.scpi_vna import (
        _validate_resolved_ip_for_scpi,
        format_tcp_scpi_resource,
        parse_tcp_scpi_resource,
        validate_scpi_endpoint,
    )

    # IPv6 round-trip
    res = format_tcp_scpi_resource("::1", 5025)
    assert res == "TCPIP0::[::1]::5025::SOCKET"
    assert parse_tcp_scpi_resource(res) == ("::1", 5025)

    # Privileged ports & SSRF metadata / public IPs rejected by default
    with pytest.raises(ValueError, match="privileged"):
        validate_scpi_endpoint("127.0.0.1", 80)
    with pytest.raises(ValueError, match="restricted"):
        _validate_resolved_ip_for_scpi("169.254.169.254")
    with pytest.raises(ValueError, match="non-LAN"):
        _validate_resolved_ip_for_scpi("8.8.8.8")
    # LAN & loopback allowed
    _validate_resolved_ip_for_scpi("127.0.0.1")
    _validate_resolved_ip_for_scpi("192.168.1.100")

    # Partial sweep bounds rejected with 422
    client = TestClient(app)
    resp = client.post(
        "/api/v1/vna/scpi/capture",
        json={"host": "127.0.0.1", "port": 5025, "f_start_mhz": 2300.0},
    )
    assert resp.status_code == 422


def test_design_report_empty_curves_and_nonfinite_spec() -> None:
    client = TestClient(app)
    res_empty = client.post(
        "/api/v1/report/design-review",
        json={
            "project_name": "MinimalEmpty",
            "filter_kind": "coaxial_cavity",
            "spec": {"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        },
    )
    assert res_empty.status_code == 200
    assert "<!DOCTYPE html>" in res_empty.json()["data"]["html"]

    res_nan = client.post(
        "/api/v1/report/design-review",
        json={
            "project_name": "BadSpec",
            "filter_kind": "coaxial_cavity",
            "spec": {"center_freq_mhz": "nan", "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        },
    )
    assert res_nan.status_code == 422


def test_touchstone_bom_and_ws_query_token_redaction(tmp_path: Any, monkeypatch: Any) -> None:
    import pytest

    from app.services.touchstone import parse_touchstone_s2p_string

    bom_s2p = (
        "\ufeff! BOM Touchstone test\n"
        "# MHz S RI R 50\n"
        "2350.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
        "2375.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
        "2400.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
        "2425.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
        "2450.0 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n"
    )
    parsed = parse_touchstone_s2p_string(bom_s2p)
    assert parsed.freq_mhz.size == 5

    dc_s2p = bom_s2p.replace("2350.0", "0.0")
    with pytest.raises(ValueError, match="strictly positive"):
        parse_touchstone_s2p_string(dc_s2p)

    log_file = tmp_path / "ws.log"
    log_file.write_text("GET /ws/tune?token=secret-ws-tok-999&v=1\n", encoding="utf-8")
    monkeypatch.setattr("app.services.logging_config.get_log_file_path", lambda: log_file)
    tail = "\n".join(read_recent_log_tail(max_lines=10))
    assert "secret-ws-tok-999" not in tail
    assert "[REDACTED]" in tail


def test_ws_tune_rejects_bad_origin_and_handles_malformed_json() -> None:
    from starlette.websockets import WebSocketDisconnect

    client = TestClient(app)
    try:
        with client.websocket_connect("/ws/tune", headers={"origin": "https://evil.example.com"}) as ws:
            ws.receive_text()
        raise AssertionError("Expected forbidden origin WebSocket to close")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008

    with client.websocket_connect("/ws/tune") as ws:
        ws.send_text("{not-valid-json")
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        ws.send_json({"type": "ping", "client_ts": 123})
        pong = ws.receive_json()
        assert pong["type"] == "pong"


def test_cat_session_stop_and_resume_without_deadlock() -> None:
    from app.core.synth import synthesize_coupling_matrix
    from app.services.cat_vna import CatSessionManager

    mgr = CatSessionManager()
    ideal_cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0).matrix
    sess = mgr.start_virtual_session(
        ideal_cm=ideal_cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        target_rl_db=20.0,
        device_resource="VIRTUAL::DETUNED_VNA::0",
        seed=7,
        sweep_points=101,
    )
    assert sess.calibration_active is True
    assert mgr.request_stop(sess.session_id) is True
    assert sess.stop_event.is_set()
    # Stopped session must not advance until resume=True
    step_before = sess.step
    mgr.auto_tune_session(sess.session_id, max_steps=2, resume=False)
    assert sess.step == step_before
    # Resuming clears stop_event and advances cleanly without AB-BA deadlock
    mgr.auto_tune_session(sess.session_id, max_steps=2, resume=True)
    assert sess.step >= step_before + 1
