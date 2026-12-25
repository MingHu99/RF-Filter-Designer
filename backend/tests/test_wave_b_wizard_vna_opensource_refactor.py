"""Wave B comprehensive verification suite:
  * B1: Stage ① Spec-to-Order & Group-Delay Equalization Wizard (`app/core/spec_wizard.py` + API)
  * B2: Multi-Vendor VNA SCPI Dialects (`cat_vna.py`) & Open-Source 3D EM Runner (`opensource_runner.py`)
  * B3: Monolith Slimming zero-breakage re-exports (`primitives_3d.py`, `projects_cat.py`)
  * Architecture Gate: 100% Zero-IO AST purity across ALL `backend/app/core/*.py`
"""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.cat_vna import (
    VNA_VENDOR_DIALECTS,
    PyVisaScpiVna,
    detect_vna_dialect,
)
from bridge_em import geometry_3d, opensource_runner, primitives_3d

client = TestClient(app)


# ---------------------------------------------------------------------------
# B1: Spec-to-Order & Group-Delay Equalization Wizard
# ---------------------------------------------------------------------------


def test_spec_wizard_quasi_elliptic_saves_cavities_and_meets_all_specs() -> None:
    resp = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "stopband_specs": [
                {"freq_mhz": 2310.0, "min_atten_db": 35.0},
                {"freq_mhz": 2490.0, "min_atten_db": 35.0},
            ],
            "max_order": 8,
            "allow_transmission_zeros": True,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["all_specs_met"] is True
    rec = data["recommended"]
    assert rec["all_specs_met"] is True
    assert rec["rl_met"] is True
    assert all(chk["passed"] for chk in rec["stopband_checks"])
    assert rec["order"] <= data["chebyshev_baseline_order"]
    assert data["cavities_saved_vs_chebyshev"] >= 1
    assert len(rec["transmission_zeros"]) >= 1
    assert len(data["candidates"]) >= 1


def test_spec_wizard_wideband_geometric_edges_finite_qu_and_gd_flatness() -> None:
    # 1. Wideband FBW = 60% (f0=2000, bw=1200) must report exact ~20 dB RL on geometric edges
    wb = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 1200.0,
            "return_loss_db": 20.0,
            "stopband_specs": [{"freq_mhz": 3500.0, "min_atten_db": 25.0}],
            "max_order": 6,
            "allow_transmission_zeros": False,
        },
    )
    assert wb.status_code == 200, wb.text
    wb_data = wb.json()["data"]
    assert wb_data["recommended"]["inband_rl_db"] >= 19.9
    assert wb_data["recommended"]["rl_met"] is True
    assert wb_data["cavities_saved_vs_chebyshev"] == 0

    # 2. Severe finite-Q_u RL collapse must NOT report all_specs_met=True or fabricate cavities saved
    lossy = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 50.0,
            "return_loss_db": 22.0,
            "unloaded_q": 250.0,
            "stopband_specs": [{"freq_mhz": 2100.0, "min_atten_db": 40.0}],
            "max_order": 6,
            "allow_transmission_zeros": True,
        },
    )
    assert lossy.status_code == 200, lossy.text
    lossy_data = lossy.json()["data"]
    assert lossy_data["recommended"]["rl_met"] is False
    assert lossy_data["all_specs_met"] is False
    assert lossy_data["cavities_saved_vs_chebyshev"] == 0

    # 3. Real-axis GD equalization on N=4 linear-phase sweet spot (~±1.35) achieves < 0.7 ns variation
    gd_resp = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "stopband_specs": [{"freq_mhz": 2180.0, "min_atten_db": 22.0}],
            "max_gd_variation_ns": 0.7,
            "max_order": 6,
            "allow_transmission_zeros": True,
        },
    )
    assert gd_resp.status_code == 200, gd_resp.text
    gd_data = gd_resp.json()["data"]
    assert gd_data["all_specs_met"] is True
    assert gd_data["recommended"]["passband_gd_variation_ns"] <= 0.7

    # 4. Stopband frequency inside passband rejected with HTTP 422
    bad = client.post(
        "/api/v1/synth/recommend-spec",
        json={
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 100.0,
            "stopband_specs": [{"freq_mhz": 2010.0, "min_atten_db": 30.0}],
        },
    )
    assert bad.status_code == 422


# ---------------------------------------------------------------------------
# B2: Multi-Vendor VNA SCPI Dialects & Open-Source 3D EM Runner
# ---------------------------------------------------------------------------


def test_vna_vendor_dialect_detection_and_api() -> None:
    assert detect_vna_dialect("Keysight Technologies,N5242B,MY1234,A.15").vendor_id == "keysight_pna"
    assert detect_vna_dialect("Agilent Technologies,E5071C,MY4610,A.09").vendor_id == "keysight_ena"
    assert detect_vna_dialect("Keysight Technologies,E5080B,MY5920,A.15").vendor_id == "keysight_ena"
    assert detect_vna_dialect("Rohde-Schwarz,ZNB8-2Port,1311.6010K42").vendor_id == "rs_znb"
    assert detect_vna_dialect("Copper Mountain Technologies,S5065,12345").vendor_id == "copper_mountain"
    assert detect_vna_dialect("NanoVNA-H4,DisLord,v1.2").vendor_id == "nanovna"
    assert VNA_VENDOR_DIALECTS["nanovna"].supports_s22 is False
    assert detect_vna_dialect("Ceyear,3672C,SN1,V2").vendor_id == "ceyear"
    assert detect_vna_dialect("Siglent Technologies,SNA5012A,SN2,V1").vendor_id == "siglent_sna"
    assert detect_vna_dialect("ANRITSU,MS46522B,SN3,V1").vendor_id == "anritsu_shockline"
    assert detect_vna_dialect("Unknown Vendor").vendor_id == "keysight_pna"
    assert len(VNA_VENDOR_DIALECTS) == 8

    resp = client.get("/api/v1/cat/dialects")
    assert resp.status_code == 200
    ids = {d["vendor_id"] for d in resp.json()["data"]}
    assert ids == {
        "keysight_pna",
        "keysight_ena",
        "rs_znb",
        "copper_mountain",
        "ceyear",
        "siglent_sna",
        "anritsu_shockline",
        "nanovna",
    }


def test_pyvisa_scpi_vna_multi_trace_validation_and_retry_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify R&S ZNB multi-trace setup, Copper Mountain TRAC1..3 reads, length validation & cleanup."""
    written: list[str] = []
    queried: list[str] = []
    closed_flags = {"inst": 0, "rm": 0}
    state = {"fail_once": False, "idn": "Rohde-Schwarz,ZNB20,10001,3.10", "truncate": False}

    class _FakeInst:
        timeout = 5000

        def write(self, cmd: str) -> None:
            written.append(cmd)

        def query(self, cmd: str) -> str:
            queried.append(cmd)
            if cmd == "*IDN?":
                return state["idn"]
            if "CORR:STAT" in cmd:
                return "1"
            return "1"

        def query_ascii_values(self, cmd: str) -> list[float]:
            queried.append(cmd)
            if not state["fail_once"] and ("STIM" in cmd or "FREQ:DATA" in cmd):
                state["fail_once"] = True
                raise TimeoutError("simulated transient GPIB/TCPIP timeout")
            if "STIM" in cmd or "FREQ:DATA" in cmd:
                return [2.3e9, 2.4e9, 2.5e9]
            if state["truncate"]:
                return [0.1, -0.2, 0.05, -0.05]  # Only 2 complex points instead of 3!
            return [0.1, -0.2, 0.05, -0.05, 0.1, 0.2]

        def close(self) -> None:
            closed_flags["inst"] += 1

    class _FakeRM:
        def open_resource(self, _res: str) -> _FakeInst:
            return _FakeInst()

        def close(self) -> None:
            closed_flags["rm"] += 1

    class _FakePyVisa:
        ResourceManager = _FakeRM

    monkeypatch.setitem(sys.modules, "pyvisa", _FakePyVisa)
    with PyVisaScpiVna("TCPIP0::192.168.1.10::inst0::INSTR", max_retries=2) as vna:
        assert vna.dialect.vendor_id == "rs_znb"
        assert any("CALC1:PAR:SDEF 'CAT_S21','S21'" in w for w in written)
        assert vna.check_calibration_status() is True
        vna.configure_sweep(2300.0, 2500.0, 201)
        frame = vna.capture_sweep()
        assert np.allclose(frame.freq_mhz, [2300.0, 2400.0, 2500.0])
        assert frame.s11.shape == (3,)
        assert any("CALC1:DATA:STIM?" in q for q in queried)
        assert any("CALC1:DATA? SDAT" in q for q in queried)

        # Truncated S-data must fail cleanly rather than returning mismatched shapes
        state["truncate"] = True
        with pytest.raises(RuntimeError, match="expected 6"):
            vna.capture_sweep()

    assert closed_flags["inst"] >= 1
    assert closed_flags["rm"] == 1

    # Copper Mountain must allocate 3 simultaneous traces and read TRAC1..3 without overwriting PAR1
    written.clear()
    queried.clear()
    state.update({"idn": "Copper Mountain Technologies,S5065,12345", "fail_once": True, "truncate": False})
    with PyVisaScpiVna("TCPIP0::127.0.0.1::5025::SOCKET") as cmt:
        assert cmt.dialect.vendor_id == "copper_mountain"
        assert "CALC1:PAR:COUN 3" in written
        assert "CALC1:PAR2:DEF S21" in written
        cmt.capture_sweep()
        assert "CALC1:TRAC1:DATA:SDAT?" in queried
        assert "CALC1:TRAC2:DATA:SDAT?" in queried
        assert "CALC1:TRAC3:DATA:SDAT?" in queried


def test_opensource_runner_security_dry_run_mocked_exec_and_missing_s2p_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(opensource_runner, "get_opensource_jobs_root", lambda: tmp_path.resolve())

    # 1. Capabilities endpoint
    caps_resp = client.get("/api/v1/em/opensource/capabilities")
    assert caps_resp.status_code == 200
    assert "openems" in caps_resp.json()["data"]
    assert "palace" in caps_resp.json()["data"]

    # 2. Code-injection attempt in filter_kind must be rejected with HTTP 422 before creating any directory
    inj_resp = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": 'coaxial"""\nimport os\n"""',
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "dry_run_export_only": True,
        },
    )
    assert inj_resp.status_code == 422
    assert list(tmp_path.iterdir()) == []

    # 3. Malformed geometry_payload must return HTTP 422 and NEVER leak an empty job dir
    bad_geom = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "geometry_payload": {"order": 4, "rod_lengths_mm": 22.0},
            "dry_run_export_only": True,
        },
    )
    assert bad_geom.status_code == 422
    assert list(tmp_path.iterdir()) == []

    # 4. Dry-run bundle export (generates runnable openEMS + MSH2 Gmsh + Palace Boundaries JSON)
    dry_resp = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "geometry_payload": {
                "filter_kind": "coaxial_cavity",
                "order": 4,
                "cavity_width_mm": 22.0,
                "cavity_height_mm": 28.0,
                "rod_diameter_mm": 6.0,
                "rod_lengths_mm": [22.0, 22.0, 22.0, 22.0],
            },
            "dry_run_export_only": True,
        },
    )
    assert dry_resp.status_code == 200, dry_resp.text
    dry_dir = Path(dry_resp.json()["data"]["workdir"])
    assert "FDTD.Run(" in (dry_dir / "run_openems.py").read_text(encoding="utf-8")
    assert "LumpedPort" in (dry_dir / "palace_config.json").read_text(encoding="utf-8")
    assert "MshFileVersion = 2.2" in (dry_dir / "gmsh_mesh.geo").read_text(encoding="utf-8")

    # 5. Mocked async execution producing an .s2p output -> status == completed
    monkeypatch.setattr(
        opensource_runner,
        "probe_opensource_capabilities",
        lambda: {
            "openems": {"available": True, "python_bindings": True, "binary": "openEMS", "octave_binary": None},
            "palace": {"available": True, "palace_binary": "palace", "gmsh_binary": "gmsh"},
        },
    )

    def _fake_run_ok(cmd: list[str], *, cwd: Path, timeout_s: int) -> subprocess.CompletedProcess[str]:
        (cwd / "result.s2p").write_text("# MHz S RI R 50\n2350 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="openEMS done", stderr="")

    monkeypatch.setattr(opensource_runner, "_run_subprocess_cmd", _fake_run_ok)
    run_resp = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "step_content": "ISO-10303-21;\nEND-ISO-10303-21;\n",
            "dry_run_export_only": False,
        },
    )
    assert run_resp.status_code == 200, run_resp.text
    job_id = run_resp.json()["data"]["job_id"]
    final_status: dict[str, Any] = {}
    for _ in range(40):
        poll = client.get(f"/api/v1/em/opensource/jobs/{job_id}")
        assert poll.status_code == 200
        final_status = poll.json()["data"]
        if final_status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert final_status["status"] == "completed", final_status
    assert final_status["s2p_filename"] == "result.s2p"

    # 6. Solver exiting 0 WITHOUT producing .s2p must be marked FAILED (not falsely completed!)
    monkeypatch.setattr(
        opensource_runner,
        "_run_subprocess_cmd",
        lambda cmd, *, cwd, timeout_s: subprocess.CompletedProcess(cmd, 0, stdout="noop", stderr=""),
    )
    noop_resp = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "coaxial_cavity",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "step_content": "ISO-10303-21;\nEND-ISO-10303-21;\n",
            "dry_run_export_only": False,
        },
    )
    assert noop_resp.status_code == 200
    noop_id = noop_resp.json()["data"]["job_id"]
    noop_status: dict[str, Any] = {}
    for _ in range(40):
        poll = client.get(f"/api/v1/em/opensource/jobs/{noop_id}")
        noop_status = poll.json()["data"]
        if noop_status["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert noop_status["status"] == "failed"
    assert ".s2p" in (noop_status.get("error") or "")

    # 7. Path-traversal guard on job polling
    bad_job = client.get("/api/v1/em/opensource/jobs/..evil")
    assert bad_job.status_code == 422


# ---------------------------------------------------------------------------
# B3: Monolith Slimming Re-Export Identity & Route Parity + Zero-IO Core AST Gate
# ---------------------------------------------------------------------------


def test_primitives_3d_reexport_identity_and_projects_cat_routes() -> None:
    assert geometry_3d.BoxPrimitive3D is primitives_3d.BoxPrimitive3D
    assert geometry_3d.Filter3DModel is primitives_3d.Filter3DModel
    assert geometry_3d.PartMesh3D is primitives_3d.PartMesh3D
    assert geometry_3d.verify_mesh_watertight is primitives_3d.verify_mesh_watertight
    assert geometry_3d._make_part is primitives_3d._make_part

    r_dev = client.get("/api/v1/cat/devices")
    assert r_dev.status_code == 200 and r_dev.json()["ok"] is True
    r_proj = client.get("/api/v1/projects")
    assert r_proj.status_code == 200 and r_proj.json()["ok"] is True


def test_all_backend_core_modules_remain_strictly_zero_io() -> None:
    forbidden = {"os", "pathlib", "io", "subprocess", "fastapi", "skrf", "bridge_em", "shutil", "socket"}
    core_dir = Path(__file__).resolve().parents[1] / "app" / "core"
    py_files = sorted(p for p in core_dir.glob("*.py") if p.name != "__init__.py")
    assert len(py_files) >= 21
    assert "spec_wizard.py" in {p.name for p in py_files}
    for p in py_files:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {alias.name!r} in {p.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden from-import {node.module!r} in {p.name}"
                assert not node.module.startswith("app.services"), f"Core imports service in {p.name}"
                assert not node.module.startswith("app.routers"), f"Core imports router in {p.name}"
