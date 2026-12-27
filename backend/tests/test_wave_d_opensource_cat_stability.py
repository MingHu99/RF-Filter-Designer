"""Wave D verification suite: Open-Source EM Pipeline, Real Hardware VNA CAT, Planar ASM Hardening, Stability."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.cat_vna import (
    NanoVnaSerialVna,
    PyVisaScpiVna,
    VnaSweepFrame,
    apply_port_extension_and_deembed,
)
from app.services.eviction import prune_terminal_dict
from app.services.planar_asm import (
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
    compute_oof_rescue_step,
    detect_oof_frequency_shift_scale,
    should_update_broyden_jacobian,
)
from app.services.project_workspace import load_managed_project, save_managed_project
from app.services.touchstone import export_raw_s2p_string, parse_touchstone_s2p_string
from bridge_em.hfss_scripts import BridgeJobManager
from bridge_em.opensource_runner import (
    convert_palace_csv_to_s2p,
    launch_opensource_em_job,
    prune_opensource_jobs,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# D1: Open-Source 3D EM Pipeline (STL, Inverted-Fluid Gmsh, Palace CSV->S2P, API)
# ---------------------------------------------------------------------------


def test_d1_opensource_stl_gmsh_inverted_fluid_and_palace_csv_to_s2p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "os_jobs"))
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    siw = synthesize_siw_filter(
        cm,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
    )
    payload = {
        "filter_kind": "siw_cavity",
        "center_freq_mhz": 28000.0,
        "bandwidth_mhz": 1400.0,
        "substrate_preset": "rogers_5880",
        "substrate_er": float(siw.substrate["er"]),
        "substrate_tan_d": float(siw.substrate["tan_d"]),
        "substrate_height_mm": float(siw.substrate["height_mm"]),
        "siw_cavity_shape": "rectangular",
        "siw_layout": siw.layout,
        "siw_feed_type": siw.feed.feed_type,
        "via_diameter_mm": siw.via_diameter_mm,
        "via_pitch_mm": siw.via_pitch_mm,
        "siw_cavities": [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm, c.effective_dim_mm]
            for c in siw.cavities
        ],
        "siw_iris_apertures": [
            [a.i, a.j, a.aperture_width_mm]
            for a in siw.apertures
            if a.kind != "cross_slot"
        ],
        "taper_width_mm": siw.feed.taper_width_mm,
        "taper_length_mm": siw.feed.taper_length_mm,
        "equivalent_wall_mode": True,
    }
    res = launch_opensource_em_job(
        solver="palace",
        filter_kind="siw_cavity",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        geometry_payload=payload,
        dry_run_export_only=True,
    )
    job_dir = (tmp_path / "os_jobs" / res["job_id"]).resolve()
    assert (job_dir / "metal_parts.stl").is_file()
    assert (job_dir / "metal_parts.step").is_file()
    assert (job_dir / "dielectric_substrate.stl").is_file()
    assert (job_dir / "dielectric_substrate.step").is_file()
    stl_txt = (job_dir / "metal_parts.stl").read_text(encoding="utf-8")
    assert stl_txt.startswith("solid FilterMetal") and "facet normal" in stl_txt and "endsolid FilterMetal" in stl_txt

    geo_txt = (job_dir / "gmsh_mesh.geo").read_text(encoding="utf-8")
    assert 'ShapeFromFile("metal_parts.step")' in geo_txt
    assert 'ShapeFromFile("dielectric_substrate.step")' in geo_txt
    assert "BooleanDifference" in geo_txt
    assert "BooleanFragments" in geo_txt
    assert "post_diel_substrate() += Volume In BoundingBox" in geo_txt
    assert 'Physical Volume("AirDomain", 1) = {air_rem()};' in geo_txt
    assert "Abs(CombinedBoundary{ Volume{frag_vols()}; })" in geo_txt
    assert "Surface In BoundingBox" in geo_txt

    import json

    palace_obj = json.loads((job_dir / "palace_config.json").read_text(encoding="utf-8"))
    mats = palace_obj["Domains"]["Materials"]
    assert len(mats) == 2
    assert math.isclose(mats[0]["Permittivity"], 1.0)
    assert math.isclose(mats[1]["Permittivity"], float(siw.substrate["er"]), rel_tol=1e-3)
    assert palace_obj["Boundaries"]["LumpedPort"][0]["Direction"] == "+Z"
    assert palace_obj["Boundaries"]["LumpedPort"][1]["Direction"] == "+Z"

    openems_txt = (job_dir / "run_openems.py").read_text(encoding="utf-8")
    assert "metal_prop.AddBox(" in openems_txt
    assert "diel_prop.AddBox(" in openems_txt
    assert "metal_parts.stl" not in openems_txt
    assert "dielectric_substrate.stl" not in openems_txt
    assert "priority=90" in openems_txt

    # Verify AWS Palace postpro/port-S.csv -> Touchstone .s2p conversion
    csv_path = job_dir / "port-S.csv"
    csv_path.write_text(
        "f (GHz), |S[1][1]| (dB), arg(S[1][1]) (deg), |S[2][1]| (dB), arg(S[2][1]) (deg), |S[2][2]| (dB), arg(S[2][2]) (deg)\n"
        "27.0, -2.0, -45.0, -15.0, 90.0, -2.1, -44.0\n"
        "27.5, -10.0, -90.0, -1.2, 30.0, -10.2, -88.0\n"
        "28.0, -24.0, -135.0, -0.35, -10.0, -23.5, -132.0\n"
        "28.5, -11.0, 170.0, -1.1, -60.0, -10.8, 168.0\n"
        "29.0, -1.8, 120.0, -16.0, -120.0, -1.9, 118.0\n",
        encoding="utf-8",
    )
    out_s2p = job_dir / "palace_result.s2p"
    s2p_text = convert_palace_csv_to_s2p(csv_path, out_s2p)
    assert out_s2p.is_file()
    parsed = parse_touchstone_s2p_string(s2p_text)
    assert parsed.freq_mhz.size == 5
    assert math.isclose(float(parsed.freq_mhz[2]), 28000.0, abs_tol=1e-3)
    assert abs(20.0 * math.log10(abs(parsed.s11[2])) - (-24.0)) < 0.02
    assert abs(20.0 * math.log10(abs(parsed.s21[2])) - (-0.35)) < 0.02


def test_d1_api_opensource_launch_resolves_planar_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "os_api_jobs"))
    caps_resp = client.get("/api/v1/em/opensource/capabilities")
    assert caps_resp.status_code == 200
    assert "openems" in caps_resp.json()["data"]
    assert "palace" in caps_resp.json()["data"]

    cm = synthesize_coupling_matrix(order=3, return_loss_db=18.0, topology="inline").matrix
    launch_resp = client.post(
        "/api/v1/em/opensource/launch",
        json={
            "solver": "openems",
            "filter_kind": "microstrip_hairpin",
            "center_freq_mhz": 5000.0,
            "bandwidth_mhz": 350.0,
            "dry_run_export_only": True,
            "geometry_payload": {
                "filter_kind": "microstrip_hairpin",
                "matrix": cm.matrix.tolist(),
                "center_freq_mhz": 5000.0,
                "bandwidth_mhz": 350.0,
                "substrate_preset": "rogers_4350b",
            },
        },
    )
    assert launch_resp.status_code == 200, launch_resp.text
    job = launch_resp.json()["data"]
    assert job["status"] == "completed"
    assert job["dry_run_export_only"] is True
    assert "metal_parts.stl" in job["files"]
    assert "dielectric_substrate.stl" in job["files"]

    poll_resp = client.get(f"/api/v1/em/opensource/jobs/{job['job_id']}")
    assert poll_resp.status_code == 200
    assert poll_resp.json()["data"]["job_id"] == job["job_id"]


def test_d1_coax_feedthrough_and_dr_multi_dielectric_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path / "os_multi_diel"))
    # 1. Coaxial cavity with glass_bead feedthrough: insulator must be dielectric (NOT metal_parts.stl!)
    coax_res = launch_opensource_em_job(
        solver="palace",
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        geometry_payload={
            "filter_kind": "coaxial_cavity",
            "order": 3,
            "rod_lengths_mm": [22.0, 22.0, 22.0],
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 30.0,
            "feedthrough_preset": "bead_038",
        },
        dry_run_export_only=True,
    )
    coax_dir = (tmp_path / "os_multi_diel" / coax_res["job_id"]).resolve()
    assert (coax_dir / "dielectric_feedthrough_glass.stl").is_file()
    coax_palace = json.loads((coax_dir / "palace_config.json").read_text(encoding="utf-8"))
    assert coax_palace["Boundaries"]["LumpedPort"][0]["Direction"] == "+R"
    assert any(m["Permittivity"] > 3.5 for m in coax_palace["Domains"]["Materials"])
    # Verify decorative un-bored external SMA barrel/flange/hex_nut are excluded from metal_parts.step
    coax_metal_step = (coax_dir / "metal_parts.step").read_text(encoding="utf-8").lower()
    assert "port1_barrel" not in coax_metal_step
    assert "port1_flange" not in coax_metal_step
    assert "port1_hex_nut" not in coax_metal_step
    coax_geo = (coax_dir / "gmsh_mesh.geo").read_text(encoding="utf-8")
    assert "Abs(CombinedBoundary{ Volume{frag_vols()}; })" in coax_geo
    assert "post_diel_feedthrough_glass() += Volume In BoundingBox" in coax_geo

    # 1b. Coaxial PTFE bulkhead preset (sma_ptfe_127): overhanging PTFE & pin MUST trim flush to housing wall (-43..+43 mm)!
    ptfe_res = launch_opensource_em_job(
        solver="palace",
        filter_kind="coaxial_cavity",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        geometry_payload={
            "filter_kind": "coaxial_cavity",
            "order": 3,
            "rod_lengths_mm": [22.0, 22.0, 22.0],
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 30.0,
            "feedthrough_preset": "sma_ptfe_127",
        },
        dry_run_export_only=True,
    )
    ptfe_dir = (tmp_path / "os_multi_diel" / ptfe_res["job_id"]).resolve()
    assert (ptfe_dir / "dielectric_feedthrough_ptfe.stl").is_file()
    ptfe_geo = (ptfe_dir / "gmsh_mesh.geo").read_text(encoding="utf-8")
    # Housing X spans -43..+43 (length 86.0); must NOT expand to -46.9..+46.9 (93.8)!
    assert "Box(air_box) = {-43.0000," in ptfe_geo
    assert ", 86.0000," in ptfe_geo
    ptfe_openems = (ptfe_dir / "run_openems.py").read_text(encoding="utf-8")
    assert "-43.0," in ptfe_openems and "-42.75," in ptfe_openems
    assert "42.75," in ptfe_openems and "43.0," in ptfe_openems
    assert "-46.9" not in ptfe_openems
    # Verify ALL exported coaxial metal parts (incl. tuning screws, excl. lid bolts) stay within housing z<=34 mm!
    from bridge_em.model_factory import build_model_from_payload
    from bridge_em.opensource_runner import _partition_model_materials

    ptfe_mdl = build_model_from_payload(
        {
            "filter_kind": "coaxial_cavity",
            "order": 3,
            "rod_lengths_mm": [22.0, 22.0, 22.0],
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 30.0,
            "feedthrough_preset": "sma_ptfe_127",
        }
    )
    m_parts, d_grps, h_min, h_max = _partition_model_materials(ptfe_mdl, None, filter_kind="coaxial_cavity")
    assert h_min is not None and h_max is not None
    for part in [*m_parts, *(p for g in d_grps for p in g["parts"])]:
        for ax in range(3):
            assert part.bounds_mm[0][ax] >= h_min[ax] - 1e-4
            assert part.bounds_mm[1][ax] <= h_max[ax] + 1e-4

    # 2. Dielectric resonator: ceramic puck (er=36), quartz support (er~3.78), and PTFE insulator (er=2.1) stay distinct!
    dr_res = launch_opensource_em_job(
        solver="openems",
        filter_kind="dielectric_resonator",
        center_freq_mhz=3500.0,
        bandwidth_mhz=80.0,
        geometry_payload={
            "filter_kind": "dielectric_resonator",
            "order": 3,
            "center_freq_mhz": 3500.0,
            "bandwidth_mhz": 80.0,
            "ceramic_er": 36.0,
            "ceramic_tan_d": 0.0001,
        },
        dry_run_export_only=True,
    )
    dr_dir = (tmp_path / "os_multi_diel" / dr_res["job_id"]).resolve()
    assert (dr_dir / "dielectric_ceramic.stl").is_file()
    assert (dr_dir / "dielectric_quartz_support.stl").is_file()
    assert (dr_dir / "dielectric_feedthrough_ptfe.stl").is_file()
    dr_palace = json.loads((dr_dir / "palace_config.json").read_text(encoding="utf-8"))
    ers = sorted(float(m["Permittivity"]) for m in dr_palace["Domains"]["Materials"])
    assert len(ers) == 4
    assert math.isclose(ers[0], 1.0)
    assert 2.0 <= ers[1] <= 2.2
    assert 3.5 <= ers[2] <= 4.0
    assert math.isclose(ers[3], 36.0, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# D2: Hardware VNA CAT (NanoVNA Serial, REAL,64 Binary + Fallback, De-Embed)
# ---------------------------------------------------------------------------


class _FakeNanoVnaSerial:
    def __init__(self, *, use_scan: bool = True, cal_state: str = "off") -> None:
        self.use_scan = use_scan
        self.cal_state = cal_state
        self.closed = False
        self.commands: list[str] = []
        self._buf: list[bytes] = []

    def reset_input_buffer(self) -> None:
        self._buf.clear()

    def write(self, data: bytes) -> int:
        cmd = data.decode("ascii").strip()
        self.commands.append(cmd)
        self._buf = [f"{cmd}\r\n".encode("ascii")]
        if cmd == "cal":
            self._buf.append(f"{self.cal_state}\r\n".encode("ascii"))
        elif cmd.startswith("scan "):
            if self.use_scan:
                parts = cmd.split()
                f0, f1, n_pts = float(parts[1]), float(parts[2]), int(parts[3])
                assert n_pts <= 101, f"NanoVNA firmware rejects scan pts > 101 (got {n_pts})"
                for f_hz in np.linspace(f0, f1, n_pts):
                    self._buf.append(f"{f_hz:.0f} 0.1 -0.2 0.85 0.05\r\n".encode("ascii"))
        elif cmd == "frequencies":
            for k in range(11):
                self._buf.append(f"{2.3e9 + k * 2e7:.0f}\r\n".encode("ascii"))
        elif cmd == "data 0":
            for _ in range(11):
                self._buf.append(b"0.12 -0.18\r\n")
        elif cmd == "data 1":
            for _ in range(11):
                self._buf.append(b"0.82 0.04\r\n")
        self._buf.append(b"ch> ")
        return len(data)

    def readline(self) -> bytes:
        return self._buf.pop(0) if self._buf else b""

    def close(self) -> None:
        self.closed = True


def test_d2_nanovna_serial_scan_fallback_and_cal() -> None:
    ser1 = _FakeNanoVnaSerial(use_scan=True, cal_state="off")
    vna1 = NanoVnaSerialVna("SERIAL::COM7", serial_port=ser1)
    vna1.configure_sweep(2300.0, 2500.0, 251)
    assert vna1.check_calibration_status() is False
    frame1 = vna1.capture_sweep()
    # Segmented sweep automatically splits 251 pts into 3 <=101-pt hardware scans!
    scan_cmds = [c for c in ser1.commands if c.startswith("scan ")]
    assert len(scan_cmds) == 3
    assert frame1.freq_mhz.size == 251
    assert np.all(np.diff(frame1.freq_mhz) > 0.0)
    assert np.allclose(frame1.s11, frame1.s22)
    assert abs(frame1.s21[0] - complex(0.85, 0.05)) < 1e-6
    vna1.close()
    assert ser1.closed

    ser2 = _FakeNanoVnaSerial(use_scan=False, cal_state="on")
    vna2 = NanoVnaSerialVna("COM8", serial_port=ser2)
    assert vna2.check_calibration_status() is True
    frame2 = vna2.capture_sweep()
    assert frame2.freq_mhz.size == 11
    assert abs(frame2.s11[0] - complex(0.12, -0.18)) < 1e-6


class _FakeVisaResource:
    def __init__(self, *, support_binary: bool, idn: str = "KEYSIGHT TECHNOLOGIES,N5242B,MY12345,A.15") -> None:
        self.support_binary = support_binary
        self.idn = idn
        self.writes: list[str] = []
        self.cleared = False
        self.timeout = 5000
        self._freqs = np.linspace(2.3e9, 2.5e9, 21, dtype=np.float64)
        self._s_flat = np.zeros(42, dtype=np.float64)
        self._s_flat[0::2] = 0.25
        self._s_flat[1::2] = -0.10

    def query(self, cmd: str) -> str:
        if cmd == "*IDN?":
            return self.idn
        if "CORR:STAT" in cmd:
            return "1"
        return "1"

    def clear(self) -> None:
        self.cleared = True

    def write(self, cmd: str) -> None:
        self.writes.append(cmd)

    def query_binary_values(self, cmd: str, **_kwargs: Any) -> np.ndarray:
        if not self.support_binary:
            raise RuntimeError("Binary block transfer unsupported")
        return self._freqs if "FREQ" in cmd else self._s_flat

    def query_ascii_values(self, cmd: str) -> list[float]:
        return (self._freqs if "FREQ" in cmd else self._s_flat).tolist()

    def close(self) -> None:
        return None


def test_d2_pyvisa_real64_binary_and_ascii_fallback() -> None:
    visa_bin = _FakeVisaResource(support_binary=True)
    vna_bin = PyVisaScpiVna("TCPIP0::192.168.1.50::inst0::INSTR", visa_resource=visa_bin)
    assert vna_bin.binary_real64_active is True
    assert "FORM:DATA REAL,64" in visa_bin.writes
    frame = vna_bin.capture_sweep()
    assert frame.freq_mhz.size == 21
    assert abs(frame.s11[0] - complex(0.25, -0.10)) < 1e-9

    visa_asc = _FakeVisaResource(support_binary=False)
    vna_asc = PyVisaScpiVna("TCPIP0::192.168.1.51::inst0::INSTR", visa_resource=visa_asc)
    frame_fb = vna_asc.capture_sweep()
    assert frame_fb.freq_mhz.size == 21
    assert vna_asc.binary_real64_active is False
    assert visa_asc.cleared is True
    assert "FORM:DATA ASC" in visa_asc.writes
    # Re-initializing traces after fallback must keep binary disabled!
    vna_asc._init_traces()
    assert vna_asc.binary_real64_active is False

    # Keysight ENA E5071C must use `FORM:DATA REAL` (not `REAL,64`)
    visa_ena = _FakeVisaResource(support_binary=True, idn="Agilent Technologies,E5071C,MY46100,A.09")
    vna_ena = PyVisaScpiVna("TCPIP0::192.168.1.52::inst0::INSTR", visa_resource=visa_ena)
    assert vna_ena.dialect.vendor_id == "keysight_ena"
    assert "FORM:DATA REAL" in visa_ena.writes
    assert "FORM:DATA REAL,64" not in visa_ena.writes


def test_d2_port_extension_and_t_matrix_fixture_deembedding() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    f_mhz = np.linspace(2250.0, 2550.0, 81, dtype=np.float64)
    sim = simulate_coupling_matrix(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, freq_mhz=f_mhz)

    # Build two realistic non-trivial 2-port fixtures (slight mismatch + attenuation + electrical delay)
    f_hz = f_mhz * 1e6
    theta_l = 2.0 * math.pi * f_hz * 95e-12
    theta_r = 2.0 * math.pi * f_hz * 130e-12
    s11_l = 0.08 * np.exp(-1j * theta_l)
    s21_l = 0.96 * np.exp(-1j * theta_l)
    s22_l = 0.06 * np.exp(-1j * theta_l)
    s11_r = 0.05 * np.exp(-1j * theta_r)
    s21_r = 0.97 * np.exp(-1j * theta_r)
    s22_r = 0.07 * np.exp(-1j * theta_r)

    fix_l_txt = export_raw_s2p_string(f_mhz, s11_l, s21_l, s22_l)
    fix_r_txt = export_raw_s2p_string(f_mhz, s11_r, s21_r, s22_r)
    fix_l = parse_touchstone_s2p_string(fix_l_txt)
    fix_r = parse_touchstone_s2p_string(fix_r_txt)

    # Forward-cascade T_meas = T_L * T_dut * T_R, then add extra port delays (p1=45 ps, p2=70 ps)
    from app.services.cat_vna import _s_to_t_matrix, _t_to_s_matrix

    t_l = _s_to_t_matrix(s11_l, s21_l, s21_l, s22_l)
    t_dut = _s_to_t_matrix(sim.s11, sim.s21, sim.s21, sim.s22)
    t_r = _s_to_t_matrix(s11_r, s21_r, s21_r, s22_r)
    s11_m, s21_m, _s12_m, s22_m = _t_to_s_matrix(np.matmul(np.matmul(t_l, t_dut), t_r))

    p1_ps, p2_ps = 45.0, 70.0
    s11_m = s11_m * np.exp(-1j * 4.0 * math.pi * f_hz * p1_ps * 1e-12)
    s21_m = s21_m * np.exp(-1j * 2.0 * math.pi * f_hz * (p1_ps + p2_ps) * 1e-12)
    s22_m = s22_m * np.exp(-1j * 4.0 * math.pi * f_hz * p2_ps * 1e-12)

    raw_frame = VnaSweepFrame(freq_mhz=f_mhz, s11=s11_m, s21=s21_m, s22=s22_m, timestamp=time.time())
    # Note: port extension applies AFTER fixture de-embed when removing delays between fixture & DUT,
    # or equivalently here let's test pure port-extension roundtrip AND pure fixture cascade roundtrip!
    only_delay_frame = VnaSweepFrame(
        freq_mhz=f_mhz,
        s11=sim.s11 * np.exp(-1j * 4.0 * math.pi * f_hz * p1_ps * 1e-12),
        s21=sim.s21 * np.exp(-1j * 2.0 * math.pi * f_hz * (p1_ps + p2_ps) * 1e-12),
        s22=sim.s22 * np.exp(-1j * 4.0 * math.pi * f_hz * p2_ps * 1e-12),
        timestamp=time.time(),
    )
    rec_delay = apply_port_extension_and_deembed(
        only_delay_frame, port1_delay_ps=p1_ps, port2_delay_ps=p2_ps
    )
    assert np.max(np.abs(rec_delay.s11 - sim.s11)) < 1e-9
    assert np.max(np.abs(rec_delay.s21 - sim.s21)) < 1e-9
    assert np.max(np.abs(rec_delay.s22 - sim.s22)) < 1e-9

    s11_f, s21_f, _, s22_f = _t_to_s_matrix(np.matmul(np.matmul(t_l, t_dut), t_r))
    only_fix_frame = VnaSweepFrame(freq_mhz=f_mhz, s11=s11_f, s21=s21_f, s22=s22_f, timestamp=time.time())
    rec_fix = apply_port_extension_and_deembed(only_fix_frame, fixture_left=fix_l, fixture_right=fix_r)
    assert np.max(np.abs(rec_fix.s11 - sim.s11)) < 1e-5
    assert np.max(np.abs(rec_fix.s21 - sim.s21)) < 1e-5
    assert np.max(np.abs(rec_fix.s22 - sim.s22)) < 1e-5
    assert raw_frame.freq_mhz.size == 81


def test_d2_cat_api_start_with_sweep_points_and_deembed() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    resp = client.post(
        "/api/v1/cat/session/start",
        json={
            "matrix": cm.matrix.tolist(),
            "topology": "folded",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "sweep_points": 401,
            "port1_delay_ps": 18.5,
            "port2_delay_ps": -12.0,
            "seed": 7,
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["sweep_points"] == 401
    assert data["deembed_active"] is True
    assert data["calibration_active"] is True
    assert len(data["freq_mhz"]) == 401


# ---------------------------------------------------------------------------
# D3: Planar Auto-ASM OOF Rescue, RMSE Jacobian Gate & Asymmetric SIW I/O
# ---------------------------------------------------------------------------


def test_d3_oof_rescue_and_broyden_rmse_gate() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    f_mhz = np.linspace(9000.0, 12000.0, 201, dtype=np.float64)
    # Passband shifted +600 MHz above 10000 MHz target (BW = 400 MHz -> drift = 1.5*BW > 0.65*BW)
    sim_shifted = simulate_coupling_matrix(cm, center_freq_mhz=10600.0, bandwidth_mhz=400.0, freq_mhz=f_mhz)
    is_oof, scale, f_meas = detect_oof_frequency_shift_scale(
        f_mhz, sim_shifted.s21, center_freq_mhz=10000.0, bandwidth_mhz=400.0
    )
    assert is_oof is True
    assert 1.04 < scale < 1.08
    assert abs(f_meas - 10600.0) < 60.0

    # Centered passband with an out-of-band spurious spike must NOT skew contiguous -6 dB centroid
    sim_ok = simulate_coupling_matrix(cm, center_freq_mhz=10000.0, bandwidth_mhz=400.0, freq_mhz=f_mhz)
    s21_with_spur = sim_ok.s21.copy()
    s21_with_spur[-10:] = 0.75 + 0j  # strong out-of-band spurious near 12000 MHz
    is_oof_ok, scale_ok, f_meas_ok = detect_oof_frequency_shift_scale(
        f_mhz, s21_with_spur, center_freq_mhz=10000.0, bandwidth_mhz=400.0
    )
    assert is_oof_ok is False
    assert math.isclose(scale_ok, 1.0)
    assert abs(f_meas_ok - 10000.0) < 60.0

    # Broyden RMSE quality gate
    assert should_update_broyden_jacobian(step_norm=0.05, cme_fit_rmse_prev=0.04, cme_fit_rmse_cand=0.05) is True
    assert should_update_broyden_jacobian(step_norm=0.05, cme_fit_rmse_prev=0.04, cme_fit_rmse_cand=0.25) is False
    assert should_update_broyden_jacobian(step_norm=1e-7, cme_fit_rmse_prev=0.01, cme_fit_rmse_cand=0.01) is False


def test_d3_siw_asymmetric_io_iris_split_and_oof_step() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix
    asym = cm.matrix.copy()
    asym[0, 1] *= 1.15
    asym[1, 0] = asym[0, 1]
    asym[4, 5] *= 0.85
    asym[5, 4] = asym[4, 5]

    siw = synthesize_siw_filter(
        CouplingMatrix.from_array(asym, "inline"),
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
    )
    payload = {
        "filter_kind": "siw_cavity",
        "siw_cavity_shape": "rectangular",
        "siw_layout": siw.layout,
        "siw_feed_type": "microstrip_taper",
        "siw_cavities": [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm, c.effective_dim_mm]
            for c in siw.cavities
        ],
        "siw_iris_apertures": [
            [a.i, a.j, a.aperture_width_mm]
            for a in siw.apertures
            if a.kind != "cross_slot"
        ],
        "taper_width_mm": siw.feed.taper_width_mm,
    }
    plan = build_planar_asm_var_plan(payload, asym)
    names = [p.name for p in plan]
    assert "io_iris_in" in names and "io_iris_out" in names

    x0 = np.array([p.init_val for p in plan], dtype=np.float64)
    dx_oof = compute_oof_rescue_step(x0, plan, scale=1.06)
    for spec, d in zip(plan, dx_oof):
        if spec.kind == "cav_dim":
            assert d > 0.0
        else:
            assert d == 0.0

    idx_in = names.index("io_iris_in")
    idx_out = names.index("io_iris_out")
    x1 = x0.copy()
    x1[idx_in] = min(plan[idx_in].hi, x0[idx_in] + 0.12)
    x1[idx_out] = max(plan[idx_out].lo, x0[idx_out] - 0.12)
    out_pl, _ = apply_planar_asm_vector(payload, plan, x1, snap_grid_mm=0.01)
    ap_map = {(int(a[0]), int(a[1])): float(a[2]) for a in out_pl["siw_iris_apertures"]}
    assert ap_map[(0, 1)] > ap_map[(4, 5)]


# ---------------------------------------------------------------------------
# D4: Bounded LRU+TTL Eviction, Atomic Workspace Save, Async /ws/tune Bounds
# ---------------------------------------------------------------------------


def test_d4_bounded_lru_ttl_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = {
        "active_old": {"terminal": False, "ts": 10.0},
        "expired_term": {"terminal": True, "ts": 100.0},
        "term_1": {"terminal": True, "ts": 950.0},
        "term_2": {"terminal": True, "ts": 960.0},
        "term_3": {"terminal": True, "ts": 970.0},
    }
    evicted_cb: list[str] = []
    evicted = prune_terminal_dict(
        store,
        max_terminal=2,
        ttl_s=200.0,
        is_terminal=lambda v: bool(v["terminal"]),
        get_timestamp=lambda v: float(v["ts"]),
        on_evict=lambda k, _v: evicted_cb.append(k),
        now=1000.0,
    )
    assert set(evicted) == {"expired_term", "term_1"}
    assert set(evicted_cb) == {"expired_term", "term_1"}
    assert "active_old" in store
    assert "term_2" in store and "term_3" in store

    # Verify BridgeJobManager bounded eviction
    mgr = BridgeJobManager(max_terminal_jobs=2, terminal_ttl_s=3600.0)
    jobs = [mgr.submit("pyaedt", lambda i=i: {"ok": i}) for i in range(4)]
    deadline = time.time() + 3.0
    while time.time() < deadline and any(j.status not in ("completed", "failed") for j in jobs):
        time.sleep(0.02)
    assert len(mgr._jobs) <= 2

    # Verify opensource job dir pruning
    os_root = tmp_path / "os_prune"
    os_root.mkdir()
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(os_root))
    for i in range(4):
        d = os_root / f"openems_test_{i}"
        d.mkdir()
        (d / "status.json").write_text('{"status": "exported"}', encoding="utf-8")
    removed = prune_opensource_jobs(max_terminal=2, ttl_s=86400.0)
    assert len(removed) == 2
    assert len([p for p in os_root.iterdir() if p.is_dir()]) == 2


def test_d4_atomic_project_save_generation_and_staging_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    base_bundle = {
        "name": "WaveD Atomic Test",
        "structure": {"spec": {"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "topology": "folded"}},
        "data": {"response": {"ok": True}},
    }
    m1 = save_managed_project("wave_d_proj", base_bundle)
    assert m1["generation"] == 1
    m2 = save_managed_project("wave_d_proj", base_bundle)
    assert m2["generation"] == 2
    pdir = tmp_path / "projects" / "wave_d_proj"
    assert not list(pdir.glob(".staging_*"))

    # Inject a non-JSON-serializable object into data.response -> must fail BEFORE mutating live spec.json or project.json!
    corrupt_bundle = {
        "name": "CORRUPTED",
        "structure": {"spec": {"order": 9, "center_freq_mhz": 9999.0, "bandwidth_mhz": 500.0}},
        "data": {"response": {"bad": object()}},
    }
    with pytest.raises(TypeError):
        save_managed_project("wave_d_proj", corrupt_bundle)

    assert not list(pdir.glob(".staging_*"))
    loaded = load_managed_project("wave_d_proj")
    assert loaded["structure"]["spec"]["order"] == 4
    assert loaded["structure"]["spec"]["center_freq_mhz"] == 2400.0

    # Simulate mid-commit replace failure -> previously replaced files must roll back cleanly!
    import app.services.project_workspace as pw

    orig_replace = pw._replace_with_retry
    call_count = {"n": 0}

    def _failing_replace(src: Path, dst: Path) -> None:
        call_count["n"] += 1
        if call_count["n"] == 3 and "_backup" not in str(src):
            raise OSError("Simulated disk failure mid-commit")
        orig_replace(src, dst)

    monkeypatch.setattr(pw, "_replace_with_retry", _failing_replace)
    mutated_bundle = {
        "name": "SHOULD_ROLLBACK",
        "structure": {"spec": {"order": 8, "center_freq_mhz": 8888.0, "bandwidth_mhz": 200.0}},
        "data": {"response": {"ok": False}},
    }
    with pytest.raises(OSError, match="Simulated disk failure"):
        save_managed_project("wave_d_proj", mutated_bundle)
    monkeypatch.setattr(pw, "_replace_with_retry", orig_replace)

    rolled = load_managed_project("wave_d_proj")
    assert rolled["structure"]["spec"]["order"] == 4
    assert rolled["structure"]["spec"]["center_freq_mhz"] == 2400.0

    # Concurrent saves from 4 threads must produce strictly distinct monotonic generations 3..6
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        gens = list(
            pool.map(lambda _i: save_managed_project("wave_d_proj", base_bundle)["generation"], range(4))
        )
    assert sorted(gens) == [3, 4, 5, 6]


def test_d4_ws_tune_async_offload_and_bounds() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    with client.websocket_connect("/ws/tune") as ws:
        ws.send_json(
            {
                "type": "simulate",
                "req_epoch": 17,
                "matrix": cm.matrix.tolist(),
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 101,
                "span_factor": 3.0,
            }
        )
        ok_msg = ws.receive_json()
        assert ok_msg["type"] == "response"
        assert ok_msg["req_epoch"] == 17
        assert len(ok_msg["data"]["freq_mhz"]) == 101

        # Reject out-of-bounds num_points cleanly without closing socket
        ws.send_json(
            {
                "type": "simulate",
                "req_epoch": 18,
                "matrix": cm.matrix.tolist(),
                "num_points": 50000,
            }
        )
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        assert err_msg["req_epoch"] == 18
        assert "num_points" in err_msg["detail"]

        # Reject oversized matrix order > 24
        huge = np.zeros((28, 28), dtype=np.float64).tolist()
        ws.send_json({"type": "simulate", "req_epoch": 19, "matrix": huge})
        err_msg2 = ws.receive_json()
        assert err_msg2["type"] == "error"
        assert err_msg2["req_epoch"] == 19
        assert "order" in err_msg2["detail"]

        # Reject non-dict JSON frame cleanly without dropping WebSocket
        ws.send_json(["not", "an", "object"])
        err_msg3 = ws.receive_json()
        assert err_msg3["type"] == "error"
        assert "object" in err_msg3["detail"]
