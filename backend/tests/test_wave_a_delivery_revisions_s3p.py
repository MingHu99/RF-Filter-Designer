"""Wave A verification suite:
  * A1: Unified Release Pack (.zip) + XSS-safe HTML sign-off report + SHA-256 manifest
        across Coaxial, SIW, Microstrip Hairpin, and Waveguide Iris families
  * A2: Immutable Revision Timeline, S11/S21 & Geometry Diff, Safe Rollback (with auto-backup),
        and path-traversal rejection
  * A3: 3-Port Star-Junction Diplexer Touchstone (.s3p) export & skrf round-trip verification
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import skrf as rf
from fastapi.testclient import TestClient

from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services import project_workspace as pw
from app.services.touchstone import export_touchstone_s3p_string

client = TestClient(app)


def _synth_matrix(order: int = 4, rl: float = 20.0) -> list[list[float]]:
    res = synthesize_coupling_matrix(order=order, return_loss_db=rl, transmission_zeros=[], topology="inline")
    return res.matrix.matrix.tolist()


def _verify_zip_manifest(zip_bytes: bytes) -> tuple[zipfile.ZipFile, dict]:
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
    names = set(zf.namelist())
    assert "manifest.json" in names
    assert "01_Design_Report.html" in names
    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    assert manifest["file_count"] == len(names)
    for fname, meta in manifest["files"].items():
        assert fname in names, f"Manifest file missing from ZIP: {fname}"
        blob = zf.read(fname)
        assert len(blob) == meta["size_bytes"]
        assert hashlib.sha256(blob).hexdigest() == meta["sha256"]
    return zf, manifest


@pytest.mark.parametrize("kind", ["microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"])
def test_direct_planar_touchstone_matches_archive(kind: str) -> None:
    geometry = {
        "filter_kind": kind, "order": 5, "center_freq_mhz": 2400, "bandwidth_mhz": 480,
        "z0_ohm": 60, "lpf_z_high_ohm": 110, "lpf_z_low_ohm": 20, "substrate_preset": "rogers_4350b",
    }
    direct = client.post("/api/v1/export/planar-lpf-s2p?name=LPF", json=geometry)
    assert direct.status_code == 200, direct.text
    data = direct.json()["data"]
    assert data["filename"] == "LPF.s2p"
    assert any("R 60" in row for row in data["content"].splitlines() if row.startswith("#"))
    archive = client.post("/api/v1/projects/release-pack", json={
        "project_name": "LPF", "filter_kind": kind, "spec": geometry, "geometry_payload": geometry,
    })
    assert archive.status_code == 200, archive.text
    zf, _ = _verify_zip_manifest(archive.content)
    assert zf.read("05_Touchstone/LPF.s2p").decode() == data["content"]


def test_release_pack_coaxial_zip_and_sha256_integrity() -> None:
    mat = _synth_matrix(order=4, rl=20.0)
    resp = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "Coax_2400_N4",
            "filter_kind": "coaxial_cavity",
            "spec": {
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "return_loss_db": 20.0,
                "unloaded_q": 3000.0,
            },
            "matrix": mat,
            "geometry_payload": {
                "filter_kind": "coaxial_cavity",
                "order": 4,
                "cavity_width_mm": 22.0,
                "cavity_height_mm": 28.0,
                "rod_diameter_mm": 6.0,
                "rod_lengths_mm": [22.1, 22.0, 22.0, 22.1],
                "material": "aluminum",
                "resonator_material": "silver",
            },
            "response_mode": "zip",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "application/zip"
    zf, manifest = _verify_zip_manifest(resp.content)
    names = set(zf.namelist())
    assert "02_CAD_STEP_DXF/Coax_2400_N4.step" in names
    assert "02_CAD_STEP_DXF/Coax_2400_N4.dxf" in names
    assert "04_BOM_CNC_CSV/coaxial_bom.md" in names
    assert "04_BOM_CNC_CSV/cnc_holes.csv" in names
    assert "05_Touchstone/Coax_2400_N4.s2p" in names
    assert "ISO-10303-21;" in zf.read("02_CAD_STEP_DXF/Coax_2400_N4.step").decode("utf-8")
    assert manifest["filter_kind"] == "coaxial_cavity"


def test_release_pack_siw_auto_resolves_gerber_and_escapes_xss() -> None:
    mat = _synth_matrix(order=4, rl=20.0)
    resp = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": 'SIW_<script>alert(1)</script>_10G',
            "filter_kind": "siw_cavity",
            "spec": {
                "order": 4,
                "center_freq_mhz": 10000.0,
                "bandwidth_mhz": 400.0,
                "return_loss_db": 20.0,
            },
            "matrix": mat,
            "geometry_payload": {
                "filter_kind": "siw_cavity",
                "order": 4,
                "substrate_preset": "rogers_5880",
                "substrate_er": 2.2,
                "substrate_tan_d": 0.0009,
                "substrate_height_mm": 0.254,
                "via_diameter_mm": 0.3,
                "via_pitch_mm": 0.55,
            },
            "response_mode": "json",
        },
    )
    assert resp.status_code == 200, resp.text
    env = resp.json()
    assert env["ok"] is True
    zip_bytes = base64.b64decode(env["data"]["zip_base64"])
    zf, _ = _verify_zip_manifest(zip_bytes)
    names = set(zf.namelist())
    assert any(n.startswith("03_PCB_Gerber_Excellon/") for n in names)
    assert "04_BOM_CNC_CSV/pcb_siw_bom.md" in names
    report_html = zf.read("01_Design_Report.html").decode("utf-8")
    assert "<script>" not in report_html
    assert "&lt;script&gt;" in report_html


def test_rectangular_waveguide_delivery_uses_selected_band_and_material() -> None:
    design = {"matrix": _synth_matrix(), "center_freq_mhz": 28000, "bandwidth_mhz": 850}
    dims = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={**design, "material": "copper", "export_fmt": "dxf"},
    ).json()["data"]
    geometry = {**design, "filter_kind": "waveguide_iris", "housing_material": "copper"}
    bom = client.post("/api/v1/em/geometry/bom", json=geometry).json()["data"]
    assert bom["band_name"] == dims["band"]
    assert bom["housing_material"] == "copper"
    for field in ("wall_thickness_mm", "iris_widths_mm", "cavity_lengths_mm"):
        assert bom[field] == dims[field]
    custom = client.post("/api/v1/em/geometry/bom", json={**geometry, "wall_thickness_mm": 3.25})
    assert custom.json()["data"]["wall_thickness_mm"] == 3.25
    drawing = client.post("/api/v1/em/geometry/export", json={**geometry, "fmt": "dxf"})
    assert drawing.json()["data"]["content"] == dims["export_content"]


def test_release_pack_waveguide_iris_family() -> None:
    mat = _synth_matrix(order=4, rl=20.0)
    resp = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "WR90_Xband",
            "filter_kind": "waveguide_iris",
            "spec": {"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 500.0, "return_loss_db": 20.0},
            "matrix": mat,
            "geometry_payload": {
                "filter_kind": "waveguide_iris",
                "order": 4,
                "a_mm": 22.86,
                "b_mm": 10.16,
                "cavity_lengths_mm": [16.2, 16.8, 16.8, 16.2],
                "iris_widths_mm": [11.0, 8.2, 7.6, 8.2, 11.0],
            },
            "response_mode": "zip",
        },
    )
    assert resp.status_code == 200, resp.text
    zf, _ = _verify_zip_manifest(resp.content)
    assert "02_CAD_STEP_DXF/WR90_Xband.step" in set(zf.namelist())
    assert "02_CAD_STEP_DXF/WR90_Xband.dxf" in set(zf.namelist())
    assert "04_BOM_CNC_CSV/waveguide_iris_bom.md" in zf.namelist()
    assert b"iris_width" in zf.read("04_BOM_CNC_CSV/waveguide_iris_dimensions.csv")


@pytest.mark.parametrize("dual_mode", [False, True])
def test_circular_waveguide_delivery_matches_dimension_and_bom(dual_mode: bool) -> None:
    spec = {"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 300.0}
    matrix = _synth_matrix()
    design = {**spec, "matrix": matrix, "dual_mode": dual_mode}
    dims = client.post(
        "/api/v1/dimension/waveguide",
        json={**design, "mode": "circular", "material": "copper", "export_fmt": "dxf"},
    ).json()["data"]
    geometry = {**design, "filter_kind": "waveguide_circular", "housing_material": "copper"}
    response = client.post("/api/v1/em/geometry/bom", json=geometry)
    assert response.status_code == 200, response.text
    bom = response.json()["data"]
    assert bom["tuner_count"] == (12 if dual_mode else 4)
    assert bom["housing_material"] == "copper"
    for field in ("wall_thickness_mm", "iris_diameters_mm", "cavity_lengths_mm"):
        assert bom[field] == dims[field]
    assert bom["csv"].count("iris_diameter,") == 5
    custom = client.post("/api/v1/em/geometry/bom", json={**geometry, "wall_thickness_mm": 2.75})
    assert custom.json()["data"]["wall_thickness_mm"] == 2.75
    response = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "TE111",
            "filter_kind": "waveguide_circular",
            "spec": spec,
            "matrix": matrix,
            "geometry_payload": geometry,
        },
    )
    assert response.status_code == 200, response.text
    zf, manifest = _verify_zip_manifest(response.content)
    assert manifest["filter_kind"] == "waveguide_circular"
    assert zf.read("04_BOM_CNC_CSV/waveguide_circular_bom.md").decode() == bom["markdown"]
    assert zf.read("04_BOM_CNC_CSV/waveguide_circular_dimensions.csv").decode() == bom["csv"]
    assert zf.read("02_CAD_STEP_DXF/TE111.dxf").decode() == dims["export_content"]
    assert zf.read("02_CAD_STEP_DXF/TE111.step").startswith(b"ISO-10303-21")
    assert any(name.endswith(".s2p") for name in zf.namelist())


def test_circular_solver_uses_actual_design(monkeypatch: pytest.MonkeyPatch) -> None:
    from bridge_em import opensource_runner

    monkeypatch.setattr(opensource_runner, "launch_opensource_em_job", lambda **kwargs: kwargs["geometry_payload"])
    design = {"matrix": _synth_matrix(), "order": 4, "material": "copper", "dual_mode": True}
    frequencies = {"center_freq_mhz": 10000.0, "bandwidth_mhz": 300.0}
    expected = client.post(
        "/api/v1/dimension/waveguide", json={**design, **frequencies, "mode": "circular"}
    ).json()["data"]
    job = client.post(
        "/api/v1/em/opensource/launch",
        json={**frequencies, "filter_kind": "waveguide_circular", "geometry_payload": design, "dry_run_export_only": True},
    )
    assert job.status_code == 200, job.text
    for key in ("dual_mode", "housing_material", "radius_mm", "cavity_lengths_mm", "iris_diameters_mm"):
        assert job.json()["data"][key] == expected[key]


def test_managed_project_preserves_pending_synthesis(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pw, "get_projects_root", lambda: tmp_path.resolve())
    structure = {"spec": {"order": 4}, "synthesis_stale": True, "active_matrix": _synth_matrix()}
    pw.save_managed_project("pending", {"schema_version": 5, "structure": structure})
    restored = pw.load_managed_project("pending")
    assert restored["structure"]["synthesis_stale"] is True
    assert restored["active_matrix"] == structure["active_matrix"]
    structure.pop("synthesis_stale")
    pw.save_managed_project("pending", {"schema_version": 5, "structure": structure})
    assert pw.load_managed_project("pending")["synthesis_stale"] is False


def test_revision_timeline_diff_rollback_and_traversal_guard(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pw, "get_projects_root", lambda: tmp_path.resolve())

    def _bundle(rod_len: float, rl_db: float, s11_val: float) -> dict:
        return {
            "name": "WaveA_Test_Proj",
            "spec": {"name": "WaveA_Test_Proj", "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
            "cavity_config": {"filterKind": "coaxial_cavity", "cavityWidthMm": 22.0, "rodLengthMm": rod_len},
            "cached_results": {
                "em_space_mapping": {
                    "converged": rl_db >= 20.0,
                    "final_return_loss_db": rl_db,
                    "final_insertion_loss_db": 0.45,
                    "freq_mhz": [2350.0, 2400.0, 2450.0],
                    "fine_s11_db": [-10.0, s11_val, -10.0],
                    "fine_s21_db": [-0.8, -0.45, -0.8],
                    "final_design": {"resonator_lengths_mm": [rod_len, rod_len - 0.1, rod_len - 0.1, rod_len]},
                }
            },
        }

    # Save baseline v1 & snapshot
    pw.save_managed_project("proj_wave_a", _bundle(22.0, 18.5, -18.5))
    r1 = client.post("/api/v1/projects/proj_wave_a/revisions", json={"revision_tag": "rev_v1", "note": "Baseline"})
    assert r1.status_code == 200 and r1.json()["data"]["revision_tag"] == "rev_v1"

    # Update to tuned v2 & snapshot
    pw.save_managed_project("proj_wave_a", _bundle(22.35, 23.2, -23.2))
    r2 = client.post("/api/v1/projects/proj_wave_a/revisions", json={"revision_tag": "rev_v2", "note": "Post ASM"})
    assert r2.status_code == 200 and r2.json()["data"]["revision_tag"] == "rev_v2"

    # Diff rev_v1 -> rev_v2
    rdiff = client.get("/api/v1/projects/proj_wave_a/revisions/diff", params={"rev_a": "rev_v1", "rev_b": "rev_v2"})
    assert rdiff.status_code == 200, rdiff.text
    diff = rdiff.json()["data"]
    assert diff["delta_rl_db"] == pytest.approx(4.7, abs=1e-3)
    assert diff["changed_count"] >= 2
    rod_row = next(row for row in diff["param_diffs"] if row["param"] == "rodLengthMm")
    assert rod_row["delta"] == pytest.approx(0.35, abs=1e-4)

    # Single revision inspection
    rget = client.get("/api/v1/projects/proj_wave_a/revisions/rev_v1")
    assert rget.status_code == 200
    assert rget.json()["data"]["final_rl_db"] == pytest.approx(18.5)

    # Rollback to rev_v1 -> auto-creates pre_rollback_* backup and restores rodLengthMm=22.0
    rrb = client.post("/api/v1/projects/proj_wave_a/revisions/rev_v1/rollback")
    assert rrb.status_code == 200, rrb.text
    rb_data = rrb.json()["data"]
    assert rb_data["rolled_back_to"] == "rev_v1"
    assert rb_data["backup_revision"]["revision_tag"].startswith("pre_rollback_")
    assert rb_data["restored_bundle"]["cavity_config"]["rodLengthMm"] == pytest.approx(22.0)

    # Verify backup actually preserved v2 state
    backup_tag = rb_data["backup_revision"]["revision_tag"]
    rb_check = client.get(f"/api/v1/projects/proj_wave_a/revisions/{backup_tag}")
    assert rb_check.status_code == 200
    assert rb_check.json()["data"]["final_rl_db"] == pytest.approx(23.2)

    # Path traversal guards
    bad1 = client.get("/api/v1/projects/proj_wave_a/revisions/diff", params={"rev_a": "../outside", "rev_b": "rev_v1"})
    assert bad1.status_code == 422
    bad2 = client.post("/api/v1/projects/..evil/revisions/rev_v1/rollback")
    assert bad2.status_code == 422
    bad3 = client.post("/api/v1/projects/..%2Fevil/revisions/rev_v1/rollback")
    assert bad3.status_code in (404, 405, 422)


def test_diplexer_s3p_export_and_skrf_roundtrip() -> None:
    resp = client.post(
        "/api/v1/export/diplexer-s3p",
        json={
            "ch1_order": 4,
            "ch1_center_freq_mhz": 1950.0,
            "ch1_bandwidth_mhz": 60.0,
            "ch1_return_loss_db": 20.0,
            "ch2_order": 4,
            "ch2_center_freq_mhz": 2140.0,
            "ch2_bandwidth_mhz": 60.0,
            "ch2_return_loss_db": 20.0,
            "optimize_junction": True,
            "fmt": "ri",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["filename"].endswith(".s3p")
    assert data["ch1_passband_rl_db"] > 15.0
    assert data["ch2_passband_rl_db"] > 15.0
    assert data["min_isolation_db"] > 20.0

    # Round-trip parse via scikit-rf Network
    s3p_buf = io.StringIO(data["content"])
    s3p_buf.name = data["filename"]
    ntwk = rf.Network()
    ntwk.read_touchstone(s3p_buf)
    assert ntwk.number_of_ports == 3
    assert len(ntwk.f) > 100
    # Reciprocity check
    assert np.allclose(ntwk.s[:, 0, 1], ntwk.s[:, 1, 0], atol=1e-5)
    assert np.allclose(ntwk.s[:, 0, 2], ntwk.s[:, 2, 0], atol=1e-5)
    assert np.allclose(ntwk.s[:, 1, 2], ntwk.s[:, 2, 1], atol=1e-5)
    # Lossless 3-port unitarity check (|S11|^2 + |S21|^2 + |S31|^2 == 1)
    col0_power = np.abs(ntwk.s[:, 0, 0]) ** 2 + np.abs(ntwk.s[:, 1, 0]) ** 2 + np.abs(ntwk.s[:, 2, 0]) ** 2
    assert np.max(np.abs(col0_power - 1.0)) < 1e-3

    # Distinct center frequency guard
    bad = client.post(
        "/api/v1/export/diplexer-s3p",
        json={"ch1_center_freq_mhz": 2000.0, "ch2_center_freq_mhz": 2000.0},
    )
    assert bad.status_code == 422

    # Direct service invalid frequency guard (negative or non-increasing)
    with pytest.raises(ValueError):
        export_touchstone_s3p_string(
            np.array([-10.0, 100.0]),
            np.zeros(2, dtype=complex),
            np.zeros(2, dtype=complex),
            np.zeros(2, dtype=complex),
            np.zeros(2, dtype=complex),
            np.zeros(2, dtype=complex),
            np.zeros(2, dtype=complex),
        )
    with pytest.raises(ValueError):
        export_touchstone_s3p_string(
            np.array([2000.0, 1900.0, 2100.0]),
            np.zeros(3, dtype=complex),
            np.zeros(3, dtype=complex),
            np.zeros(3, dtype=complex),
            np.zeros(3, dtype=complex),
            np.zeros(3, dtype=complex),
            np.zeros(3, dtype=complex),
        )


def test_release_pack_chinese_filename_housing_material_and_stepped_lpf() -> None:
    mat = _synth_matrix(order=4, rl=20.0)
    # 1. CJK project_name + silver housing + open_channel + hollow_post + compact X-band cavity
    resp_cjk = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "同轴腔体滤波器_N4",
            "filter_kind": "coaxial_cavity",
            "spec": {
                "order": 4,
                "center_freq_mhz": 10000.0,
                "bandwidth_mhz": 400.0,
                "return_loss_db": 20.0,
                "topology": "inline",
            },
            "matrix": mat,
            "geometry_payload": {
                "filter_kind": "coaxial_cavity",
                "order": 4,
                "cavity_width_mm": 7.0,
                "cavity_height_mm": 6.5,
                "rod_diameter_mm": 2.2,
                "rod_lengths_mm": [4.9, 4.85, 4.85, 4.9],
                "channel_mode": "open_channel",
                "post_style": "hollow_post",
                "hollow_bore_diameter_mm": 1.2,
                "hollow_bore_depth_mm": 2.5,
                "housing_material": "silver",
                "resonator_material": "silver",
            },
            "response_mode": "zip",
        },
    )
    assert resp_cjk.status_code == 200, resp_cjk.text
    cd = resp_cjk.headers["content-disposition"]
    assert "filename*=UTF-8''" in cd
    zf, _ = _verify_zip_manifest(resp_cjk.content)
    bom_md = zf.read("04_BOM_CNC_CSV/coaxial_bom.md").decode("utf-8")
    assert "silver" in bom_md.lower() or "镀银" in bom_md

    # 2. microstrip_stepped_lpf generates real stepped impedance geometry (not uniform 1.1 mm default)
    resp_lpf = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "Stepped_LPF_N5",
            "filter_kind": "microstrip_stepped_lpf",
            "spec": {
                "order": 5,
                "filter_type": "lowpass",
                "center_freq_mhz": 2000.0,
                "bandwidth_mhz": 2000.0,
                "return_loss_db": 20.0,
            },
            "matrix": _synth_matrix(order=5, rl=20.0),
            "geometry_payload": {
                "filter_kind": "microstrip_stepped_lpf",
                "order": 5,
                "substrate_preset": "rogers_4350b",
                "substrate_er": 3.66,
                "substrate_height_mm": 0.508,
            },
            "response_mode": "zip",
        },
    )
    assert resp_lpf.status_code == 200, resp_lpf.text
    zf_lpf, _ = _verify_zip_manifest(resp_lpf.content)
    assert any(n.startswith("03_PCB_Gerber_Excellon/") for n in zf_lpf.namelist())
    s2p_txt = zf_lpf.read("05_Touchstone/Stepped_LPF_N5.s2p").decode("utf-8")
    assert "# MHz S" in s2p_txt


def test_revision_real_asm_schema_synth_fallback_and_clean_rollback(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pw, "get_projects_root", lambda: tmp_path.resolve())

    # Revision 1: synthesis-only (no ASM yet), 5 points
    synth_bundle = {
        "name": "RealSchema_Proj",
        "spec": {"name": "RealSchema_Proj", "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        "cavity_config": {"filterKind": "siw_cavity", "substrateEr": 2.2, "substrateHeightMm": 0.254},
        "cached_results": {
            "response": {
                "freq_mhz": [2300.0, 2360.0, 2400.0, 2440.0, 2500.0],
                "s11_db": [-3.0, -20.0, -24.0, -20.0, -3.0],
                "s21_db": [-18.0, -0.4, -0.3, -0.4, -18.0],
            }
        },
    }
    pw.save_managed_project("proj_real_schema", synth_bundle)
    assert client.post("/api/v1/projects/proj_real_schema/revisions", json={"revision_tag": "rev_synth"}).status_code == 200

    # Revision 2: real persisted ASM schema (`final_rl_db`, `final_il_db`, `s_params`) with 3 points
    asm_bundle = {
        "name": "RealSchema_Proj",
        "spec": {"name": "RealSchema_Proj", "order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        "cavity_config": {"filterKind": "siw_cavity", "substrateEr": 2.2, "substrateHeightMm": 0.254},
        "cached_results": {
            "response": synth_bundle["cached_results"]["response"],
            "em_space_mapping": {
                "converged": True,
                "final_rl_db": 22.8,
                "final_il_db": 0.55,
                "freq_mhz": [2350.0, 2400.0, 2450.0],
                "s_params": {
                    "freq_mhz": [2350.0, 2400.0, 2450.0],
                    "s11_db": [-22.8, -26.0, -22.8],
                    "s21_db": [-0.55, -0.48, -0.55],
                },
                "final_design": {"resonator_lengths_mm": [5.12, 5.18, 5.18, 5.12]},
            },
        },
    }
    pw.save_managed_project("proj_real_schema", asm_bundle)
    assert client.post("/api/v1/projects/proj_real_schema/revisions", json={"revision_tag": "rev_asm"}).status_code == 200

    rdiff = client.get(
        "/api/v1/projects/proj_real_schema/revisions/diff",
        params={"rev_a": "rev_synth", "rev_b": "rev_asm"},
    )
    assert rdiff.status_code == 200, rdiff.text
    diff = rdiff.json()["data"]
    assert diff["rev_a"]["final_rl_db"] == pytest.approx(20.0, abs=1e-3)
    assert diff["rev_b"]["final_rl_db"] == pytest.approx(22.8, abs=1e-3)
    assert diff["delta_rl_db"] == pytest.approx(2.8, abs=1e-3)
    # Curve lengths must stay consistent per revision (no grid mixing!)
    assert len(diff["rev_a"]["freq_mhz"]) == len(diff["rev_a"]["s11_db"]) == 5
    assert len(diff["rev_b"]["freq_mhz"]) == len(diff["rev_b"]["s11_db"]) == 3
    # Planar design must NOT be mislabeled as coaxial rod_L
    assert "res_L1" in diff["rev_b"]["geometry_vars_mm"]
    assert "rod_L1" not in diff["rev_b"]["geometry_vars_mm"]

    # Rollback to rev_synth -> project.json summary must also update (has_asm becomes False)
    rrb = client.post("/api/v1/projects/proj_real_schema/revisions/rev_synth/rollback")
    assert rrb.status_code == 200, rrb.text
    manifest_after = json.loads((tmp_path / "proj_real_schema" / "project.json").read_text(encoding="utf-8"))
    assert manifest_after["summary"]["has_asm"] is False
    assert manifest_after["project_id"] == "proj_real_schema"


def test_release_pack_open_loop_converged_and_coax_cross_pairs() -> None:
    from app.services.release_pack import _resolve_release_geometry_payload

    mat = _synth_matrix(order=4, rl=20.0)
    # 1. microstrip_open_loop converged strip_lengths_mm must NOT be overridden by analytical open_loop_side_mm
    ol_resolved = _resolve_release_geometry_payload(
        filter_kind="microstrip_open_loop",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 150.0},
        matrix=mat,
        geometry_payload={
            "converged_payload": {
                "filter_kind": "microstrip_open_loop",
                "order": 4,
                "strip_lengths_mm": [38.1, 38.4, 38.4, 38.1],
                "gaps_mm": [0.42, 0.58, 0.42],
                "cpw_gap_mm": 0.0,
            }
        },
    )
    assert "open_loop_side_mm" not in ol_resolved
    assert ol_resolved["strip_lengths_mm"] == [38.1, 38.4, 38.4, 38.1]

    # 2. Coaxial ASM cross_pairs/cross_dims_mm -> 0-based cross_iris
    cq_resolved = _resolve_release_geometry_payload(
        filter_kind="coaxial_cavity",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "topology": "cq"},
        matrix=mat,
        geometry_payload={
            "filter_kind": "coaxial_cavity",
            "order": 4,
            "cavity_width_mm": 22.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.0,
            "resonator_lengths_mm": [22.1, 22.0, 22.0, 22.1],
            "cross_pairs": [[1, 4]],
            "cross_dims_mm": [7.25],
        },
    )
    assert cq_resolved.get("cross_iris") == [[0, 3, 7.25]]
