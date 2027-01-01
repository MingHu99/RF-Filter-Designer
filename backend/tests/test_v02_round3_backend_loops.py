"""Regression tests for v0.2.0 Round 3 backend, solvers, persistence & reliability fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.analysis import compute_power_handling
from app.core.pcb_reliability import estimate_pcb_unloaded_q
from app.core.response import simulate_coupling_matrix
from app.core.sensitivity import compute_parametric_sweep, compute_sensitivity_tornado
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.routers.synth_response import _is_ws_origin_allowed
from app.services.project_workspace import (
    _resolve_project_dir,
    diff_project_revisions,
    list_project_revisions,
    load_managed_project,
    save_managed_project,
    snapshot_project_revision,
)
from app.services.touchstone import export_touchstone_s2p_string
from app.services.workspace_sync import _parse_s2p_summary, writeback_hfss_job_to_project
from bridge_em.opensource_runner import prune_opensource_jobs
from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script, build_waveguide_iris_model


def test_ws_tune_allows_windows_tauri_http_origin_and_env_cors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _is_ws_origin_allowed("http://tauri.localhost")
    assert _is_ws_origin_allowed("https://tauri.localhost")
    assert _is_ws_origin_allowed("tauri://localhost")
    assert _is_ws_origin_allowed("http://127.0.0.1:5173")
    assert not _is_ws_origin_allowed("https://evil.example")

    monkeypatch.setenv("RF_CORS_ORIGINS", "https://lab.internal:8443")
    assert _is_ws_origin_allowed("https://lab.internal:8443")

    client = TestClient(app)
    with client.websocket_connect("/ws/tune", headers={"origin": "http://tauri.localhost"}) as ws:
        ws.send_json({"type": "ping", "client_ts": 123})
        msg = ws.receive_json()
        assert msg["type"] == "pong"
        assert msg["client_ts"] == 123


def test_workspace_camel_case_planar_asm_writeback_corrupt_json_and_lpf_s2p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))
    cm = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    sim_lpf = simulate_coupling_matrix(cm, center_freq_mhz=1000.0, bandwidth_mhz=1000.0, filter_type="lowpass", num_points=201)
    s2p_lpf = export_touchstone_s2p_string(sim_lpf, name="lpf_test")

    # _parse_s2p_summary with is_lowpass=True evaluates [0.05*fc, 0.96*fc] instead of stopband [0.5*fc, 1.5*fc]
    _, rl_lpf, il_lpf = _parse_s2p_summary(s2p_lpf, center_freq_mhz=1000.0, bandwidth_mhz=1000.0, is_lowpass=True)
    assert rl_lpf is not None and rl_lpf >= 18.0
    assert il_lpf is not None and il_lpf <= 0.5

    # Writeback emits canonical camelCase PlanarAsmConvergedState readable by frontend projectValidation.ts & backend manifest/diff
    s2p_file = tmp_path / "siw_best.s2p"
    sim_bp = simulate_coupling_matrix(cm, center_freq_mhz=10000.0, bandwidth_mhz=500.0, num_points=101)
    s2p_file.write_text(export_touchstone_s2p_string(sim_bp, name="siw_best"), encoding="utf-8")

    wb = writeback_hfss_job_to_project(
        project_id="siw_round3_proj",
        job_state={
            "job_id": "pasm_r3_01",
            "filter_kind": "siw_cavity",
            "order": 3,
            "status": "converged",
            "converged": True,
            "target_rl_db": 20.0,
            "best_rl_db": 21.4,
            "best_il_db": 0.45,
            "best_s2p_path": str(s2p_file),
            "best_vars_mm": {"cav_w": 7.12},
            "best_payload": {
                "filter_kind": "siw_cavity",
                "order": 3,
                "substrate_er": 2.2,
                "substrate_height_mm": 0.254,
                "siw_cavity_shape": "rectangular",
                "siw_cavities": [[0.0, 0.0, 7.12, 7.12], [7.5, 0.0, 7.12, 7.12], [15.0, 0.0, 7.12, 7.12]],
                "siw_iris_apertures": [[1, 2, 3.1], [2, 3, 3.1]],
                "feed_width_mm": 0.78,
            },
        },
        center_freq_mhz=10000.0,
        bandwidth_mhz=500.0,
        target_matrix=cm.matrix.tolist(),
        topology="inline",
        revision_tag="rev_camel_01",
    )
    assert wb["ok"] is True
    loaded = load_managed_project("siw_round3_proj")
    pl_asm = loaded["cached_results"]["planar_asm_converged"]
    assert pl_asm["filterKind"] == "siw_cavity"
    assert pl_asm["order"] == 3
    assert pl_asm["bestRlDb"] == pytest.approx(21.4, abs=1e-3)
    assert pl_asm["bestVarsMm"] == {"cav_w": 7.12}
    assert wb["manifest"]["summary"]["asm_rl_db"] == pytest.approx(21.4, abs=1e-3)

    # Corrupt cache shards must recover from .bak (never silently load as {}) on load/save/revisions
    pdir = _resolve_project_dir("siw_round3_proj")
    save_managed_project("siw_round3_proj", loaded)  # create sibling .bak backups for shards
    (pdir / "data" / "reliability.json").write_text("{corrupt json", encoding="utf-8")
    (pdir / "data" / "synthesis.json").write_text("[]", encoding="utf-8")
    loaded_after = load_managed_project("siw_round3_proj")
    assert loaded_after["spec"]["order"] == 3
    assert loaded_after["cached_results"]["planar_asm_converged"]["filterKind"] == "siw_cavity"

    revs = list_project_revisions("siw_round3_proj")
    assert len(revs) == 1
    snapshot_project_revision("siw_round3_proj", "rev_camel_02", note="second")
    diff = diff_project_revisions("siw_round3_proj", "rev_camel_01", "rev_camel_02")
    assert diff["rev_a"]["final_rl_db"] == pytest.approx(21.4, abs=1e-2)

    # Overwriting a project whose project.json is corrupt recovers cleanly
    (pdir / "project.json").write_text("{broken", encoding="utf-8")
    mf2 = save_managed_project("siw_round3_proj", loaded_after)
    assert mf2["generation"] == 1


def test_reliability_schemas_sensitivity_spurious_pcb_and_multipactor() -> None:
    client = TestClient(app)
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix

    # 1. Negative tuning_screw_diameters_mm returns HTTP 422 (never 500 complex TypeError)
    r_neg = client.post(
        "/api/v1/analyze/cnc-tolerance",
        json={
            "matrix": cm.matrix.tolist(),
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "rod_lengths_mm": [20.0] * 4,
            "cavity_height_mm": 26.0,
            "tuning_screw_diameters_mm": [-3.0, 3.0, 3.0, 3.0],
            "tuning_screw_depths_mm": [1.5] * 4,
            "iris_widths_mm": [10.0, 8.5, 10.0],
        },
    )
    assert r_neg.status_code == 422

    # 2. Per-resonator array unloaded_q accepted by CNC tolerance & PCB reliability
    r_arr = client.post(
        "/api/v1/analyze/cnc-tolerance",
        json={
            "matrix": cm.matrix.tolist(),
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "rod_lengths_mm": [20.0] * 4,
            "cavity_height_mm": 26.0,
            "tuning_screw_diameters_mm": [3.0] * 4,
            "tuning_screw_depths_mm": [1.5] * 4,
            "iris_widths_mm": [10.0, 8.5, 10.0],
            "unloaded_q": [3000.0, 4500.0, 4500.0, 3000.0],
            "num_samples": 40,
        },
    )
    assert r_arr.status_code == 200 and r_arr.json()["ok"] is True

    # 3. Sensitivity: even steps do NOT label non-zero trace as nominal; port diagonal & inverted q_min rejected; lowpass preserves DC
    sw_even = compute_parametric_sweep(
        cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, sweep_mode="matrix_entry", row=1, col=1, num_steps=4, num_points=101
    )
    assert not any(t.is_nominal for t in sw_even.traces)
    with pytest.raises(ValueError, match="Port diagonal"):
        compute_parametric_sweep(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, sweep_mode="matrix_entry", row=0, col=0)
    with pytest.raises(ValueError, match="unloaded_q sweep bounds"):
        compute_parametric_sweep(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, sweep_mode="unloaded_q", q_min=4000.0, q_max=1000.0)
    cm_lp = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    tor_lp = compute_sensitivity_tornado(cm_lp, center_freq_mhz=1000.0, bandwidth_mhz=1000.0, freq_tol_mhz=10.0, filter_type="lowpass")
    assert tor_lp.items

    # 4. Wideband spurious: diplexer_manifold excludes severity="info" Ch2 RX band from first_spurious_mhz & mmWave floor < 4 mm
    sp_dpx = analyze_wideband_spurious(
        cm,
        order=4,
        filter_kind="diplexer_manifold",
        center_freq_mhz=1950.0,
        bandwidth_mhz=60.0,
        ch2_center_freq_mhz=2140.0,
        ch2_bandwidth_mhz=60.0,
        max_freq_mult=4.5,
    )
    assert sp_dpx.first_spurious_mhz is not None
    assert sp_dpx.first_spurious_mhz > 2500.0
    sp_mmw = analyze_wideband_spurious(
        cm,
        order=4,
        filter_kind="coaxial_cavity",
        center_freq_mhz=35000.0,
        bandwidth_mhz=1500.0,
        cavity_width_mm=2.2,
        cavity_height_mm=2.5,
        rod_length_mm=1.6,
        max_freq_mult=4.0,
    )
    box_modes = [m for m in sp_mmw.spurious_modes if "TE101" in m.mode_name]
    assert not box_modes or box_modes[0].freq_mhz > 85000.0

    # 5. VHF < 100 MHz PCB Q scales with real frequency instead of clamping to 100 MHz
    q_20 = estimate_pcb_unloaded_q(filter_kind="siw_cavity", center_freq_mhz=20.0, er=2.2, tan_d=0.0009, height_mm=0.508)
    q_100 = estimate_pcb_unloaded_q(filter_kind="siw_cavity", center_freq_mhz=100.0, er=2.2, tan_d=0.0009, height_mm=0.508)
    assert abs(q_20 - q_100) > 1.0

    # 6. Top-dielectric multipactor uses divided air-gap voltage (higher multipactor threshold than undivided V_open)
    pwr_no_td = compute_power_handling(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, resonator_gap_mm=2.0)
    pwr_td = compute_power_handling(
        cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, resonator_gap_mm=3.0, top_diel_thickness_mm=1.0, top_diel_er=9.8
    )
    assert pwr_td.estimated_multipactor_power_w > pwr_no_td.estimated_multipactor_power_w


def test_waveguide_folded_cutaway_lease_cleanup_and_opensource_stale_reap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Folded waveguide sets cutaway_hide=True on front wall (-Y) & native script cleans up .job_lease.json + com_lock
    wg_params = WaveguideIris3DParams(
        order=4,
        band_name="WR-90",
        a_mm=22.86,
        b_mm=10.16,
        cavity_lengths_mm=(16.0, 16.0, 16.0, 16.0),
        iris_widths_mm=(11.0, 8.0, 7.5, 8.0, 11.0),
        cross_iris=((0, 3, 4.2),),
    )
    mdl = build_waveguide_iris_model(wg_params)
    neg_y = next(p for p in mdl.parts if p.id == "wg_wall_neg_y")
    assert neg_y.cutaway_hide is True

    script = build_native_waveguide_hfss_script(
        wg_params,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        project_path="test.aedt",
        s2p_path="test.s2p",
        status_path="hfss_status.json",
        com_lock_path="com.lock",
    )
    assert "_release_job_lease()" in script
    assert "_acquire_com_lock()" in script
    assert "_release_com_lock(lock_held)" in script

    # Non-active crashed "running" openEMS job dir older than ttl is reaped by prune_opensource_jobs
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path))
    crashed_dir = tmp_path / "openems_crashed_old"
    crashed_dir.mkdir()
    (crashed_dir / "status.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    old_ts = 1_000_000.0
    os.utime(crashed_dir, (old_ts, old_ts))
    removed = prune_opensource_jobs(max_terminal=50, ttl_s=3600.0, now=old_ts + 7200.0)
    assert "openems_crashed_old" in removed
    assert not crashed_dir.exists()
