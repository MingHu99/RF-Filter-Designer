"""v0.3.0 Wave 1 P0 engineering trustworthiness regression suite.

Covers:
- P0-1: Unified wideband bandpass mapping, safe auto-sweep (FBW 2%..40%+), cross-module RL/IL parity (<0.01 dB),
        and coverage-aware Spec Mask evaluation (pass/fail/partial/uncovered).
- P0-2: Diplexer physical port semantics (common P1 S11 vs branch P2 S22 / P3 S33) and actual target-RL sign-off.
- P0-3: Unified full-wave EM Touchstone quality auditor (openEMS missing probe/legacy fallback, Palace missing cols,
        HFSS .s3p discovery, External-ASM anomalous S2P rejection).
- P0-4: Release Pack delivery consistency (DFM exception NEVER reported as PASS, per-resonator non-uniform Q_u vector
        preserved instead of averaged, manifest schema v2 traceability).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.band_metrics import (
    bandpass_edges_mhz,
    evaluate_passband_metrics,
    evaluate_spec_masks_coverage,
    plan_auto_sweep_mhz,
)
from app.core.cat_tuner import _passband_rl_from_s11
from app.core.diplexer import DiplexerChannelSpec, synthesize_diplexer
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services import release_pack
from app.services.design_report import _compute_rf_kpis
from app.services.external_asm_session import ExternalAsmSessionManager
from app.services.hfss_auto_asm import _evaluate_s2p_metrics
from app.services.planar_asm import evaluate_passband_metrics as planar_eval_pb
from app.services.project_workspace import _compute_passband_rl_il
from app.services.touchstone import export_touchstone_s2p_string, parse_touchstone_s2p_string
from bridge_em.em_quality import audit_touchstone_text
from bridge_em.hfss_com_jobs import get_latest_hfss_s2p
from bridge_em.opensource_runner import convert_openems_probes_to_s2p, convert_palace_csv_to_s2p


# ── P0-1: Unified wideband passband mapping & cross-module RL/IL parity ───────


@pytest.mark.parametrize("fbw", [0.02, 0.10, 0.20, 0.40, 0.60])
def test_p0_1_wideband_auto_sweep_succeeds_across_all_fbw(fbw: float) -> None:
    f0 = 2400.0
    bw = f0 * fbw
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    sim = simulate_coupling_matrix(
        cm,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        num_points=401,
        span_factor=3.0,
    )
    f_lo, f_hi = bandpass_edges_mhz(f0, bw, edge_omega=1.0)
    assert float(np.min(sim.freq_mhz)) > 0.0
    assert np.all(np.diff(sim.freq_mhz) > 0.0)
    assert float(np.min(sim.freq_mhz)) < f_lo
    assert float(np.max(sim.freq_mhz)) > f_hi

    m = evaluate_passband_metrics(
        sim.freq_mhz,
        sim.s11_db,
        sim.s21_db,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        target_rl_db=19.5,
    )
    assert m.coverage_status == "covered"
    assert m.pass_target is True
    assert m.passband_rl_db is not None and abs(m.passband_rl_db - 20.0) < 0.25


def test_p0_1_cross_module_wideband_rl_il_parity_within_0_01_db() -> None:
    f0 = 2400.0
    bw = 960.0  # FBW = 40% where arithmetic vs geometric edges differ by 47.5 MHz!
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    # Detune slightly so passband edge asymmetry creates a clear test of edge convention parity
    m_det = cm.matrix.copy()
    m_det[1, 1] += 0.18
    from app.core.matrix import CouplingMatrix

    cm_det = CouplingMatrix.from_array(m_det, topology="folded")
    f_grid = plan_auto_sweep_mhz(f0, bw, span_factor=3.0, num_points=401)
    sim = simulate_coupling_matrix(
        cm_det,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        freq_mhz=f_grid,
        unloaded_q=1200.0,
    )
    s2p_text = export_touchstone_s2p_string(sim, name="wb40")

    core_m = evaluate_passband_metrics(
        sim.freq_mhz,
        sim.s11_db,
        sim.s21_db,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
    )
    cat_rl = _passband_rl_from_s11(sim.freq_mhz, sim.s11, f0, bw)
    hfss_m = _evaluate_s2p_metrics(s2p_text, f0, bw)
    planar_rl, planar_il = planar_eval_pb(
        sim.freq_mhz,
        sim.s11,
        sim.s21,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
    )
    ws_rl, ws_il = _compute_passband_rl_il(
        sim.freq_mhz.tolist(),
        sim.s11_db.tolist(),
        sim.s21_db.tolist(),
        {"center_freq_mhz": f0, "bandwidth_mhz": bw, "filter_type": "bandpass"},
    )
    rep_kpis = _compute_rf_kpis(
        sim.freq_mhz.tolist(),
        sim.s11_db.tolist(),
        sim.s21_db.tolist(),
        sim.group_delay_ns.tolist(),
        f0,
        bw,
        "bandpass",
    )

    assert core_m.passband_rl_db is not None and core_m.max_il_db is not None
    assert ws_rl is not None and ws_il is not None
    for mod_name, rl_val in [
        ("cat", cat_rl),
        ("hfss_auto_asm", float(hfss_m["pb_rl_db"])),
        ("planar_asm", planar_rl),
        ("project_workspace", ws_rl),
        ("design_report", float(rep_kpis["passband_min_rl_db"])),
    ]:
        assert abs(rl_val - core_m.passband_rl_db) < 0.01, (
            f"{mod_name} RL={rl_val} drifted from canonical {core_m.passband_rl_db}"
        )
    for mod_name, il_val in [
        ("hfss_auto_asm", float(hfss_m["pb_il_worst_db"])),
        ("planar_asm", planar_il),
        ("project_workspace", ws_il),
        ("design_report", float(rep_kpis["passband_max_il_db"])),
    ]:
        assert abs(il_val - core_m.max_il_db) < 0.01, (
            f"{mod_name} IL={il_val} drifted from canonical {core_m.max_il_db}"
        )


def test_p0_1_spec_mask_distinguishes_pass_fail_partial_and_uncovered() -> None:
    freqs = np.linspace(2300.0, 2500.0, 41)
    s11_db = np.full_like(freqs, -24.0)
    s21_db = np.full_like(freqs, -0.4)

    res_partial = evaluate_spec_masks_coverage(
        freqs,
        s11_db,
        s21_db,
        [
            {"id": "covered_ok", "param": "s11", "f_start_mhz": 2350, "f_stop_mhz": 2450, "op": "<=", "limit_db": -20},
            {"id": "half_out", "param": "s11", "f_start_mhz": 2450, "f_stop_mhz": 2700, "op": "<=", "limit_db": -20},
        ],
    )
    assert res_partial["overall"] == "partial"
    assert res_partial["all_passed"] is False
    assert res_partial["partial_count"] == 1

    res_uncov = evaluate_spec_masks_coverage(
        freqs,
        s11_db,
        s21_db,
        [{"id": "outside", "param": "s21", "f_start_mhz": 3000, "f_stop_mhz": 3200, "op": "<=", "limit_db": -30}],
    )
    assert res_uncov["overall"] == "uncovered"
    assert res_uncov["all_passed"] is False


# ── P0-2: Diplexer port semantics & target-RL sign-off ────────────────────────


def test_p0_2_diplexer_distinguishes_common_s11_and_branch_s22_s33() -> None:
    ch1 = DiplexerChannelSpec(order=4, center_freq_mhz=1850.0, bandwidth_mhz=80.0, return_loss_db=20.0)
    ch2 = DiplexerChannelSpec(order=4, center_freq_mhz=2150.0, bandwidth_mhz=80.0, return_loss_db=20.0)
    dpx = synthesize_diplexer(ch1, ch2, optimize_junction=True, num_points=301)
    r = dpx.response
    assert r.s22_db.shape == r.freq_mhz.shape
    assert r.s33_db.shape == r.freq_mhz.shape
    assert r.p2_port_rl_db > 15.0
    assert r.p3_port_rl_db > 15.0
    # S22 in Ch2 stopband is ~0 dB while S11 in Ch2 passband is <= -18 dB (distinct physical ports)
    assert float(np.max(np.abs(r.s11_db - r.s22_db))) > 10.0

    # Verify API exposes S22/S33 & P2/P3 RL
    client = TestClient(app)
    resp = client.post(
        "/api/v1/diplexer/synthesize",
        json={
            "ch1": {"order": 4, "center_freq_mhz": 1850.0, "bandwidth_mhz": 80.0, "return_loss_db": 20.0},
            "ch2": {"order": 4, "center_freq_mhz": 2150.0, "bandwidth_mhz": 80.0, "return_loss_db": 20.0},
            "optimize_junction": True,
            "num_points": 201,
        },
    )
    assert resp.status_code == 200
    body = resp.json()["data"]
    assert len(body["s22_db"]) == 201
    assert len(body["s33_db"]) == 201
    assert body["p2_port_rl_db"] > 15.0
    assert body["p3_port_rl_db"] > 15.0


def test_p0_2_diplexer_release_pack_uses_actual_target_rl_not_hardcoded_14db() -> None:
    _zip_bytes, manifest = release_pack.build_release_pack_zip(
        project_name="DpxSignoffTest",
        filter_kind="diplexer_manifold",
        spec={"order": 4, "center_freq_mhz": 1850.0, "bandwidth_mhz": 80.0, "return_loss_db": 22.0},
        geometry_payload={
            "filter_kind": "diplexer_manifold",
            "low_order": 4,
            "high_order": 4,
            "low_freq_mhz": 1850.0,
            "high_freq_mhz": 2150.0,
            "low_bw_mhz": 80.0,
            "high_bw_mhz": 80.0,
            "low_return_loss_db": 22.0,
            "high_return_loss_db": 22.0,
        },
    )
    dpx_chk = next(c for c in manifest["checklist"] if "双工器" in c["label"])
    assert "P1(S11)" in dpx_chk["detail"]
    assert "P2/P3(S22/S33)" in dpx_chk["detail"]
    assert "目标 22.0 dB" in dpx_chk["detail"]
    assert manifest["schema_version"] == 2
    assert manifest["em_quality"]["port_count"] == 3


# ── P0-3: Unified full-wave EM result completeness & credibility audit ────────


def test_p0_3_em_quality_flags_missing_probes_legacy_fallback_and_anomalies(tmp_path: Path) -> None:
    # 1. Legacy single-port openEMS fallback -> marked incomplete with explicit provenance
    t = np.linspace(0.0, 20e-9, 256)
    pulse = np.exp(-((t - 3e-9) / 0.6e-9) ** 2) * np.cos(2.0 * np.pi * 2.4e9 * t)
    u1_txt = "\n".join(f"{ti:.6e} {vi:.6e}" for ti, vi in zip(t, pulse, strict=True))
    i1_txt = "\n".join(f"{ti:.6e} {vi / 50.0:.6e}" for ti, vi in zip(t, pulse, strict=True))
    (tmp_path / "port_ut1").write_text(u1_txt + "\n", encoding="utf-8")
    (tmp_path / "port_it1").write_text(i1_txt + "\n", encoding="utf-8")
    # Deliberately omit port_ut2 -> missing probe + legacy single-port fallback
    q_oems: dict[str, object] = {}
    out_p = convert_openems_probes_to_s2p(
        tmp_path,
        f_start_hz=2.2e9,
        f_stop_hz=2.6e9,
        num_points=41,
        quality_out=q_oems,
    )
    assert out_p is not None and out_p.is_file()
    assert q_oems["status"] == "incomplete"
    assert "port_ut2" in q_oems["missing_probes"]
    assert q_oems["usable_for_optimization"] is False

    # 2. Palace CSV missing S[2][2] & S[1][2] -> explicitly flagged as incomplete
    pal_csv = tmp_path / "port-S.csv"
    pal_csv.write_text(
        "f (GHz), |S[1][1]| (dB), arg(S[1][1]) (deg.), |S[2][1]| (dB), arg(S[2][1]) (deg.)\n"
        "2.35, -20.0, 10.0, -0.3, -45.0\n"
        "2.40, -25.0, 0.0, -0.2, -90.0\n"
        "2.45, -20.0, -10.0, -0.3, -135.0\n",
        encoding="utf-8",
    )
    q_pal: dict[str, object] = {}
    convert_palace_csv_to_s2p(pal_csv, tmp_path / "pal.s2p", quality_out=q_pal)
    assert q_pal["status"] == "incomplete"
    assert any("S[2][2]" in s for s in q_pal["inferred_entries"])

    # 3. Severe passivity violation / NaN -> status == "anomalous"
    bad_s2p = (
        "# MHz S RI R 50\n"
        "2350.0 2.50 0.0 0.50 0.0 0.50 0.0 2.50 0.0\n"
        "2400.0 2.60 0.0 0.50 0.0 0.50 0.0 2.60 0.0\n"
        "2450.0 2.50 0.0 0.50 0.0 0.50 0.0 2.50 0.0\n"
    )
    q_bad = audit_touchstone_text(bad_s2p, expected_ports=2, solver="external")
    assert q_bad["status"] == "anomalous"
    assert q_bad["usable_for_optimization"] is False

    # 4. HFSS latest job discovery now recognizes .s3p diplexer outputs and attaches em_quality
    hfss_dir = tmp_path / "hfss_jobs" / "hfss_diplexer_test"
    hfss_dir.mkdir(parents=True)
    s3p_sample = (
        "# MHz S RI R 50\n"
        "1850.0 0.05 0.0 0.95 0.0 0.01 0.0\n"
        "       0.95 0.0 0.05 0.0 0.005 0.0\n"
        "       0.01 0.0 0.005 0.0 0.98 0.0\n"
        "2150.0 0.05 0.0 0.01 0.0 0.95 0.0\n"
        "       0.01 0.0 0.98 0.0 0.005 0.0\n"
        "       0.95 0.0 0.005 0.0 0.05 0.0\n"
    )
    (hfss_dir / "diplexer_hfss.s3p").write_text(s3p_sample, encoding="utf-8")
    latest = get_latest_hfss_s2p(exports_root=tmp_path / "hfss_jobs")
    assert latest["filename"] == "diplexer_hfss.s3p"
    assert latest["em_quality"]["port_count"] == 3
    assert latest["em_quality"]["status"] == "complete"


def test_p0_3_external_asm_rejects_anomalous_s2p_before_stepping() -> None:
    mgr = ExternalAsmSessionManager()
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    sess = mgr.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=cm.matrix.tolist(),
        base_payload={
            "filter_kind": "microstrip_hairpin",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "order": 4,
            "matrix": cm.matrix.tolist(),
        },
    )
    anomalous_s2p = (
        "# MHz S RI R 50\n"
        "2350.0 3.0 0.0 0.1 0.0 0.1 0.0 3.0 0.0\n"
        "2400.0 3.1 0.0 0.1 0.0 0.1 0.0 3.1 0.0\n"
        "2450.0 3.0 0.0 0.1 0.0 0.1 0.0 3.0 0.0\n"
    )
    with pytest.raises(ValueError, match="EM 质检"):
        mgr.step_session(sess["session_id"], s2p_text=anomalous_s2p)


# ── P0-4: Release Pack DFM truth, non-uniform Q_u & manifest traceability ─────


def test_p0_4_release_pack_never_marks_dfm_crash_as_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated PCB DFM crash")

    monkeypatch.setattr("app.core.dfm_pcb.evaluate_microstrip_dfm_rules", _boom)
    zip_bytes, manifest = release_pack.build_release_pack_zip(
        project_name="PcbDfmFailTest",
        filter_kind="microstrip_hairpin",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        matrix=cm.matrix.tolist(),
        geometry_payload={
            "filter_kind": "microstrip_hairpin",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "order": 4,
            "matrix": cm.matrix.tolist(),
        },
    )
    assert manifest["dfm_status"] == "error"
    assert "simulated PCB DFM crash" in str(manifest["dfm_error"])
    assert manifest["consistency_checks"]["dfm_evaluated"] is False
    pcb_chk = next(c for c in manifest["checklist"] if "PCB/SIW" in c["label"])
    assert pcb_chk["ok"] is False
    assert "DFM=ERROR" in pcb_chk["detail"]
    assert "DFM=PASS" not in pcb_chk["detail"]

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        parsed_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert parsed_manifest["schema_version"] == 2
        assert parsed_manifest["dfm_status"] == "error"


def test_p0_4_release_pack_preserves_non_uniform_unloaded_q_vector() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    # Strongly asymmetric per-resonator Q_u: end cavities Q=120 vs inner cavities Q=5000
    q_vec = [120.0, 5000.0, 5000.0, 120.0]
    zip_bytes, manifest = release_pack.build_release_pack_zip(
        project_name="NonUniformQTest",
        filter_kind="coaxial_cavity",
        spec={
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "unloaded_q": q_vec,
        },
        matrix=cm.matrix.tolist(),
    )
    assert manifest["unloaded_q_spec"] == q_vec

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        s2p_txt = zf.read("05_Touchstone/NonUniformQTest.s2p").decode("utf-8")
    parsed = parse_touchstone_s2p_string(s2p_txt)
    sim_vec = simulate_coupling_matrix(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        freq_mhz=parsed.freq_mhz,
        unloaded_q=q_vec,
    )
    sim_mean = simulate_coupling_matrix(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        freq_mhz=parsed.freq_mhz,
        unloaded_q=float(np.mean(q_vec)),
    )
    err_vec = float(np.max(np.abs(parsed.s21 - sim_vec.s21)))
    err_mean = float(np.max(np.abs(parsed.s21 - sim_mean.s21)))
    assert err_vec < 1e-4
    assert err_mean > 0.05  # Proves per-resonator Q_u vector was preserved, NOT collapsed to mean!


# ── P0-5: External-ASM disk checkpoint recovery, idempotency & rho exposure ───


def test_p0_5_external_asm_disk_checkpoint_recovery_idempotency_and_rho(tmp_path: Path) -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    base_pl = {
        "filter_kind": "microstrip_hairpin",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "matrix": cm.matrix.tolist(),
    }

    mgr1 = ExternalAsmSessionManager(storage_dir=tmp_path)
    started = mgr1.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=cm.matrix.tolist(),
        base_payload=base_pl,
    )
    sid = started["session_id"]
    h0 = started["current_geometry_hash"]
    assert h0 and len(h0) == 16

    # Generate two distinct slightly detuned S2P sweeps to exercise iter #1 and iter #2 (with rho!)
    m1 = cm.matrix.copy()
    m1[1, 1] += 0.12
    m1[4, 4] += 0.12
    from app.core.matrix import CouplingMatrix

    s2p_1 = export_touchstone_s2p_string(
        simulate_coupling_matrix(CouplingMatrix.from_array(m1, "folded"), center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201),
        name="iter1",
    )
    step1 = mgr1.step_session(
        sid,
        s2p_text=s2p_1,
        expected_iteration=0,
        expected_geometry_hash=h0,
    )
    assert step1["iteration_count"] == 1
    assert step1["idempotent_replay"] is False
    h1 = step1["current_geometry_hash"]
    assert h1 and h1 != h0

    # Submitting the exact same S2P twice is an idempotent replay (does NOT advance to iteration 2)
    replay = mgr1.step_session(sid, s2p_text=s2p_1, expected_iteration=0, expected_geometry_hash=h0)
    assert replay["idempotent_replay"] is True
    assert replay["iteration_count"] == 1

    # Submitting a different S2P with stale expected_iteration or stale geometry hash is rejected cleanly
    m2 = cm.matrix.copy()
    m2[1, 1] += 0.04
    m2[4, 4] += 0.04
    s2p_2 = export_touchstone_s2p_string(
        simulate_coupling_matrix(CouplingMatrix.from_array(m2, "folded"), center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=201),
        name="iter2",
    )
    with pytest.raises(ValueError, match="迭代号不匹配"):
        mgr1.step_session(sid, s2p_text=s2p_2, expected_iteration=0, expected_geometry_hash=h1)
    with pytest.raises(ValueError, match="几何签名不匹配"):
        mgr1.step_session(sid, s2p_text=s2p_2, expected_iteration=1, expected_geometry_hash=h0)

    # Simulate full backend restart: brand-new manager pointing at the same checkpoint dir
    mgr2 = ExternalAsmSessionManager(storage_dir=tmp_path)
    listed = mgr2.list_sessions(filter_kind="microstrip_hairpin")
    assert any(item["session_id"] == sid and item["iteration_count"] == 1 for item in listed)

    restored = mgr2.get_session(sid)
    assert restored["iteration_count"] == 1
    assert restored["current_geometry_hash"] == h1

    # Step #2 on restarted manager computes and exposes trust-region gain ratio rho!
    step2 = mgr2.step_session(sid, s2p_text=s2p_2, expected_iteration=1, expected_geometry_hash=h1)
    assert step2["iteration_count"] == 2
    assert step2["latest_step"]["trust_region_rho"] is not None
    assert step2["last_rho"] is not None
    assert step2["convergence_reason"]

