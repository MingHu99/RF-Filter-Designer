"""P1 regression tests: Auto-ASM coarse-to-fine speed schedule + LPF convergence bookkeeping.

Covers:
  1. LPF final-iteration RL target promotion & convergence (bookkeeping bug from real HFSS audit).
  2. LPF always uses Interpolating sweep (never Fast) and fine-verifies coarse hits.
  3. Bandpass coarse Fast/0.04/6-pass centering -> Interpolating fine verification before convergence.
  4. Coarse optimistic hit that fails fine verification does not declare premature convergence.
  5. Fidelity transitions skip cross-fidelity Broyden secant updates.
  6. HFSS script builders emit valid AEDT 2026.1 Fast sweep args (no InterpMaxSolns) and safe pass floors.
"""

from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.core.matrix import CouplingMatrix
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.services.planar_asm import (
    LPF_CONVERGED_RESIDUAL_MAX,
    PlanarAutoAsmManager,
    _fidelity_changed,
    _is_coarse_evaluation,
    _is_lpf_candidate_better,
    _is_lpf_converged,
    _select_planar_fidelity_profile,
)
from app.services.touchstone import export_raw_s2p_string
from bridge_em.hfss_planar_siw import _extract_planar_spec, build_native_planar_or_siw_hfss_script
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script


def _extract_planar_cfg(script_text: str) -> dict[str, Any]:
    match = re.search(r'CFG = json\.loads\("""(.*?)"""\)', script_text, flags=re.DOTALL)
    assert match is not None, "Embedded CFG JSON block not found in planar HFSS script"
    return json.loads(match.group(1).replace("\\\\", "\\"))


def _lpf_s2p_text(rl_db: float, f3db_mhz: float) -> str:
    """Synthetic lowpass S2P with exact in-band RL and a steep -3 dB cutoff at f3db_mhz."""
    freqs = np.linspace(100.0, 5000.0, 491)  # 10 MHz grid, includes 1000/2000/etc.
    s21_db = np.full_like(freqs, -0.05)
    idx3 = int(np.argmin(np.abs(freqs - f3db_mhz)))
    s21_db[idx3:] = -3.05 - 0.12 * (freqs[idx3:] - float(freqs[idx3]))
    s21_mag = 10.0 ** (s21_db / 20.0)
    s11_mag = 10.0 ** (-float(rl_db) / 20.0)
    s11 = s11_mag * np.exp(-1j * 0.02 * freqs)
    s21 = s21_mag * np.exp(-1j * 0.05 * freqs)
    return export_raw_s2p_string(freqs, s11, s21, s22=s11.copy(), s12=s21.copy())


def _make_lpf_payload_and_matrix() -> tuple[dict[str, Any], np.ndarray]:
    cm = synthesize_coupling_matrix(order=5, return_loss_db=20.0, topology="inline").matrix
    pl = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_spiral_lc",
        center_freq_mhz=2000.0,
        bandwidth_mhz=2000.0,
        substrate_preset="rogers_4350b",
    )
    d = pl.to_dict()
    sub = d["substrate"]
    payload = {
        "filter_kind": "microstrip_spiral_lc",
        "order": d["order"],
        "center_freq_mhz": 2000.0,
        "bandwidth_mhz": 2000.0,
        "substrate_preset": sub["preset_id"],
        "substrate_er": sub["er"],
        "substrate_tan_d": sub["tan_d"],
        "substrate_height_mm": sub["height_mm"],
        "copper_thickness_mm": sub["copper_thickness_mm"],
        "roughness_rq_um": sub["roughness_rq_um"],
        "z0_ohm": d["z0_ohm"],
        "feed_width_mm": d["feed_width_mm"],
        "feed_length_mm": d["feed_length_mm"],
        "strip_lengths_mm": [float(s["length_mm"]) for s in d["stages"]],
        "strip_widths_mm": [float(s["width_mm"]) for s in d["stages"]],
        "gaps_mm": [],
        "spiral_shape": "t_stub",
        "stages": d["stages"],
    }
    return payload, cm.matrix


def _make_hairpin_payload_and_matrix() -> tuple[dict[str, Any], np.ndarray]:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    pl = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
    )
    d = pl.to_dict()
    sub = d["substrate"]
    payload = {
        "filter_kind": "microstrip_hairpin",
        "order": d["order"],
        "substrate_preset": sub["preset_id"],
        "substrate_er": sub["er"],
        "substrate_tan_d": sub["tan_d"],
        "substrate_height_mm": sub["height_mm"],
        "copper_thickness_mm": sub["copper_thickness_mm"],
        "roughness_rq_um": sub["roughness_rq_um"],
        "z0_ohm": d["z0_ohm"],
        "feed_width_mm": d["feed_width_mm"],
        "feed_length_mm": d["feed_length_mm"],
        "strip_widths_mm": [d["resonator_width_mm"]] * len(d["resonator_lengths_mm"]),
        "strip_lengths_mm": list(d["resonator_lengths_mm"]),
        "gaps_mm": list(d["coupling_gaps_mm"]),
        "tap_offset_mm": d["tap_offset_mm"],
        "miter_cut_mm": d["miter_cut_mm"],
    }
    return payload, cm.matrix


def _wait_terminal(mgr: PlanarAutoAsmManager, job_id: str, timeout_s: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    st = mgr.get_job(job_id)
    while st["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.02)
        st = mgr.get_job(job_id)
    return st


class _LpfScriptedWorker:
    """Mock worker returning a scripted (RL, f3dB) response and recording HFSS script fidelity."""

    def __init__(
        self,
        responses: list[tuple[float, float]],
        records: list[dict[str, Any]],
    ) -> None:
        self.responses = list(responses)
        self.records = records
        self.call_idx = 0
        self.current_cfg: dict[str, Any] = {}
        self.current_text = ""

    def start(self) -> dict[str, Any]:
        return {"ok": True}

    def _load_script(self, build_script_path: str) -> None:
        self.current_text = Path(build_script_path).read_text(encoding="utf-8")
        self.current_cfg = _extract_planar_cfg(self.current_text)

    def init_project(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load_script(build_script_path)
        return {"ok": True}

    def rebuild_stage(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load_script(build_script_path)
        return {"ok": True}

    def solve(self, *, s2p_out: str, **_kwargs: Any) -> dict[str, Any]:
        idx = self.call_idx
        rl_db, f3db_mhz = self.responses[min(idx, len(self.responses) - 1)]
        self.call_idx += 1
        s2p_text = _lpf_s2p_text(rl_db, f3db_mhz)
        Path(s2p_out).write_text(s2p_text, encoding="utf-8")
        self.records.append(
            {
                "solve_idx": idx,
                "sweep_type": self.current_cfg.get("sweep_type"),
                "max_delta_s": float(self.current_cfg.get("max_delta_s", -1.0)),
                "max_passes": int(self.current_cfg.get("max_passes", -1)),
                "script_text": self.current_text,
                "s2p_text": s2p_text,
            }
        )
        return {"ok": True}

    def prune_non_nominal(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None


class _BandpassDetuneWorker:
    """Mock bandpass worker: response RL controlled by per-call coupling-matrix diagonal detune."""

    def __init__(
        self,
        cm_matrix: np.ndarray,
        detunes: list[float],
        records: list[dict[str, Any]],
        *,
        f0_mhz: float = 5200.0,
        bw_mhz: float = 400.0,
    ) -> None:
        self.cm_matrix = np.asarray(cm_matrix, dtype=np.float64)
        self.detunes = list(detunes)
        self.records = records
        self.f0_mhz = f0_mhz
        self.bw_mhz = bw_mhz
        self.call_idx = 0
        self.current_cfg: dict[str, Any] = {}
        self.current_text = ""

    def start(self) -> dict[str, Any]:
        return {"ok": True}

    def _load_script(self, build_script_path: str) -> None:
        self.current_text = Path(build_script_path).read_text(encoding="utf-8")
        self.current_cfg = _extract_planar_cfg(self.current_text)

    def init_project(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load_script(build_script_path)
        return {"ok": True}

    def rebuild_stage(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load_script(build_script_path)
        return {"ok": True}

    def solve(self, *, s2p_out: str, **_kwargs: Any) -> dict[str, Any]:
        idx = self.call_idx
        detune = float(self.detunes[min(idx, len(self.detunes) - 1)])
        self.call_idx += 1
        m = self.cm_matrix.copy()
        n = m.shape[0] - 2
        for k in range(1, n + 1):
            m[k, k] += detune
        sim = simulate_coupling_matrix(
            CouplingMatrix.from_array(m, "inline"),
            center_freq_mhz=self.f0_mhz,
            bandwidth_mhz=self.bw_mhz,
            num_points=201,
            span_factor=2.5,
            unloaded_q=800.0,
        )
        s2p_text = export_raw_s2p_string(
            sim.freq_mhz, sim.s11, sim.s21, sim.s22, s12=sim.s12
        )
        Path(s2p_out).write_text(s2p_text, encoding="utf-8")
        self.records.append(
            {
                "solve_idx": idx,
                "detune": detune,
                "sweep_type": self.current_cfg.get("sweep_type"),
                "max_delta_s": float(self.current_cfg.get("max_delta_s", -1.0)),
                "max_passes": int(self.current_cfg.get("max_passes", -1)),
                "script_text": self.current_text,
                "s2p_text": s2p_text,
            }
        )
        return {"ok": True}

    def prune_non_nominal(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Pure helper semantics
# ---------------------------------------------------------------------------


def test_lpf_convergence_and_promotion_helpers() -> None:
    assert _is_lpf_converged(15.0, 0.25, 15.0) is True
    assert _is_lpf_converged(15.008, 0.126, 15.0) is True  # old 0.12 threshold wrongly rejected this
    assert _is_lpf_converged(15.0, LPF_CONVERGED_RESIDUAL_MAX + 0.01, 15.0) is False
    assert _is_lpf_converged(14.99, 0.05, 15.0) is False

    # A converged candidate ALWAYS beats a non-converged one, even with larger residual.
    assert _is_lpf_candidate_better(15.008, 0.24, 14.8, 0.05, 15.0) is True
    assert _is_lpf_candidate_better(14.8, 0.05, 15.008, 0.24, 15.0) is False
    # Both converged: smaller residual wins, tie -> higher RL.
    assert _is_lpf_candidate_better(15.2, 0.20, 15.05, 0.10, 15.0) is False
    assert _is_lpf_candidate_better(15.05, 0.10, 15.2, 0.20, 15.0) is True
    assert _is_lpf_candidate_better(15.5, 0.10, 15.2, 0.10, 15.0) is True
    # Neither converged: special promotion when RL>=target beats sub-target best with residual <= 0.35.
    assert _is_lpf_candidate_better(15.2, 0.34, 14.8, 0.10, 15.0) is True
    assert _is_lpf_candidate_better(15.2, 0.36, 14.8, 0.10, 15.0) is False
    # Neither converged, same RL regime: smaller residual wins, tie -> higher RL.
    assert _is_lpf_candidate_better(12.0, 0.20, 12.0, 0.30, 15.0) is True
    assert _is_lpf_candidate_better(12.5, 0.20, 12.0, 0.20, 15.0) is True


def test_fidelity_schedule_bands_lpf_and_transition_helper() -> None:
    coarse = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=5.0, target_rl_db=20.0, iteration=1, max_iterations=8
    )
    assert (coarse.tier, coarse.max_delta_s, coarse.max_passes, coarse.sweep_type) == (
        "coarse",
        0.025,
        10,
        "Fast",
    )
    assert coarse.is_coarse is True

    ms_coarse = _select_planar_fidelity_profile(
        is_lpf=False,
        rl_db=5.0,
        target_rl_db=20.0,
        iteration=1,
        max_iterations=8,
        filter_kind="microstrip_hairpin",
    )
    assert (ms_coarse.tier, ms_coarse.max_delta_s, ms_coarse.max_passes, ms_coarse.sweep_type) == (
        "coarse",
        0.02,
        12,
        "Fast",
    )
    assert ms_coarse.is_coarse is True

    medium = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=14.0, target_rl_db=20.0, iteration=1, max_iterations=8
    )
    assert (medium.tier, medium.max_delta_s, medium.max_passes, medium.sweep_type) == (
        "medium",
        0.02,
        12,
        "Interpolating",
    )
    assert medium.is_coarse is False

    fine = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=18.5, target_rl_db=20.0, iteration=1, max_iterations=8
    )
    assert (fine.tier, fine.max_delta_s, fine.max_passes, fine.sweep_type) == (
        "fine",
        0.01,
        14,
        "Interpolating",
    )
    stage2 = _select_planar_fidelity_profile(
        is_lpf=False,
        rl_db=5.0,
        target_rl_db=20.0,
        iteration=1,
        max_iterations=8,
        in_stage2=True,
    )
    assert (stage2.tier, stage2.max_delta_s, stage2.max_passes, stage2.sweep_type) == (
        "fine",
        0.01,
        16,
        "Interpolating",
    )
    # Pass-0 (rl_db=None) is coarse when budget allows; final two iterations are always fine.
    p0 = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=None, target_rl_db=20.0, iteration=0, max_iterations=8
    )
    assert (p0.max_delta_s, p0.max_passes, p0.sweep_type) == (0.025, 10, "Fast")
    p0_one_iter = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=None, target_rl_db=20.0, iteration=0, max_iterations=1
    )
    assert (p0_one_iter.tier, p0_one_iter.max_delta_s, p0_one_iter.sweep_type) == (
        "fine",
        0.01,
        "Interpolating",
    )
    final_window = _select_planar_fidelity_profile(
        is_lpf=False, rl_db=5.0, target_rl_db=20.0, iteration=7, max_iterations=8
    )
    assert (final_window.tier, final_window.max_delta_s, final_window.max_passes) == ("fine", 0.01, 14)

    # LPF always stays Interpolating; coarse is 0.02/12, fine is 0.012/14.
    lpf_coarse = _select_planar_fidelity_profile(
        is_lpf=True, rl_db=8.0, target_rl_db=15.0, iteration=1, max_iterations=8
    )
    assert (lpf_coarse.tier, lpf_coarse.max_delta_s, lpf_coarse.max_passes, lpf_coarse.sweep_type) == (
        "coarse",
        0.02,
        12,
        "Interpolating",
    )
    lpf_near = _select_planar_fidelity_profile(
        is_lpf=True, rl_db=14.0, target_rl_db=15.0, iteration=1, max_iterations=8
    )
    assert (lpf_near.tier, lpf_near.max_delta_s, lpf_near.max_passes, lpf_near.sweep_type) == (
        "fine",
        0.012,
        14,
        "Interpolating",
    )
    for it, rl in ((0, None), (1, -5.0), (2, 0.0), (3, 12.0), (4, 40.0), (7, 40.0)):
        prof = _select_planar_fidelity_profile(
            is_lpf=True, rl_db=rl, target_rl_db=15.0, iteration=it, max_iterations=8
        )
        assert prof.sweep_type == "Interpolating"
        assert prof.is_coarse is False

    assert _is_coarse_evaluation(0.035, "Interpolating") is True
    assert _is_coarse_evaluation(0.025, "Interpolating") is True
    assert _is_coarse_evaluation(0.02, "Interpolating") is False
    assert _is_coarse_evaluation(0.015, "Interpolating") is False
    assert _is_coarse_evaluation(0.01, "Fast") is True
    assert _fidelity_changed(0.02, "Fast", 0.015, "Interpolating") is True
    assert _fidelity_changed(0.02, "Fast", 0.01, "Interpolating") is True
    assert _fidelity_changed(0.02, "Fast", 0.02, "Fast") is False
    assert _fidelity_changed(0.025, "Interpolating", 0.01, "Interpolating") is True
    assert _fidelity_changed(0.015, "Interpolating", 0.01, "Interpolating") is False


# ---------------------------------------------------------------------------
# 2. End-to-end mock jobs
# ---------------------------------------------------------------------------


def test_lpf_iter4_hits_rl_target_updates_best_and_converges(tmp_path: Path) -> None:
    """Real audit scenario: RL_hist=[14.07, 13.81, 14.72, 13.28, 15.008] must converge with best=15.008."""
    payload, cm_matrix = _make_lpf_payload_and_matrix()
    records: list[dict[str, Any]] = []
    # (RL, f3dB): Iter-4 hits RL=15.008 at +7% cutoff offset (residual 0.126 > old 0.12 gate).
    responses = [(14.07, 2000.0), (13.81, 2040.0), (14.72, 1980.0), (13.28, 2020.0), (15.008, 2140.0)]
    worker = _LpfScriptedWorker(responses, records)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm_matrix,
            topology="inline",
            center_freq_mhz=2000.0,
            bandwidth_mhz=2000.0,
            target_rl_db=15.0,
            max_iterations=4,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            worker_factory=lambda _d: worker,
        )
        st = _wait_terminal(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    assert st["best_rl_db"] == pytest.approx(15.008, abs=0.03)
    assert st["best_residual"] <= LPF_CONVERGED_RESIDUAL_MAX
    assert st["best_il_db"] is not None and st["best_il_db"] < 0.1
    assert len(records) == 5  # Pass-0 + 4 iterations, no extra fine verification needed
    assert st["history"][-1]["iteration"] == 4
    assert st["history"][-1]["inband_rl_db"] == pytest.approx(15.008, abs=0.03)
    assert st["history"][-1]["cme_residual"] <= LPF_CONVERGED_RESIDUAL_MAX
    final_s2p = Path(st["job_dir"]) / "final_hfss.s2p"
    assert final_s2p.is_file()
    assert final_s2p.read_text(encoding="utf-8") == records[-1]["s2p_text"]


def test_lpf_never_uses_fast_sweep_and_fine_verifies_coarse_hit(tmp_path: Path) -> None:
    payload, cm_matrix = _make_lpf_payload_and_matrix()
    records: list[dict[str, Any]] = []
    responses = [(5.0, 2000.0), (8.0, 2000.0), (15.5, 2050.0), (15.2, 2040.0)]
    worker = _LpfScriptedWorker(responses, records)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm_matrix,
            topology="inline",
            center_freq_mhz=2000.0,
            bandwidth_mhz=2000.0,
            target_rl_db=15.0,
            max_iterations=4,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            worker_factory=lambda _d: worker,
        )
        st = _wait_terminal(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    assert len(records) == 3
    assert [r["sweep_type"] for r in records] == ["Interpolating"] * 3
    for rec in records:
        assert '"Type:=", "Fast"' not in rec["script_text"]
        assert '"Type:=", "Interpolating"' in rec["script_text"]
        assert '"InterpMaxSolns:=", 250' in rec["script_text"]
        assert rec["max_delta_s"] == pytest.approx(0.02)
        assert rec["max_passes"] == 12
        assert '"MinimumPasses:=", 2' in rec["script_text"]
        assert '"MinimumConvergedPasses:=", 2' in rec["script_text"]
    assert st["best_rl_db"] == pytest.approx(15.5, abs=0.05)
    assert (Path(st["job_dir"]) / "final_hfss.s2p").read_text(encoding="utf-8") == records[2]["s2p_text"]


def test_bandpass_coarse_fast_schedule_fine_verifies_before_converging(tmp_path: Path) -> None:
    payload, cm_matrix = _make_hairpin_payload_and_matrix()
    records: list[dict[str, Any]] = []
    # Pass-0 detune 0.18 -> RL~7.8; Iter-1 coarse candidate detune 0.02 -> RL~19.4 (hits target);
    # fine verification detune 0.06 -> RL~15.74 (verified fine result).
    worker = _BandpassDetuneWorker(cm_matrix, [0.18, 0.02, 0.06], records)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm_matrix,
            topology="inline",
            center_freq_mhz=5200.0,
            bandwidth_mhz=400.0,
            target_rl_db=15.0,
            max_iterations=5,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            enable_design_centering=False,
            worker_factory=lambda _d: worker,
        )
        st = _wait_terminal(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    assert len(records) == 3, records
    # Pass-0 + Iter-1 coarse microstrip: Fast sweep with converged mesh (0.02, 12 passes, 2/2).
    for rec in records[:2]:
        assert (rec["sweep_type"], rec["max_delta_s"], rec["max_passes"]) == ("Fast", 0.02, 12)
        assert '"Type:=", "Fast"' in rec["script_text"]
        assert '"InterpMaxSolns' not in rec["script_text"]
        assert '"MinimumPasses:=", 2' in rec["script_text"]
        assert '"MinimumConvergedPasses:=", 2' in rec["script_text"]
    # Fine verification: Interpolating, 0.01, 14 passes, 2/2.
    fine = records[2]
    assert (fine["sweep_type"], fine["max_delta_s"], fine["max_passes"]) == ("Interpolating", 0.01, 14)
    assert '"Type:=", "Interpolating"' in fine["script_text"]
    assert '"InterpMaxSolns:=", 250' in fine["script_text"]
    assert '"MinimumPasses:=", 2' in fine["script_text"]
    assert '"MinimumConvergedPasses:=", 2' in fine["script_text"]
    # Best uses verified fine S2P (RL~15.74), NOT coarse optimistic RL~19.4.
    assert 15.0 <= st["best_rl_db"] < 17.0
    assert st["history"][-1]["inband_rl_db"] == pytest.approx(st["best_rl_db"], abs=0.01)
    assert "粗网格命中目标" in st["history"][-1]["note"]
    assert "细网格复核" in st["history"][-1]["note"]
    assert (Path(st["job_dir"]) / "final_hfss.s2p").read_text(encoding="utf-8") == fine["s2p_text"]


def test_bandpass_coarse_optimistic_hit_fails_fine_verification_and_continues(tmp_path: Path) -> None:
    payload, cm_matrix = _make_hairpin_payload_and_matrix()
    records: list[dict[str, Any]] = []
    # Pass-0 0.18 -> RL~7.8; Iter-1 coarse 0.02 -> RL~19.4 triggers fine verify 0.09 -> RL~13.22 (fails);
    # Iter-2 fine 0.02 -> RL~19.4 converges directly (fine profile already).
    worker = _BandpassDetuneWorker(cm_matrix, [0.18, 0.02, 0.09, 0.02], records)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm_matrix,
            topology="inline",
            center_freq_mhz=5200.0,
            bandwidth_mhz=400.0,
            target_rl_db=15.0,
            max_iterations=4,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            enable_design_centering=False,
            worker_factory=lambda _d: worker,
        )
        st = _wait_terminal(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    assert len(records) == 4, records
    assert records[0]["sweep_type"] == "Fast"
    assert records[1]["sweep_type"] == "Fast"
    assert (records[2]["sweep_type"], records[2]["max_delta_s"], records[2]["max_passes"]) == (
        "Interpolating",
        0.01,
        14,
    )
    assert (records[3]["sweep_type"], records[3]["max_delta_s"], records[3]["max_passes"]) == (
        "Interpolating",
        0.01,
        14,
    )
    # Iter-1 verified RL (~13.22) is recorded, proving the coarse optimistic hit did not converge early.
    iter1 = next(h for h in st["history"] if h["iteration"] == 1)
    assert iter1["inband_rl_db"] < 15.0
    assert "细网格复核" in iter1["note"]
    assert st["best_rl_db"] >= 17.0  # final fine Iter-2
    assert (Path(st["job_dir"]) / "final_hfss.s2p").read_text(encoding="utf-8") == records[3]["s2p_text"]


def test_bandpass_fidelity_transition_skips_broyden_and_uses_medium_profile(tmp_path: Path) -> None:
    payload, cm_matrix = _make_hairpin_payload_and_matrix()
    records: list[dict[str, Any]] = []
    # Pass-0 0.18 -> RL~7.8; Iter-1 coarse 0.12 -> RL~11.13 (medium band); Iter-2 medium 0.02 -> RL~19.4.
    worker = _BandpassDetuneWorker(cm_matrix, [0.18, 0.12, 0.02], records)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm_matrix,
            topology="inline",
            center_freq_mhz=5200.0,
            bandwidth_mhz=400.0,
            target_rl_db=15.0,
            max_iterations=5,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            enable_design_centering=False,
            worker_factory=lambda _d: worker,
        )
        st = _wait_terminal(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    # A medium-profile hit now requires one fine-mesh verification.
    assert len(records) == 4, records
    assert (records[3]["sweep_type"], records[3]["max_delta_s"]) == ("Interpolating", 0.01)
    assert (records[0]["sweep_type"], records[0]["max_delta_s"]) == ("Fast", 0.02)
    assert (records[1]["sweep_type"], records[1]["max_delta_s"]) == ("Fast", 0.02)
    assert (records[2]["sweep_type"], records[2]["max_delta_s"], records[2]["max_passes"]) == (
        "Interpolating",
        0.015,
        14,
    )
    assert '"Type:=", "Interpolating"' in records[2]["script_text"]
    assert '"MinimumPasses:=", 2' in records[2]["script_text"]
    iter2 = next(h for h in st["history"] if h["iteration"] == 2)
    assert "跳过割线更新" in iter2["note"]
    assert "Fast→Interpolating" in iter2["note"]
    assert "0.02→0.01" in iter2["note"]
    assert st["best_rl_db"] == pytest.approx(20.1, abs=0.6)


# ---------------------------------------------------------------------------
# 3. HFSS script builder Fast sweep output
# ---------------------------------------------------------------------------


def test_planar_and_waveguide_fast_sweep_scripts_valid_and_no_interp_args() -> None:
    payload, cm_matrix = _make_hairpin_payload_and_matrix()
    pl = synthesize_microstrip_filter(
        CouplingMatrix.from_array(cm_matrix, "inline"),
        filter_kind="microstrip_hairpin",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        substrate_preset="rogers_4350b",
    )
    mdl = build_microstrip_filter_model(microstrip_params_from_synth(pl))
    spec_default = _extract_planar_spec(mdl, center_freq_mhz=5200.0, bandwidth_mhz=400.0)
    assert spec_default["sweep_type"] == "Interpolating"
    spec_fast = _extract_planar_spec(mdl, center_freq_mhz=5200.0, bandwidth_mhz=400.0, sweep_type="Fast")
    assert spec_fast["sweep_type"] == "Fast"

    sc_default = build_native_planar_or_siw_hfss_script(
        mdl,
        project_path="default.aedt",
        s2p_out_path="default.s2p",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
    )
    ast.parse(sc_default)
    assert '"Type:=", "Interpolating"' in sc_default
    assert '"InterpMaxSolns:=", 250' in sc_default
    assert '"MinimumPasses:=", 2' in sc_default
    assert '"MinimumConvergedPasses:=", 2' in sc_default

    sc_fast = build_native_planar_or_siw_hfss_script(
        mdl,
        project_path="fast.aedt",
        s2p_out_path="fast.s2p",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        max_delta_s=0.04,
        max_passes=6,
        sweep_type="Fast",
    )
    ast.parse(sc_fast)
    assert '"Type:=", "Fast"' in sc_fast
    assert "InterpMaxSolns" not in sc_fast
    assert "InterpTolerance" not in sc_fast
    assert "InterpMinSolns" not in sc_fast
    assert "InterpMinSubranges" not in sc_fast
    assert '"GenerateSurfaceCurrent:=", False' in sc_fast
    assert '"SaveRadFieldsOnly:=", False' in sc_fast
    assert '"ExtrapToDC:=", False' in sc_fast
    assert '"MinimumPasses:=", 1' in sc_fast
    assert '"MinimumConvergedPasses:=", 1' in sc_fast
    with pytest.raises(ValueError):
        build_native_planar_or_siw_hfss_script(
            mdl,
            project_path="bad.aedt",
            s2p_out_path="bad.s2p",
            center_freq_mhz=5200.0,
            bandwidth_mhz=400.0,
            sweep_type="Bogus",
        )

    wg = WaveguideIris3DParams(
        order=4,
        a_mm=22.86,
        b_mm=10.16,
        cavity_lengths_mm=(16.2, 16.5, 16.5, 16.2),
        iris_widths_mm=(10.5, 6.2, 5.4, 6.2, 10.5),
        port_stub_length_mm=8.0,
        housing_material="aluminum",
    )
    wg_default = build_native_waveguide_hfss_script(
        wg,
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
    )
    ast.parse(wg_default)
    assert '"Type:=", "Interpolating"' in wg_default
    assert '"RangeType:=", "LinearCount"' in wg_default
    assert '"MinimumPasses:=", 2' in wg_default
    assert '"MinimumConvergedPasses:=", 2' in wg_default

    wg_fast = build_native_waveguide_hfss_script(
        wg,
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        max_delta_s=0.04,
        max_passes=6,
        sweep_type="Fast",
    )
    ast.parse(wg_fast)
    assert '"Type:=", "Fast"' in wg_fast
    assert "InterpMaxSolns" not in wg_fast
    assert '"RangeType:=", "LinearStep"' in wg_fast
    assert '"RangeStep:="' in wg_fast
    assert '"SaveFields:=", False' in wg_fast
    assert '"GenerateSurfaceCurrent:=", False' in wg_fast
    assert '"SaveRadFieldsOnly:=", False' in wg_fast
    assert '"ExtrapToDC:=", False' in wg_fast
    assert '"MinimumPasses:=", 1' in wg_fast
    assert '"MinimumConvergedPasses:=", 1' in wg_fast
    assert '"sweep_type": "Fast"' in wg_fast
    with pytest.raises(ValueError):
        build_native_waveguide_hfss_script(
            wg,
            center_freq_mhz=10000.0,
            bandwidth_mhz=300.0,
            sweep_type="Bogus",
        )
