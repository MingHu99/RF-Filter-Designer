"""Regression tests for the 2 real-HFSS convergence bottlenecks on 06_microstrip_open_loop (Planar ASM).

Covers:
  1. Bottleneck 1 (`tap_offset` synthesis, continuous closed-back -> side-arm 3D mapping, and bidirectional
     ASM actuation for N=4 CQ `f0=2400 MHz, BW=180 MHz, RO4350B h=0.508 mm, er=3.66`).
  2. Bottleneck 2A (HFSS EM root causes: `CopperSurfaceMesh` `AssignLengthOp` seed preventing floating inner
     resonator R2/R3 Pass-1 mesh starvation, plus tightened `Interpolating` sweep `InterpTolerance=0.1`,
     `InterpMinSolns=12`, `InterpMinSubranges=2`).
  3. Bottleneck 2B (Optimizer fidelity-upgrade handoff & OSM guard: no premature OSM on coarse/Fast sweeps
     or simultaneous fidelity upgrades, and rejection of catastrophically degraded `fidelity_upgraded`
     candidates so `x_cur`/`xc_cur` and subsequent LM steps are never corrupted).
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.core.dimension import microstrip_synthesize_width
from app.core.matrix import CouplingMatrix
from app.core.planar_synth import _open_loop_four_bend_comp_mm, synthesize_microstrip_filter
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.services.planar_asm import (
    PlanarAutoAsmManager,
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
)
from app.services.touchstone import export_raw_s2p_string
from bridge_em.hfss_planar_siw import (
    _extract_planar_spec,
    build_native_planar_or_siw_hfss_script,
    compute_microstrip_copper_mesh_max_length_mm,
)
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.model_factory import build_model_from_payload


def _build_06_open_loop_cq_case() -> tuple[CouplingMatrix, dict[str, Any]]:
    """Build canonical `06_microstrip_open_loop` (f0=2400 MHz, BW=180 MHz, N=4 CQ, RO4350B h=0.508 mm)."""
    cm = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[-1.85j, 1.85j],
        topology="cq",
    ).matrix
    synth = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=2400.0,
        bandwidth_mhz=180.0,
        substrate_preset="rogers_4350b",
        er=3.66,
        height_mm=0.508,
        copper_thickness_mm=0.035,
    )
    sub = synth.substrate
    cross_gaps = [
        [int(p["i"]), int(p["j"]), float(p["gap_mm"]), str(p["coupling_mode"]).startswith("electric")]
        for p in synth.cross_coupling_pairs
    ]
    payload: dict[str, Any] = {
        "filter_kind": "microstrip_open_loop",
        "order": 4,
        "substrate_preset": sub["preset_id"],
        "substrate_er": float(sub["er"]),
        "substrate_tan_d": float(sub["tan_d"]),
        "substrate_height_mm": float(sub["height_mm"]),
        "copper_thickness_mm": float(sub["copper_thickness_mm"]),
        "roughness_rq_um": float(sub["roughness_rq_um"]),
        "z0_ohm": float(synth.z0_ohm),
        "shield_enabled": False,
        "feed_mode": "tapped",
        "feed_width_mm": float(synth.feed_width_mm),
        "feed_length_mm": float(synth.feed_length_mm),
        "strip_widths_mm": [float(synth.resonator_width_mm)] * 4,
        "strip_lengths_mm": [float(v) for v in synth.resonator_lengths_mm],
        "gaps_mm": [float(v) for v in synth.coupling_gaps_mm],
        "miter_cut_mm": float(synth.miter_cut_mm),
        "tap_offset_mm": float(synth.tap_offset_mm or 0.0),
        "tap_offset_in_mm": float(synth.tap_offset_in_mm or 0.0),
        "tap_offset_out_mm": float(synth.tap_offset_out_mm or 0.0),
        "open_loop_side_mm": float(synth.open_loop_side_mm or 0.0),
        "open_loop_gap_mm": float(synth.open_loop_gap_mm or 0.4318),
        "cross_coupling_gap_mm": float(cross_gaps[0][2]),
        "cross_coupling_electric": bool(cross_gaps[0][3]),
        "cross_coupling_gaps": cross_gaps,
    }
    return cm, payload


def _extract_cfg(script_text: str) -> dict[str, Any]:
    m = re.search(r'CFG = json\.loads\("""(.*?)"""\)', script_text, flags=re.DOTALL)
    assert m is not None
    return json.loads(m.group(1).replace("\\\\", "\\"))


def _wait_job(mgr: PlanarAutoAsmManager, job_id: str, timeout_s: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    st = mgr.get_job(job_id)
    while st["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.02)
        st = mgr.get_job(job_id)
    return st


class _OpenLoopPhysicsWorker:
    """Physics-calibrated mock HFSS worker for N=4 CQ open-loop filter (including optional Iter-3 glitch)."""

    def __init__(
        self,
        *,
        cm_target: CouplingMatrix,
        plan: list[Any],
        opt_x: np.ndarray,
        f0_mhz: float = 2400.0,
        bw_mhz: float = 180.0,
        res_slope_scale: float = 1.0,
        glitch_design_suffix: str | None = None,
    ) -> None:
        self.cm_target = cm_target
        self.plan = plan
        self.opt_x = np.asarray(opt_x, dtype=np.float64)
        self.f0_mhz = f0_mhz
        self.bw_mhz = bw_mhz
        self.fbw = bw_mhz / f0_mhz
        self.res_slope_scale = float(res_slope_scale)
        self.glitch_design_suffix = glitch_design_suffix
        self.solve_idx = 0
        self.current_cfg: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []

    def start(self) -> dict[str, Any]:
        return {"ok": True}

    def _load(self, build_script_path: str) -> None:
        txt = Path(build_script_path).read_text(encoding="utf-8")
        self.current_cfg = _extract_cfg(txt)

    def init_project(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load(build_script_path)
        return {"ok": True}

    def rebuild_stage(self, *, build_script_path: str, **_kwargs: Any) -> dict[str, Any]:
        self._load(build_script_path)
        return {"ok": True}

    def solve(self, *, s2p_out: str, **_kwargs: Any) -> dict[str, Any]:
        idx = self.solve_idx
        self.solve_idx += 1
        dvars = self.current_cfg.get("design_variables") or {}
        cur_x = np.array(
            [float(str(dvars.get(spec.name, f"{spec.init_val}mm")).replace("mm", "")) for spec in self.plan],
            dtype=np.float64,
        )
        mat = self.cm_target.matrix.copy()
        m_s1_star = abs(float(mat[0, 1]))

        for i, spec in enumerate(self.plan):
            dx = float(cur_x[i] - self.opt_x[i])
            if spec.kind == "res_len":
                d_m = self.res_slope_scale * (1.7 / (max(1.0, float(self.opt_x[i])) * self.fbw)) * dx
                for r, c in spec.cm_pairs:
                    mat[r, c] += d_m
            elif spec.kind in ("gap", "cross_gap"):
                for r, c in spec.cm_pairs:
                    sgn = 1.0 if mat[r, c] >= 0.0 else -1.0
                    mag_star = abs(float(self.cm_target.matrix[r, c]))
                    mag_new = mag_star * math.exp(-1.55 * dx / max(0.20, float(self.opt_x[i])))
                    mat[r, c] = sgn * mag_new
                    mat[c, r] = sgn * mag_new
            elif spec.kind == "tap_offset":
                # Calibrated to real HFSS: M_S1(t) = 0 at t=0 (closed-back voltage node),
                # monotonically increasing sin(pi * t / L_eff) through M_S1(t_opt) == M_S1*.
                t_cur = max(0.0, float(cur_x[i]))
                t_opt = max(0.25, float(self.opt_x[i]))
                theta_opt = 0.33
                theta_cur = min(0.5 * math.pi, theta_opt * (t_cur / t_opt))
                m_io = m_s1_star * (math.sin(theta_cur) / math.sin(theta_opt))
                for r, c in spec.cm_pairs:
                    mat[r, c] = m_io
                    mat[c, r] = m_io

        # Optional reproduction of pasm_1798794528_bc72b4 Iter-3 R3 mesh-starvation blow-up (M_33 = +5.74)
        cur_suffix = str(self.current_cfg.get("design_suffix") or "")
        injected_glitch = bool(self.glitch_design_suffix and cur_suffix == self.glitch_design_suffix)
        if injected_glitch:
            mat[3, 3] = 5.74
            mat[2, 3] = mat[3, 2] = 0.395
            mat[3, 4] = mat[4, 3] = 2.10

        sim = simulate_coupling_matrix(
            CouplingMatrix.from_array(mat, "cq"),
            center_freq_mhz=self.f0_mhz,
            bandwidth_mhz=self.bw_mhz,
            num_points=201,
            span_factor=4.0,
            unloaded_q=450.0,
        )
        s2p_txt = export_raw_s2p_string(sim.freq_mhz, sim.s11, sim.s21, sim.s22, s12=sim.s12)
        Path(s2p_out).write_text(s2p_txt, encoding="utf-8")
        self.records.append(
            {
                "solve_idx": idx,
                "x": cur_x.copy(),
                "sweep_type": self.current_cfg.get("sweep_type"),
                "max_delta_s": float(self.current_cfg.get("max_delta_s", -1.0)),
                "glitch": injected_glitch,
            }
        )
        return {"ok": True}

    def prune_non_nominal(self) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        return None


def test_06_open_loop_tap_offset_synthesizes_interior_match_and_moves_bidirectionally() -> None:
    """`06_microstrip_open_loop` must synthesize tap_offset > 0 on the closed back with free +/- motion."""
    cm, payload = _build_06_open_loop_cq_case()
    tap0 = payload["tap_offset_mm"]
    side = payload["open_loop_side_mm"]
    feed_w = payload["feed_width_mm"]
    back_span = 0.5 * (side - feed_w)

    # Initial tap_offset must NOT clamp to 0.0 mm; it must sit inside the flat closed-back zone!
    assert 2.5 < tap0 < back_span - 0.5, f"Expected interior closed-back tap0, got {tap0} (back_span={back_span})"

    plan = build_planar_asm_var_plan(payload, cm.matrix)
    tap_spec = next(v for v in plan if v.kind == "tap_offset")
    tap_idx = next(i for i, v in enumerate(plan) if v.kind == "tap_offset")
    assert tap_spec.lo == pytest.approx(0.0)
    assert tap_spec.hi > back_span + 5.0
    assert tap_spec.expected_sign == pytest.approx(+1.0)
    assert tap_spec.lo + 2.0 < tap_spec.init_val < tap_spec.hi - 5.0
    assert 0.40 <= tap_spec.max_step <= 1.15

    x0 = np.array([v.init_val for v in plan], dtype=np.float64)
    x_minus = x0.copy()
    x_minus[tap_idx] -= 0.60  # weaker external coupling (closer to closed-back voltage node)
    x_plus = x0.copy()
    x_plus[tap_idx] += 0.60  # stronger external coupling (closer to outer corner)

    def _riser_rel_x(x_vec: np.ndarray) -> float:
        pl_v, _ = apply_planar_asm_vector(payload, plan, x_vec, snap_grid_mm=0.01)
        mdl = build_model_from_payload(pl_v)
        spec = _extract_planar_spec(mdl, center_freq_mhz=2400.0, bandwidth_mhz=180.0)
        polys = {p["name"]: np.asarray(p["pts"], dtype=float) for p in spec["copper_polys"]}
        assert "tap_riser_in" in polys and "tap_riser_out" in polys
        r1_cx = 0.5 * (float(np.min(polys["open_loop_1"][:, 0])) + float(np.max(polys["open_loop_1"][:, 0])))
        riser_cx = 0.5 * (float(np.min(polys["tap_riser_in"][:, 0])) + float(np.max(polys["tap_riser_in"][:, 0])))
        return riser_cx - r1_cx

    rel_minus = _riser_rel_x(x_minus)
    rel_0 = _riser_rel_x(x0)
    rel_plus = _riser_rel_x(x_plus)
    # Increasing tap_offset moves tap_riser_in further -X from open_loop_1's closed-back midpoint (rel_x = -t)
    assert rel_plus < rel_0 - 0.55
    assert rel_0 < rel_minus - 0.55


@pytest.mark.parametrize("initial_tap_bias_mm", [+0.65, -0.65])
def test_06_open_loop_asm_actively_tunes_tap_offset_in_both_directions(
    tmp_path: Path, initial_tap_bias_mm: float
) -> None:
    """Verify ASM moves `tap_offset` both downward (when over-coupled) and upward (when under-coupled) to >=18 dB."""
    cm, payload = _build_06_open_loop_cq_case()
    plan = build_planar_asm_var_plan(payload, cm.matrix)
    tap_idx = next(i for i, v in enumerate(plan) if v.kind == "tap_offset")

    x_init = np.array([v.init_val for v in plan], dtype=np.float64)
    # Shift true EM optimum relative to initial synthesis so Pass-0 starts detuned & mismatched (RL < 9 dB)
    opt_x = x_init.copy()
    opt_x[0] += 0.32  # res_len_1
    opt_x[1] += 0.45  # res_len_2
    opt_x[2] += 0.04  # gap_1_2
    opt_x[3] += 0.03  # gap_2_3
    opt_x[tap_idx] = x_init[tap_idx] - initial_tap_bias_mm  # +bias -> over-coupled (must decrease); -bias -> must increase
    opt_x[5] -= 0.12  # cross_gap

    worker = _OpenLoopPhysicsWorker(cm_target=cm, plan=plan, opt_x=opt_x)
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm_ol")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm.matrix,
            topology="cq",
            center_freq_mhz=2400.0,
            bandwidth_mhz=180.0,
            target_rl_db=18.0,
            max_iterations=6,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            worker_factory=lambda _d: worker,
        )
        st = _wait_job(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    assert st["status"] == "converged", st
    assert st["best_rl_db"] >= 18.0
    assert st["history"][0]["inband_rl_db"] < 10.0
    best_tap = float(st["best_vars_mm"]["tap_offset"])
    init_tap = float(st["history"][0]["variables_mm"]["tap_offset"])
    assert best_tap > 0.5  # never locked at 0.0 mm!
    if initial_tap_bias_mm > 0:
        assert best_tap < init_tap - 0.25, f"Expected downward tap move, got {init_tap} -> {best_tap}"
    else:
        assert best_tap > init_tap + 0.25, f"Expected upward tap move, got {init_tap} -> {best_tap}"


def test_hfss_open_loop_script_seeds_copper_surface_mesh_and_tight_interpolating_sweep() -> None:
    """Verify HFSS builder emits `CopperSurfaceMesh` on microstrip traces and tightened Interpolating sweep."""
    cm, _ = _build_06_open_loop_cq_case()
    synth = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=2400.0,
        bandwidth_mhz=180.0,
        substrate_preset="rogers_4350b",
        height_mm=0.508,
    )
    mdl = build_microstrip_filter_model(microstrip_params_from_synth(synth))
    script_interp = build_native_planar_or_siw_hfss_script(
        mdl,
        project_path="ol_interp.aedt",
        s2p_out_path="ol_interp.s2p",
        center_freq_mhz=2400.0,
        bandwidth_mhz=180.0,
        max_delta_s=0.01,
        max_passes=14,
        sweep_type="Interpolating",
        run_simulation=False,
    )
    ast.parse(script_interp)
    assert '"InterpTolerance:=", 0.1,' in script_interp
    assert '"InterpMaxSolns:=", 250,' in script_interp
    assert '"InterpMinSolns:=", 12,' in script_interp
    assert '"InterpMinSubranges:=", 2,' in script_interp
    assert '"NAME:CopperSurfaceMesh"' in script_interp
    assert '"RefineInside:=", False' in script_interp

    # Execute build_native_planar_siw with a mock MeshSetup module to verify AssignLengthOp args
    from tests.test_microstrip_airbox_sizing import _MockComProject

    mesh_ops: list[dict[str, Any]] = []

    class _MockMeshSetup:
        def AssignLengthOp(self, args: list[Any]) -> None:
            d = {"_header": args[0], **dict(zip(args[1::2], args[2::2]))}
            mesh_ops.append(d)

    ns: dict[str, Any] = {"__name__": "mock_ol_mesh_runner"}
    exec(compile(script_interp, "<ol_interp_hfss>", "exec"), ns)
    proj = _MockComProject()
    orig_insert = proj.InsertDesign

    def _insert_with_mesh(dtype: str, name: str, sol: str, opt: str) -> None:
        orig_insert(dtype, name, sol, opt)
        des = proj.designs[name]
        orig_get_mod = des.GetModule
        mesh_mod = _MockMeshSetup()

        def _get_mod(mname: str) -> Any:
            if mname == "MeshSetup":
                return mesh_mod
            return orig_get_mod(mname)

        des.GetModule = _get_mod  # type: ignore[method-assign]

    proj.InsertDesign = _insert_with_mesh  # type: ignore[method-assign]
    ns["build_native_planar_siw"](object(), proj)
    assert len(mesh_ops) == 1
    op = mesh_ops[0]
    assert op["_header"] == "NAME:CopperSurfaceMesh"
    assert op["RefineInside:="] is False
    assert op["RestrictLength:="] is True
    max_len_mm = float(str(op["MaxLength:="]).replace("mm", ""))
    # Balanced Pass-1 seed at 2.4 GHz / RO4350B h=0.508 mm (W=1.0734 mm):
    # ~2.361 mm (>=9x finer than unseeded lam_d/3=21.76 mm, yet >=3.0x fewer 2D surface triangles than 1.3417 mm)
    assert max_len_mm == pytest.approx(2.3614, abs=0.05)
    assert (21.764 / max_len_mm) >= 9.0
    assert (max_len_mm / 1.3417) ** 2 >= 3.0


def test_copper_surface_mesh_scales_proportionally_across_uhf_sband_xband_and_mmwave() -> None:
    """Verify `CopperSurfaceMesh` `MaxLength` scales cleanly with f0 / er / sub_h without UHF or mmWave blow-up."""
    # UHF 0.5 GHz on RO4350B h=0.508 mm (W=1.073 mm): scales up to lam_d/28 (~11.19 mm), never stuck at 2.36 mm!
    l_uhf = compute_microstrip_copper_mesh_max_length_mm(0.5, 3.66, 0.508, 1.0734)
    assert 10.5 <= l_uhf <= 12.0

    # S-band 2.4 GHz on RO4350B h=0.508 mm (W=1.0734 mm): 2.2 * W = 2.3614 mm (single-row strip triangulation)
    l_s = compute_microstrip_copper_mesh_max_length_mm(2.4, 3.66, 0.508, 1.0734)
    assert l_s == pytest.approx(2.3614, abs=0.02)

    # High-er Alumina 2.4 GHz (er=9.8, h=0.635 mm, W=0.61 mm): capped by lam_d/18 (~2.217 mm) for compact arms
    l_alum = compute_microstrip_copper_mesh_max_length_mm(2.4, 9.8, 0.635, 0.61)
    assert l_alum == pytest.approx(2.217, abs=0.05)

    # X-band 10.0 GHz on RO4350B h=0.508 mm (W=1.09 mm): scales down to lam_d/18 (~0.871 mm)
    l_x = compute_microstrip_copper_mesh_max_length_mm(10.0, 3.66, 0.508, 1.09)
    assert l_x == pytest.approx(0.8706, abs=0.03)

    # Ka-band mmWave 28.0 GHz on RO5880 h=0.254 mm (W=0.78 mm): scales down to lam_d/18 (~0.401 mm)
    l_mmw = compute_microstrip_copper_mesh_max_length_mm(28.0, 2.20, 0.254, 0.78)
    assert l_mmw == pytest.approx(0.4011, abs=0.02)

    assert l_uhf > l_s > l_alum > l_x > l_mmw >= 0.15


def test_06_open_loop_pass0_length_calibrates_four_mitered_bends_without_affecting_other_kinds() -> None:
    """Pass-0 `06_microstrip_open_loop` `res_len` must compensate 4 mitered bends (~37.91 mm vs unbent 36.51 mm)."""
    cm, payload = _build_06_open_loop_cq_case()
    res_line = microstrip_synthesize_width(50.0, 0.508, 3.66, 2400.0, 0.035)
    raw_l_half = 0.5 * res_line.lambda_g_mm - 2.0 * res_line.delta_l_open_mm
    assert raw_l_half == pytest.approx(36.5099, abs=0.02)

    ol_lens = payload["strip_lengths_mm"]
    assert len(ol_lens) == 4
    # Calibrated Pass-0 length lands in 37.6-38.0 mm (real HFSS AEDT 2026.1 converged at 37.76 / 38.13 mm!)
    for li in ol_lens:
        assert 37.65 <= li <= 38.05
    assert ol_lens[0] == pytest.approx(37.9128, abs=0.05)

    bend_comp = _open_loop_four_bend_comp_mm(
        res_line.width_mm,
        payload["miter_cut_mm"],
        raw_l_half,
        payload["open_loop_gap_mm"],
    )
    assert bend_comp == pytest.approx(ol_lens[0] - raw_l_half, abs=1e-6)
    # 3D square side obeys 4 * (side - W) - open_gap == res_len
    w = payload["strip_widths_mm"][0]
    side = payload["open_loop_side_mm"]
    g_open = payload["open_loop_gap_mm"]
    assert 4.0 * (side - w) - g_open == pytest.approx(ol_lens[0], abs=1e-6)

    # Non-open-loop hairpin & interdigital lengths remain untouched
    cm_in = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    hp = synthesize_microstrip_filter(
        cm_in,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=180.0,
        substrate_preset="rogers_4350b",
        er=3.66,
        height_mm=0.508,
        copper_thickness_mm=0.035,
    )
    assert hp.resonator_lengths_mm[0] == pytest.approx(raw_l_half - 0.60 * res_line.width_mm, abs=1e-5)


def test_fidelity_upgrade_blowup_rejects_corrupted_baseline_and_blocks_coarse_osm(
    tmp_path: Path,
) -> None:
    """Reproduce Iter-3 fidelity-upgrade blow-up: no OSM on Fast, reject blown-up baseline, recover & converge."""
    cm, payload = _build_06_open_loop_cq_case()
    plan = build_planar_asm_var_plan(payload, cm.matrix)
    x_init = np.array([v.init_val for v in plan], dtype=np.float64)
    opt_x = x_init.copy()
    opt_x[0] += 0.95
    opt_x[1] += 1.25
    opt_x[2] += 0.06
    opt_x[4] -= 0.45
    opt_x[5] -= 0.22

    # res_slope_scale=0.58 mimics slower EM length sensitivity so Iter 0..2 progress smoothly on Fast/0.02
    # (reaching res <= 0.24, RL < 12 dB at Iter 2 without hitting 18 dB yet); max_iterations=4 then forces
    # final_window (it >= 3) to upgrade Fast/0.02 -> Interpolating/0.01 on Iter 3 (ASM_Full_i3), where
    # glitch_design_suffix="ASM_Full_i3" injects the R3 M_33=+5.74 blow-up.
    worker = _OpenLoopPhysicsWorker(
        cm_target=cm,
        plan=plan,
        opt_x=opt_x,
        res_slope_scale=0.58,
        glitch_design_suffix="ASM_Full_i3",
    )
    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "pasm_guard")
    try:
        started = mgr.start_job(
            payload=payload,
            target_matrix=cm.matrix,
            topology="cq",
            center_freq_mhz=2400.0,
            bandwidth_mhz=180.0,
            target_rl_db=18.0,
            max_iterations=4,
            two_stage_siw=False,
            snap_grid_mm=0.01,
            worker_factory=lambda _d: worker,
        )
        st = _wait_job(mgr, started["job_id"])
    finally:
        mgr.shutdown()

    hist = st["history"]
    iter2 = next(h for h in hist if h["iteration"] == 2)
    iter3 = next(h for h in hist if h["iteration"] == 3)
    iter4 = next(h for h in hist if h["iteration"] == 4)

    # Iter 2 was inside the old <= 0.25 OSM trigger zone on Fast/0.02, proving our coarse-OSM block held!
    assert float(iter2["cme_residual"]) <= 0.25
    assert "OSM 极小极大精修" not in iter3["note"]
    # Catastrophic Iter-3 candidate must NOT re-baseline x_cur ("已切至高保真网格重设基线" forbidden!)
    assert iter3["accepted"] is False
    assert "高保真候选严重恶化" in iter3["note"]
    assert "已切至高保真网格重设基线" not in iter3["note"]
    # Iter 4 must NOT fly off by -1.4 mm on res_len_2; instead it steps cleanly from healthy Iter-2 x_cur
    # (preserving cross-fidelity Broyden skip since x_cur is still Fast/0.02!) and improves RL & residual!
    assert "跳过割线更新" in iter4["note"]
    assert abs(float(iter4["variables_mm"]["res_len_2"]) - float(opt_x[1])) < 0.45
    assert float(iter4["cme_residual"]) < float(iter2["cme_residual"])
    assert float(iter4["inband_rl_db"]) > float(iter2["inband_rl_db"])
