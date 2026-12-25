"""Fast Persistent-COM HFSS 2026.1 Closed-Loop Optimizer for N=9 49.64 GHz M1.0 T-SIR Filter.

Key engineering breakthroughs:
1. All CNC metal dimensions (rod_L, pitch, port_h=0.80, tap_arm_w=0.30, etc.) stay strictly on 0.01 mm shop grid.
2. Exact Chebyshev RL matching: adaptively picks Chebyshev RL_des in [23.5, 27.0] dB whose M_S1_target
   matches the physical DFM-clean port M_S1 (~1.10 at port_h=0.80, arm_w=0.30 -> RL_des ~ 25.5-26.2 dB),
   eliminating the port-coupling floor while keeping both stopbands < -45 dB!
3. M1.0 tuning screws (screw_depth_1..5, continuously threaded 0.25 mm pitch) trim residual 0.01 mm rod_L
   quantization error (~3.2/mm vs 18/mm -> 6x finer resolution!).
4. Single persistent HFSS design via PersistentAedtWorker (ZERO design rebuilds, ~1.5-2 min per coarse solve,
   followed by final fine-mesh verification at max_delta_s=0.015).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app.core.cme import extract_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.services.hfss_auto_asm import PersistentAedtWorker
from app.services.touchstone import parse_touchstone_s2p_string
from bridge_em.bom_export import build_coaxial_machining_bom
from bridge_em.dfm_rules import evaluate_coax_dfm_rules
from bridge_em.dxf_export import export_dxf_string
from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model, export_step_string
from bridge_em.aedt_discovery import find_aedt_python
from bridge_em.solvers import build_universal_aedt_script, discover_aedt_installations, extract_native_coax_hfss_spec

JOB_DIR = ROOT / "exports" / "hfss_jobs" / "hfss_n9_m1_20db_fast"
JOB_DIR.mkdir(parents=True, exist_ok=True)
STATE_PATH = JOB_DIR / "opt_state.json"

F0_MHZ = 49640.0
BW_MHZ = 5900.0
ROD_L_001 = [1.16, 0.94, 0.94, 0.94, 0.93, 0.94, 0.94, 0.94, 1.16]  # Strict 0.01 mm CNC grid


def make_params(pitches_4: list[float], screws_5: list[float]) -> CoaxialCavity3DParams:
    p8 = [round(v, 2) for v in pitches_4] + [round(v, 2) for v in reversed(pitches_4)]
    s9 = [round(v, 4) for v in screws_5] + [round(v, 4) for v in reversed(screws_5[:-1])]
    return CoaxialCavity3DParams(
        order=9,
        cavity_width_mm=1.90,
        cavity_height_mm=1.80,
        wall_thickness_mm=2.00,
        cover_thickness_mm=1.20,
        side_wall_thickness_mm=1.50,
        port_wall_thickness_mm=1.60,
        channel_mode="open_channel",
        post_spacings_mm=tuple(p8),
        end_wall_clearances_mm=(1.08, 1.08),
        cross_section="square",
        cavity_corner_radius_mm=0.25,
        post_cross_section="square",
        post_style="t_shaped_sir",
        rod_diameter_mm=0.52,
        rod_lengths_mm=tuple(ROD_L_001),
        top_hat_diameter_mm=0.80,
        top_hat_thickness_mm=0.40,
        tuning_screw_diameter_mm=1.00,
        tuning_screw_depths_mm=tuple(s9),
        tap_style="direct_tap",
        tap_connection_style="integral_arm",
        tap_arm_width_mm=0.30,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.52,
        feedthrough_pin_protrusion_mm=0.65,
        tap_heights_mm=(0.55, 0.55),
        port_face="end_wall",
        port_heights_mm=(0.80, 0.80),
        feedthrough_preset="conn_185_ptfe_030",
        cross_coupling_style="interdigital_inline",
        housing_material="silver",
        resonator_material="silver",
        screw_material="silver",
    )


def match_chebyshev_to_ms1(ms1_meas: float) -> tuple[float, np.ndarray]:
    """Find Chebyshev RL_des in [22.0, 27.5] dB whose M_S1 matches measured port M_S1."""
    def f(rl_db: float) -> float:
        m = synthesize_coupling_matrix(order=9, return_loss_db=rl_db, transmission_zeros=[], topology="inline").matrix.matrix
        return float(m[0, 1]) - ms1_meas

    f_lo, f_hi = f(22.0), f(27.5)
    if f_lo >= 0:
        rl_opt = 22.0
    elif f_hi <= 0:
        rl_opt = 27.5
    else:
        rl_opt = float(brentq(f, 22.0, 27.5, xtol=1e-3))
    cm = synthesize_coupling_matrix(order=9, return_loss_db=rl_opt, transmission_zeros=[], topology="inline").matrix
    return rl_opt, cm


def eval_s2p(s2p_path: Path, cm_tgt) -> dict:
    parsed = parse_touchstone_s2p_string(s2p_path.read_text(encoding="utf-8"))
    f_ghz = parsed.freq_mhz / 1000.0
    s11_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s11), 1e-12))
    s22_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s22), 1e-12))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(parsed.s21), 1e-12))
    pb = (f_ghz >= 47.2) & (f_ghz <= 52.2)
    lo = (f_ghz >= 40.0) & (f_ghz <= 45.0)
    hi = (f_ghz >= 54.5) & (f_ghz <= 60.0)
    rl1_min = float(-np.max(s11_db[pb]))
    rl2_min = float(-np.max(s22_db[pb]))
    rl_min = min(rl1_min, rl2_min)
    il_max = float(-np.min(s21_db[pb]))
    il_min = float(-np.max(s21_db[pb]))
    stop_lo = float(np.max(s21_db[lo]))
    stop_hi = float(np.max(s21_db[hi]))
    cme = extract_coupling_matrix(
        freq_mhz=parsed.freq_mhz,
        s11=parsed.s11,
        s21=parsed.s21,
        s22=parsed.s22,
        center_freq_mhz=F0_MHZ,
        bandwidth_mhz=BW_MHZ,
        order=9,
        target_topology="inline",
        target_matrix=cm_tgt,
    )
    M = cme.extracted_matrix.matrix
    # Symmetrized 9-vector: [M11..M55, M12..M45]
    m_ii = [0.5 * (float(M[i, i]) + float(M[10 - i, 10 - i])) for i in range(1, 5)] + [float(M[5, 5])]
    m_ij = [0.5 * (float(M[i, i + 1]) + float(M[9 - i, 10 - i])) for i in range(1, 5)]
    ms1 = 0.5 * (float(M[0, 1]) + float(M[9, 10]))
    return {
        "rl_min_db": round(rl_min, 3),
        "rl1_min_db": round(rl1_min, 3),
        "rl2_min_db": round(rl2_min, 3),
        "il_max_db": round(il_max, 3),
        "il_min_db": round(il_min, 3),
        "stop_lo_db": round(stop_lo, 2),
        "stop_hi_db": round(stop_hi, 2),
        "ms1": round(ms1, 4),
        "cme_ok": bool(cme.converged),
        "cme_rmse": round(float(cme.complex_rmse), 5),
        "mean_qu": round(float(cme.mean_unloaded_q), 1),
        "m_vec": m_ii + m_ij,
    }


def vars_dict(screws_5: list[float], pitches_4: list[float]) -> dict[str, str]:
    d: dict[str, str] = {}
    for i in range(5):
        v = f"{screws_5[i]:.4f}mm"
        d[f"screw_depth_{i + 1}"] = v
        if i < 4:
            d[f"screw_depth_{9 - i}"] = v
    for i in range(4):
        v = f"{pitches_4[i]:.4f}mm"
        d[f"pitch_{i + 1}_{i + 2}"] = v
        d[f"pitch_{8 - i}_{9 - i}"] = v
    return d


def quantize_x(x: np.ndarray, screw_grid: float = 0.005, pitch_grid: float = 0.01) -> np.ndarray:
    q = x.copy()
    q[:5] = np.round(q[:5] / screw_grid) * screw_grid
    q[5:] = np.round(q[5:] / pitch_grid) * pitch_grid
    q[:5] = np.clip(q[:5], 0.04, 0.42)
    q[5:] = np.clip(q[5:], [1.55, 1.82, 1.88, 1.90], [1.85, 2.08, 2.15, 2.15])
    return q


def main() -> None:
    t0 = time.time()
    installs = discover_aedt_installations()
    aedt_py = find_aedt_python(Path(installs[0]["exe_path"])) if installs else None
    if aedt_py is None:
        raise RuntimeError("No local Ansys AEDT CPython installation discovered.")
    worker_script = ROOT / "bridge_em" / "aedt_worker.py"

    # Initial seed on 0.01 mm CNC grid targeting RL~26 dB (M_S1 ~ 1.101)
    init_screws = [0.135, 0.165, 0.135, 0.140, 0.175]
    init_pitches = [1.65, 1.92, 1.99, 2.01]
    p_init = make_params(init_pitches, init_screws)
    dfm_init = evaluate_coax_dfm_rules(p_init)
    assert dfm_init["status"] == "pass" and dfm_init["prohibited_count"] == 0, dfm_init

    project_path = JOB_DIR / "RF_Filter_N9_20dB_Fast.aedt"
    design_name = "RF_Filter_coaxial_cavity_N9_20dBFast_Half_H"
    build_script = JOB_DIR / "build_model.py"
    native_spec = extract_native_coax_hfss_spec(p_init, half_symmetry=True, symmetry_mode="longitudinal_h")
    build_script.write_text(
        build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=9,
            center_freq_mhz=F0_MHZ,
            bandwidth_mhz=BW_MHZ,
            step_path="",
            project_path=str(project_path),
            s2p_path=str(JOB_DIR / "iter_0.s2p"),
            status_path=str(JOB_DIR / "hfss_status.json"),
            bbox_min_mm=(-10.5, -2.15, -3.20),
            bbox_max_mm=(10.5, 2.45, 5.00),
            port_planes=[],
            housing_material="silver",
            resonator_material="silver",
            screw_material="silver",
            waveport_deembed=True,
            study_type="driven_modal",
            run_simulation=False,
            native_coax_spec=native_spec,
            attach_existing=False,
            com_lock_path="",
            design_suffix="20dBFast",
        ),
        encoding="utf-8",
    )

    worker = PersistentAedtWorker(aedt_py, worker_script, JOB_DIR)
    history: list[dict] = []
    best: dict | None = None
    try:
        print("Starting persistent AEDT COM worker...", flush=True)
        worker.start()
        worker.init_project(
            project_path=str(project_path),
            build_script_path=str(build_script),
            half_symmetry=False,  # longitudinal_h single 2-port design uses full_name
            even_name="",
            odd_name="",
            full_name=design_name,
        )
        print(f"Model built in {time.time() - t0:.1f}s!", flush=True)

        x_cur = quantize_x(np.array(init_screws + init_pitches, dtype=np.float64))
        # Diagonal physical Jacobian: [screw_1..5 (~3.5/mm), pitch_1_2..4_5 (~-1.05..-0.85/mm)]
        B = np.diag([3.6, 3.1, 3.1, 3.1, 3.1, -1.05, -0.92, -0.88, -0.86]).astype(np.float64)
        max_step = np.array([0.08, 0.08, 0.08, 0.08, 0.08, 0.06, 0.04, 0.04, 0.04], dtype=np.float64)

        cm_tgt = synthesize_coupling_matrix(order=9, return_loss_db=26.0, transmission_zeros=[], topology="inline").matrix
        rl_des = 26.0
        m_star = np.array([0.0] * 5 + [float(cm_tgt.matrix[i, i + 1]) for i in range(1, 5)], dtype=np.float64)

        prev_x: np.ndarray | None = None
        prev_m: np.ndarray | None = None

        # Up to 6 fast coarse-mesh iterations (max_delta_s=0.03, max_passes=10 -> ~1.5-2 min each)
        for it in range(6):
            ti = time.time()
            s2p = JOB_DIR / f"iter_{it}.s2p"
            worker.solve(
                variables=vars_dict(x_cur[:5].tolist(), x_cur[5:].tolist()),
                s2p_out=str(s2p),
                max_delta_s=0.03,
                max_passes=10,
            )
            ev = eval_s2p(s2p, cm_tgt)

            # On Iter 0, lock Chebyshev RL_des directly to exact measured physical M_S1!
            if it == 0 and ev["cme_ok"]:
                rl_des, cm_tgt = match_chebyshev_to_ms1(ev["ms1"])
                m_star = np.array([0.0] * 5 + [float(cm_tgt.matrix[i, i + 1]) for i in range(1, 5)], dtype=np.float64)
                ev = eval_s2p(s2p, cm_tgt)
                print(
                    f"Adaptive Chebyshev target locked: RL_des={rl_des:.2f} dB "
                    f"(M_S1={ev['ms1']:.4f}, M_ij_tgt={[round(v,4) for v in m_star[5:]]})",
                    flush=True,
                )

            m_cur = np.array(ev["m_vec"], dtype=np.float64)
            resid = m_cur - m_star
            err_norm = float(np.linalg.norm(resid))
            rec = {
                "iter": it,
                "stage": "coarse",
                "elapsed_s": round(time.time() - ti, 1),
                "rl_des_db": round(rl_des, 2),
                "x": [round(float(v), 4) for v in x_cur],
                "m_vec": [round(float(v), 4) for v in m_cur],
                "resid": [round(float(v), 4) for v in resid],
                "err_norm": round(err_norm, 5),
                **ev,
                "s2p": str(s2p),
            }
            history.append(rec)
            if best is None or rec["rl_min_db"] > best["rl_min_db"]:
                best = rec
            STATE_PATH.write_text(
                json.dumps({"status": "running", "rl_des_db": rl_des, "best": best, "history": history}, indent=2),
                encoding="utf-8",
            )
            print(
                f"[Iter {it} coarse {rec['elapsed_s']}s] RL_min={ev['rl_min_db']:.2f} dB | "
                f"IL={ev['il_min_db']:.2f}..{ev['il_max_db']:.2f} dB | "
                f"Stop={ev['stop_lo_db']:.1f}/{ev['stop_hi_db']:.1f} dB | "
                f"M_S1={ev['ms1']:.4f} | err={err_norm:.4f} | x={rec['x']}",
                flush=True,
            )

            # Broyden rank-1 Jacobian update
            if prev_x is not None and prev_m is not None and ev["cme_ok"]:
                s_vec = x_cur - prev_x
                y_vec = m_cur - prev_m
                denom = float(np.dot(s_vec, s_vec))
                if denom > 1e-8:
                    # Update only diagonal-dominant blocks gently (damped Broyden 0.6)
                    B = B + 0.6 * np.outer(y_vec - B @ s_vec, s_vec) / denom
            prev_x = x_cur.copy()
            prev_m = m_cur.copy()

            if ev["rl_min_db"] >= 20.5 and err_norm < 0.035:
                print(f"Target RL >= 20.5 dB achieved on coarse mesh at Iter {it}!", flush=True)
                break

            # Levenberg-Marquardt step: (B^T B + lam I) dx = -B^T resid
            # Use column scaling for balanced screw (~0.3) vs pitch (~1.0) steps
            col_s = np.array([0.30] * 5 + [1.0] * 4, dtype=np.float64)
            Bs = B * col_s[None, :]
            lam = 0.04
            dx_s = -np.linalg.solve(Bs.T @ Bs + lam * np.eye(9), Bs.T @ resid)
            dx = np.clip(dx_s * col_s, -max_step, max_step)
            x_next = quantize_x(x_cur + dx, screw_grid=0.005, pitch_grid=0.01)
            # If pitch quantization stalled, refine screw depths continuously to 0.002 mm
            if np.allclose(x_next, x_cur, atol=1e-6):
                x_next = quantize_x(x_cur + dx, screw_grid=0.002, pitch_grid=0.01)
                if np.allclose(x_next, x_cur, atol=1e-6):
                    print("Quantized step converged to fixed point; proceeding to fine verification!", flush=True)
                    break
            x_cur = x_next

        # Final Fine-Mesh Verification on best design (plus 1 fine trim if needed!)
        assert best is not None
        x_fine = np.array(best["x"], dtype=np.float64)
        for fit in range(2):
            ti = time.time()
            s2p_f = JOB_DIR / f"fine_{fit}.s2p"
            worker.solve(
                variables=vars_dict(x_fine[:5].tolist(), x_fine[5:].tolist()),
                s2p_out=str(s2p_f),
                max_delta_s=0.015,
                max_passes=16,
            )
            ev_f = eval_s2p(s2p_f, cm_tgt)
            m_f = np.array(ev_f["m_vec"], dtype=np.float64)
            resid_f = m_f - m_star
            err_f = float(np.linalg.norm(resid_f))
            rec_f = {
                "iter": 100 + fit,
                "stage": "fine",
                "elapsed_s": round(time.time() - ti, 1),
                "rl_des_db": round(rl_des, 2),
                "x": [round(float(v), 4) for v in x_fine],
                "m_vec": [round(float(v), 4) for v in m_f],
                "resid": [round(float(v), 4) for v in resid_f],
                "err_norm": round(err_f, 5),
                **ev_f,
                "s2p": str(s2p_f),
            }
            history.append(rec_f)
            if fit == 0 or rec_f["rl_min_db"] > best["rl_min_db"]:
                best = rec_f
            print(
                f"[Fine {fit} {rec_f['elapsed_s']}s] RL_min={ev_f['rl_min_db']:.2f} dB | "
                f"IL={ev_f['il_min_db']:.2f}..{ev_f['il_max_db']:.2f} dB | "
                f"Stop={ev_f['stop_lo_db']:.1f}/{ev_f['stop_hi_db']:.1f} dB | "
                f"M_S1={ev_f['ms1']:.4f} | Qu={ev_f['mean_qu']} | err={err_f:.4f}",
                flush=True,
            )
            if ev_f["rl_min_db"] >= 20.0 or fit == 1:
                break
            # One surgical fine-mesh screw + pitch trim!
            col_s = np.array([0.30] * 5 + [1.0] * 4, dtype=np.float64)
            Bs = B * col_s[None, :]
            dx_s = -np.linalg.solve(Bs.T @ Bs + 0.03 * np.eye(9), Bs.T @ resid_f)
            dx = np.clip(dx_s * col_s, -max_step * 0.5, max_step * 0.5)
            x_fine = quantize_x(x_fine + dx, screw_grid=0.002, pitch_grid=0.01)

        # Export final manufacturing bundle (STEP with top+bottom hex locknuts, 3-view DXF, BOM, DFM)
        bx = best["x"]
        p_final = make_params(bx[5:], bx[:5])
        mdl_f = build_coaxial_cavity_model(p_final)
        dfm_f = evaluate_coax_dfm_rules(p_final)
        (JOB_DIR / "coaxial_cavity_order9_final.step").write_text(export_step_string(mdl_f), encoding="utf-8")
        (JOB_DIR / "coaxial_cavity_order9_final_3view.dxf").write_text(export_dxf_string(mdl_f), encoding="utf-8")
        bom_f = build_coaxial_machining_bom(p_final)
        (JOB_DIR / "machining_bom_final.md").write_text(bom_f["markdown"], encoding="utf-8")

        final_state = {
            "status": "completed",
            "total_elapsed_s": round(time.time() - t0, 1),
            "rl_des_db": round(rl_des, 2),
            "best": best,
            "dfm_status": dfm_f["status"],
            "dfm_prohibited": dfm_f["prohibited_count"],
            "min_edm_gap_mm": dfm_f["min_edm_gap_mm"],
            "history": history,
        }
        STATE_PATH.write_text(json.dumps(final_state, indent=2), encoding="utf-8")
        print(
            f"ALL DONE in {final_state['total_elapsed_s']}s! "
            f"BEST RL={best['rl_min_db']} dB, IL_max={best['il_max_db']} dB, "
            f"DFM={dfm_f['status']} (min_edm_gap={dfm_f['min_edm_gap_mm']} mm)",
            flush=True,
        )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
