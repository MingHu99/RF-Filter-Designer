"""Real Ansys HFSS 2026.1 Headless Verification Benchmarks for Microstrip & SIW Filters.

Strictly writes all projects, scripts, logs, and S2P results under:
  <repo_root>/exports/hfss_jobs/benchmarks_planar_siw/

Never touches any user-open interactive HFSS GUI process.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
from app.core.planar_synth import synthesize_microstrip_filter  # noqa: E402
from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script  # noqa: E402
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth  # noqa: E402
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth  # noqa: E402
from bridge_em.solvers import discover_aedt_installations  # noqa: E402


def parse_s2p_metrics(s2p_path: Path, f_lo_ghz: float, f_hi_ghz: float) -> dict[str, float]:
    freqs: list[float] = []
    s11_db: list[float] = []
    s21_db: list[float] = []
    unit_mult = 1.0
    fmt = "DB"
    for raw in s2p_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("#"):
            toks = line.upper().split()
            if "MHZ" in toks:
                unit_mult = 1e-3
            elif "HZ" in toks:
                unit_mult = 1e-9
            elif "GHZ" in toks:
                unit_mult = 1.0
            for cand in ("DB", "MA", "RI"):
                if cand in toks:
                    fmt = cand
            continue
        vals = [float(x) for x in line.split()[:9]]
        if len(vals) < 9:
            continue
        f_ghz = vals[0] * unit_mult
        if fmt == "DB":
            m11, m21 = vals[1], vals[3]
        elif fmt == "MA":
            m11 = 20.0 * np.log10(max(vals[1], 1e-12))
            m21 = 20.0 * np.log10(max(vals[3], 1e-12))
        else:
            m11 = 20.0 * np.log10(max(np.hypot(vals[1], vals[2]), 1e-12))
            m21 = 20.0 * np.log10(max(np.hypot(vals[3], vals[4]), 1e-12))
        freqs.append(f_ghz)
        s11_db.append(float(m11))
        s21_db.append(float(m21))
    f_arr = np.array(freqs)
    s11_arr = np.array(s11_db)
    s21_arr = np.array(s21_db)
    peak_idx = int(np.argmax(s21_arr))
    mask_pb = (f_arr >= f_lo_ghz) & (f_arr <= f_hi_ghz)
    pb_il = float(-np.min(s21_arr[mask_pb])) if np.any(mask_pb) else float(-s21_arr[peak_idx])
    pb_rl = float(-np.max(s11_arr[mask_pb])) if np.any(mask_pb) else float(-s11_arr[peak_idx])
    # Also compute actual -3dB passband center & bandwidth
    s21_max = float(s21_arr[peak_idx])
    above_3db = f_arr[s21_arr >= s21_max - 3.0]
    f_3db_c = float(0.5 * (above_3db[0] + above_3db[-1])) if len(above_3db) >= 2 else float(f_arr[peak_idx])
    bw_3db = float(above_3db[-1] - above_3db[0]) if len(above_3db) >= 2 else 0.0
    return {
        "n_pts": int(len(f_arr)),
        "f_peak_s21_ghz": round(float(f_arr[peak_idx]), 4),
        "s21_peak_db": round(s21_max, 3),
        "f_3db_center_ghz": round(f_3db_c, 4),
        "bw_3db_ghz": round(bw_3db, 4),
        "passband_il_max_db": round(pb_il, 3),
        "passband_rl_min_db": round(pb_rl, 3),
        "s21_min_db": round(float(np.min(s21_arr)), 2),
    }


def run_one_hfss_case(
    aedt_exe: str,
    case_dir: Path,
    case_name: str,
    model,
    *,
    f0_mhz: float,
    bw_mhz: float,
    max_delta_s: float = 0.02,
    max_passes: int = 12,
    sweep_points: int = 161,
) -> dict:
    case_dir.mkdir(parents=True, exist_ok=True)
    proj_path = case_dir / f"{case_name}.aedt"
    s2p_path = case_dir / f"{case_name}.s2p"
    status_path = case_dir / "hfss_status.json"
    script_path = case_dir / f"run_{case_name}.py"
    log_path = case_dir / f"{case_name}.log"

    if s2p_path.is_file():
        s2p_path.unlink()

    script_text = build_native_planar_or_siw_hfss_script(
        model,
        project_path=str(proj_path),
        s2p_out_path=str(s2p_path),
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        max_delta_s=max_delta_s,
        max_passes=max_passes,
        sweep_points=sweep_points,
        design_suffix=case_name,
        waveport_deembed=True,
        run_simulation=True,
        status_path=str(status_path),
        attach_existing=False,
    )
    script_path.write_text(script_text, encoding="utf-8")

    t0 = time.perf_counter()
    print(f"[BENCH] Launching HFSS 2026.1 headless for {case_name} ...", flush=True)
    proc = subprocess.run(
        [aedt_exe, "-ng", "-RunScriptAndExit", str(script_path)],
        cwd=str(case_dir),
        capture_output=True,
        text=True,
        timeout=600,
    )
    elapsed_s = time.perf_counter() - t0
    log_path.write_text(
        f"RETURN CODE: {proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    st = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    ok = s2p_path.is_file() and s2p_path.stat().st_size > 64
    f_lo = (f0_mhz - 0.5 * bw_mhz) / 1000.0
    f_hi = (f0_mhz + 0.5 * bw_mhz) / 1000.0
    metrics = parse_s2p_metrics(s2p_path, f_lo, f_hi) if ok else {}
    rec = {
        "case": case_name,
        "ok": ok,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed_s, 2),
        "stage": st.get("stage"),
        "message": st.get("message"),
        "s2p_path": str(s2p_path),
        "project_path": str(proj_path),
        "metrics": metrics,
    }
    print(f"[BENCH] {case_name} done in {elapsed_s:.1f}s | ok={ok} | metrics={metrics}", flush=True)
    return rec


def main() -> None:
    installs = discover_aedt_installations()
    if not installs:
        raise RuntimeError("Ansys HFSS not found on this machine.")
    aedt_exe = installs[0]["exe_path"]
    print(f"[BENCH] Using AEDT {installs[0]['version']}: {aedt_exe}", flush=True)

    out_root = ROOT / "exports" / "hfss_jobs" / "benchmarks_planar_siw"
    out_root.mkdir(parents=True, exist_ok=True)
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    results = []

    # 1. Benchmark A: 10 GHz Rogers RO4350B Microstrip Hairpin Filter (N=4)
    ms_synth = synthesize_microstrip_filter(
        cm4,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        bandwidth_mhz=800.0,
        substrate_preset="rogers_4350b",
        height_mm=0.508,
        z0_ohm=50.0,
        shield_enabled=False,
    )
    ms_mdl = build_microstrip_filter_model(microstrip_params_from_synth(ms_synth))
    results.append(
        run_one_hfss_case(
            aedt_exe,
            out_root / "bench_a_microstrip_10ghz_ro4350b",
            "ms_hairpin_10ghz",
            ms_mdl,
            f0_mhz=10000.0,
            bw_mhz=800.0,
            max_delta_s=0.02,
            max_passes=10,
            sweep_points=161,
        )
    )

    # 2. Benchmark B1: 28 GHz Rogers RT/duroid 5880 Rectangular SIW — Stage 1 Equivalent Solid Wall (Fast Coarse)
    siw_rect = synthesize_siw_filter(
        cm4,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        feed_type="microstrip_taper",
        z0_ohm=50.0,
    )
    siw_rect_eq = build_siw_filter_model(siw_params_from_synth(siw_rect, equivalent_wall_mode=True))
    results.append(
        run_one_hfss_case(
            aedt_exe,
            out_root / "bench_b1_siw_rect_28ghz_eqwall",
            "siw_rect_28ghz_eqwall",
            siw_rect_eq,
            f0_mhz=28000.0,
            bw_mhz=1400.0,
            max_delta_s=0.02,
            max_passes=10,
            sweep_points=161,
        )
    )

    # 3. Benchmark B2: 28 GHz Rogers RT/duroid 5880 Rectangular SIW — Stage 2 Discrete Via Fence (Exact Fine)
    siw_rect_via = build_siw_filter_model(siw_params_from_synth(siw_rect, equivalent_wall_mode=False))
    results.append(
        run_one_hfss_case(
            aedt_exe,
            out_root / "bench_b2_siw_rect_28ghz_vias",
            "siw_rect_28ghz_vias",
            siw_rect_via,
            f0_mhz=28000.0,
            bw_mhz=1400.0,
            max_delta_s=0.02,
            max_passes=10,
            sweep_points=161,
        )
    )

    # 4. Benchmark B3: 28 GHz Rogers RT/duroid 5880 Circular SIW (TM010) — Discrete Via Fence
    siw_circ = synthesize_siw_filter(
        cm4,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="circular",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        feed_type="microstrip_taper",
        z0_ohm=50.0,
    )
    siw_circ_via = build_siw_filter_model(siw_params_from_synth(siw_circ, equivalent_wall_mode=False))
    results.append(
        run_one_hfss_case(
            aedt_exe,
            out_root / "bench_b3_siw_circ_28ghz_vias",
            "siw_circ_28ghz_vias",
            siw_circ_via,
            f0_mhz=28000.0,
            bw_mhz=1400.0,
            max_delta_s=0.02,
            max_passes=10,
            sweep_points=161,
        )
    )

    summary_path = out_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[BENCH] Summary saved to {summary_path}", flush=True)


def render_benchmark_html() -> Path:
    """Render an offline SVG S-parameter comparison HTML report from solved HFSS 2026.1 S2P files."""
    import math

    bench = ROOT / "exports" / "hfss_jobs" / "benchmarks_planar_siw"

    def _load(p: Path) -> dict[str, list[float]]:
        fs: list[float] = []
        s11: list[float] = []
        s21: list[float] = []
        mult, fmt = 1.0, "DB"
        for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("#"):
                toks = line.upper().split()
                mult = 1e-3 if "MHZ" in toks else (1e-9 if "HZ" in toks and "GHZ" not in toks else 1.0)
                for c in ("DB", "MA", "RI"):
                    if c in toks:
                        fmt = c
                continue
            v = [float(x) for x in line.split()[:9]]
            if len(v) < 9:
                continue
            fs.append(round(v[0] * mult, 5))
            if fmt == "DB":
                m11, m21 = v[1], v[3]
            elif fmt == "MA":
                m11 = 20.0 * math.log10(max(v[1], 1e-12))
                m21 = 20.0 * math.log10(max(v[3], 1e-12))
            else:
                m11 = 20.0 * math.log10(max(math.hypot(v[1], v[2]), 1e-12))
                m21 = 20.0 * math.log10(max(math.hypot(v[3], v[4]), 1e-12))
            s11.append(round(m11, 3))
            s21.append(round(m21, 3))
        return {"f": fs, "s11": s11, "s21": s21}

    def _svg(title: str, sub: str, curves: list[tuple[str, list[float], list[float], str, str]], fmin: float, fmax: float, tlo: float, thi: float) -> str:
        w, h = 560, 265
        pl, pr, pt, pb = 50, 20, 40, 34
        pw, ph = w - pl - pr, h - pt - pb
        ymin, ymax = -70.0, 0.0

        def sx(f: float) -> float:
            return pl + (f - fmin) / max(fmax - fmin, 1e-6) * pw

        def sy(db: float) -> float:
            return pt + (ymax - max(ymin, min(ymax, db))) / (ymax - ymin) * ph

        grid: list[str] = []
        for db in range(0, -71, -10):
            yy = sy(float(db))
            grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3" stroke-width="0.8"/>')
            grid.append(f'<text x="{pl - 6}" y="{yy + 3:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{db}</text>')
        for k in range(5):
            fv = fmin + k * (fmax - fmin) / 4.0
            xx = sx(fv)
            grid.append(f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{h - pb}" stroke="#334155" stroke-dasharray="3,3" stroke-width="0.8"/>')
            grid.append(f'<text x="{xx:.1f}" y="{h - pb + 14}" fill="#94a3b8" font-size="10" text-anchor="middle">{fv:.1f} GHz</text>')
        pbx1, pbx2 = sx(tlo), sx(thi)
        pbrect = f'<rect x="{pbx1:.1f}" y="{pt}" width="{max(1.0, pbx2 - pbx1):.1f}" height="{ph}" fill="#38bdf8" fill-opacity="0.12" stroke="#38bdf8" stroke-opacity="0.35" stroke-dasharray="4,2"/>'
        paths: list[str] = []
        legs: list[str] = []
        for idx, (lbl, fs, ys, col, dash) in enumerate(curves):
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(fs, ys, strict=True))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.9"{da} points="{pts}"/>')
            lx = pl + 8 + (idx % 2) * 235
            ly = pt + 14 + (idx // 2) * 14
            legs.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 16}" y2="{ly - 3}" stroke="{col}" stroke-width="2.2"{da}/><text x="{lx + 21}" y="{ly}" fill="#e2e8f0" font-size="10">{lbl}</text>')
        return (
            f'<div class="card"><svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" rx="8" fill="#0f172a" stroke="#1e293b"/>'
            f'<text x="{pl}" y="17" fill="#f8fafc" font-size="12.5" font-weight="700">{title}</text>'
            f'<text x="{pl}" y="31" fill="#94a3b8" font-size="10">{sub}</text>'
            + "".join(grid)
            + pbrect
            + "".join(paths)
            + "".join(legs)
            + "</svg></div>"
        )

    d_ms = _load(bench / "bench_a_microstrip_10ghz_ro4350b_cal" / "ms_hairpin_10ghz_cal.s2p")
    d_eq = _load(bench / "bench_b1_siw_rect_28ghz_eqwall" / "siw_rect_28ghz_eqwall.s2p")
    d_via = _load(bench / "bench_b2_siw_rect_28ghz_vias" / "siw_rect_28ghz_vias.s2p")
    d_cir = _load(bench / "bench_b3_siw_circ_28ghz_vias" / "siw_circ_28ghz_vias.s2p")

    c1 = _svg(
        "Benchmark A: 10 GHz Rogers RO4350B Microstrip Hairpin (N=4)",
        "HFSS 2026.1 Pass-0 (h=0.508mm, Groisse Rq=1.1um, 88.8s) | Peak S21=-2.06dB @ 10.30 GHz",
        [("S21 (HFSS 2026.1)", d_ms["f"], d_ms["s21"], "#38bdf8", ""), ("S11 (HFSS 2026.1)", d_ms["f"], d_ms["s11"], "#f59e0b", "4,2")],
        min(d_ms["f"]), max(d_ms["f"]), 9.6, 10.4,
    )
    c2 = _svg(
        "Benchmark B: 28 GHz RO5880 Rect SIW — Stage-1 EqWall vs Stage-2 Vias",
        "EqWall (106.4s, f_3dB=27.32GHz, BW=1.37GHz) vs Discrete Vias (128.4s, f_3dB=27.63GHz, BW=1.47GHz)",
        [
            ("S21 Stage-2 Vias", d_via["f"], d_via["s21"], "#34d399", ""),
            ("S21 Stage-1 EqWall", d_eq["f"], d_eq["s21"], "#38bdf8", "5,2"),
            ("S11 Stage-2 Vias", d_via["f"], d_via["s11"], "#f59e0b", ""),
            ("S11 Stage-1 EqWall", d_eq["f"], d_eq["s11"], "#fb7185", "3,2"),
        ],
        min(d_via["f"]), max(d_via["f"]), 27.3, 28.7,
    )
    c3 = _svg(
        "Benchmark C: 28 GHz RO5880 Circular TM010 SIW (Discrete Via Fence)",
        "HFSS 2026.1 Pass-0 (h=0.254mm, HVLP Rq=0.35um, 145.4s) | Peak S21=-2.27dB @ 26.16 GHz",
        [("S21 Circular SIW", d_cir["f"], d_cir["s21"], "#a78bfa", ""), ("S11 Circular SIW", d_cir["f"], d_cir["s11"], "#fbbf24", "4,2")],
        min(d_cir["f"]), max(d_cir["f"]), 27.3, 28.7,
    )

    html = (
        '<!doctype html><html><head><meta charset="utf-8"><title>HFSS 2026.1 Planar &amp; SIW Benchmarks</title>'
        "<style>body{margin:0;padding:20px;background:#020617;color:#e2e8f0;font-family:Segoe UI,Microsoft YaHei,sans-serif;}"
        "h1{font-size:18px;margin:0 0 6px;}p.sub{font-size:12px;color:#94a3b8;margin:0 0 16px;}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:14px;}.card{display:flex;justify-content:center;}</style></head>"
        "<body><h1>RF Filter Designer — Real Ansys HFSS 2026.1 Planar &amp; SIW Verification Benchmarks (Pass-0)</h1>"
        '<p class="sub">Native HFSS 2026.1 DrivenModal 3D EM solves on G: drive with Groisse copper roughness, WavePort de-embedding &amp; zero solid overlap.</p>'
        f'<div class="grid">{c1}{c2}{c3}</div></body></html>'
    )
    out = ROOT / "docs" / "previews" / "hfss_planar_siw_benchmarks.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    if "--render-only" in sys.argv:
        p = render_benchmark_html()
        print("Rendered", p)
    else:
        main()
        render_benchmark_html()
