"""Phase 2 acceptance tests: Time-domain, Monte Carlo (<2s), Power, Thermal, SQLite cache."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.analysis import (
    SpecMaskRule,
    compute_power_handling,
    compute_thermal_drift,
    compute_time_domain,
    run_monte_carlo,
)
from app.core.response import simulate_coupling_matrix
from app.core.synth import synthesize_coupling_matrix
from app.main import app

client = TestClient(app)


def test_analysis_module_is_zero_io() -> None:
    core_file = Path(__file__).resolve().parents[1] / "app" / "core" / "analysis.py"
    tree = ast.parse(core_file.read_text(encoding="utf-8"))
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & forbidden)


def test_time_domain_impulse_matches_group_delay_order_of_magnitude() -> None:
    out = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    sim = simulate_coupling_matrix(
        out.matrix, center_freq_mhz=2400.0, bandwidth_mhz=100.0, num_points=401, span_factor=3.0
    )
    td = compute_time_domain(sim, window="hann", zero_pad_factor=4)
    mid_gd = float(sim.group_delay_ns[len(sim.group_delay_ns) // 2])
    # Impulse peak delay should be close to passband group delay
    assert td.peak_delay_ns > 0.0
    assert abs(td.peak_delay_ns - mid_gd) < max(5.0, 0.5 * mid_gd)


def test_monte_carlo_reproducibility_yield_and_speed_under_2s() -> None:
    out = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    )
    mask = [
        SpecMaskRule(
            parameter="s11",
            f_start_mhz=2355.0,
            f_stop_mhz=2445.0,
            limit_db=-16.0,
            comparator="le",
        )
    ]
    # Zero tolerance -> 100% yield
    mc_zero = run_monte_carlo(
        out.matrix,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_samples=50,
        freq_tol_mhz=0.0,
        coupling_tol_pct=0.0,
        masks=mask,
        seed=7,
    )
    assert mc_zero.yield_pct == 100.0

    # Deterministic seed reproducibility
    mc_a = run_monte_carlo(
        out.matrix, num_samples=100, freq_tol_mhz=1.5, coupling_tol_pct=2.0, masks=mask, seed=123
    )
    mc_b = run_monte_carlo(
        out.matrix, num_samples=100, freq_tol_mhz=1.5, coupling_tol_pct=2.0, masks=mask, seed=123
    )
    assert mc_a.yield_pct == mc_b.yield_pct
    np.testing.assert_allclose(mc_a.s11_p95_db, mc_b.s11_p95_db, atol=1e-12)

    # Phase 2 DoD speed target: 1000 samples in < 2.0 s
    t0 = time.perf_counter()
    mc_1000 = run_monte_carlo(
        out.matrix,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        num_samples=1000,
        freq_tol_mhz=1.0,
        coupling_tol_pct=1.5,
        num_points=121,
        masks=mask,
        seed=42,
    )
    elapsed_s = time.perf_counter() - t0
    assert mc_1000.num_samples == 1000
    assert elapsed_s < 2.0, f"1000-sample Monte Carlo took {elapsed_s:.2f}s (limit 2.0s)"


def test_power_handling_and_thermal_drift() -> None:
    out = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    pwr = compute_power_handling(out.matrix, center_freq_mhz=2400.0, bandwidth_mhz=100.0)
    assert len(pwr.resonator_labels) == 4
    assert pwr.max_voltage_norm > 0.0
    assert pwr.bottleneck_resonator in pwr.resonator_labels
    assert all(e > 0.0 for e in pwr.peak_energy_nj_per_w)

    th = compute_thermal_drift(
        out.matrix,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cte_ppm_per_c=23.1,
        delta_temp_c=80.0,
    )
    # Positive CTE + heating lowers resonant frequency (negative shift)
    assert th.freq_shift_mhz < 0.0
    assert th.shifted_passband_rl_db < th.nominal_passband_rl_db


def test_phase2_analysis_endpoints_and_sqlite_task_recovery() -> None:
    out = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    )
    mat = out.matrix.matrix.tolist()

    # 1. Monte Carlo + SQLite task recovery
    r_mc = client.post(
        "/api/v1/analyze/monte-carlo",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "num_samples": 60,
            "freq_tol_mhz": 1.0,
            "coupling_tol_pct": 1.0,
            "num_points": 101,
            "seed": 42,
        },
    )
    assert r_mc.status_code == 200
    mc_data = r_mc.json()["data"]
    tid = mc_data["task_id"]

    r_get = client.get(f"/api/v1/tasks/{tid}")
    assert r_get.status_code == 200
    assert r_get.json()["data"]["id"] == tid
    assert r_get.json()["data"]["result"]["yield_pct"] == mc_data["yield_pct"]

    # 2. Time-domain, Power, Thermal endpoints
    for path, extra in [
        ("/api/v1/analyze/time-domain", {"window": "hann", "zero_pad_factor": 4}),
        ("/api/v1/analyze/power", {}),
        ("/api/v1/analyze/thermal", {"cte_ppm_per_c": 23.1, "delta_temp_c": 50.0}),
    ]:
        r = client.post(
            path,
            json={
                "matrix": mat,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "num_points": 121,
                **extra,
            },
        )
        assert r.status_code == 200, f"{path} failed: {r.text}"
        assert r.json()["ok"] is True

    r_list = client.get("/api/v1/tasks")
    assert r_list.status_code == 200
    assert len(r_list.json()["data"]) >= 4


def test_phase2_adversarial_validation_regressions(tmp_path: Path) -> None:
    """Regressions from Phase 2 verification: masks, lowpass power/thermal, Q length, IFFT, SQLite."""
    import pytest

    from app.services.task_store import TaskStore

    out = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    mat = out.matrix.matrix.tolist()

    # 1. Reversed or uncovered masks must be rejected with HTTP 422 (no false 100% yield)
    r_rev = client.post(
        "/api/v1/analyze/monte-carlo",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "num_samples": 20,
            "masks": [
                {
                    "parameter": "s11",
                    "f_start_mhz": 2450.0,
                    "f_stop_mhz": 2350.0,
                    "limit_db": -20.0,
                    "comparator": "le",
                }
            ],
        },
    )
    assert r_rev.status_code == 422

    r_uncovered = client.post(
        "/api/v1/analyze/monte-carlo",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "num_samples": 20,
            "span_factor": 2.0,
            "masks": [
                {
                    "parameter": "s11",
                    "f_start_mhz": 5000.0,
                    "f_stop_mhz": 5100.0,
                    "limit_db": -20.0,
                    "comparator": "le",
                }
            ],
        },
    )
    assert r_uncovered.status_code == 422

    # 2. Power and thermal reject lowpass mode & undersized Q list & subnormal bandwidth
    for path in ("/api/v1/analyze/power", "/api/v1/analyze/thermal"):
        r_lp = client.post(
            path,
            json={"matrix": mat, "filter_type": "lowpass", "bandwidth_mhz": 100.0},
        )
        assert r_lp.status_code == 422

        r_bad_q = client.post(
            path,
            json={
                "matrix": mat,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "unloaded_q": [1000.0],
            },
        )
        assert r_bad_q.status_code == 422

    r_tiny_bw = client.post(
        "/api/v1/analyze/power",
        json={"matrix": mat, "center_freq_mhz": 2400.0, "bandwidth_mhz": 1e-308},
    )
    assert r_tiny_bw.status_code == 422

    # 3. Non-uniform frequency grid rejected by time-domain IFFT
    nonuni_f = np.array([2200.0, 2250.0, 2260.0, 2300.0, 2400.0, 2410.0, 2500.0, 2600.0])
    sim_nu = simulate_coupling_matrix(out.matrix, freq_mhz=nonuni_f)
    with pytest.raises(ValueError, match="uniformly spaced"):
        compute_time_domain(sim_nu)

    # 4. SQLite TaskStore closes connections explicitly (immediate file deletion works on Windows)
    db_file = tmp_path / "ephemeral_tasks.db"
    store = TaskStore(db_file)
    tid = store.save_result("test", {"val": 1})
    assert store.get_result(tid) is not None
    db_file.unlink()
    assert not db_file.exists()


def test_cavity_thermal_materials_and_tcr_drift() -> None:
    """Verify handbook cavity filter thermal material presets and Q_u(T) resistivity drift."""
    r_mats = client.get("/api/v1/analyze/thermal/materials")
    assert r_mats.status_code == 200
    mats = {m["id"]: m for m in r_mats.json()["data"]}
    for required_id in ("aluminum_6061", "aluminum_pure", "aluminum_diecast", "red_copper", "brass", "invar_36"):
        assert required_id in mats
        assert mats[required_id]["cte_ppm_per_c"] > 0.0
        assert mats[required_id]["thermal_conductivity_w_mk"] > 0.0
        assert mats[required_id]["surface_conductivity_s_m"] > 0.0

    # Verify relative physical ordering: Invar 36 < Red Copper < Brass < Aluminum 6061-T6
    assert mats["invar_36"]["cte_ppm_per_c"] < mats["red_copper"]["cte_ppm_per_c"]
    assert mats["red_copper"]["cte_ppm_per_c"] < mats["brass"]["cte_ppm_per_c"]
    assert mats["brass"]["cte_ppm_per_c"] < mats["aluminum_6061"]["cte_ppm_per_c"]
    assert mats["red_copper"]["thermal_conductivity_w_mk"] > mats["aluminum_6061"]["thermal_conductivity_w_mk"]

    out = synthesize_coupling_matrix(4, 20.0, [], topology="inline")
    mat = out.matrix.matrix.tolist()

    # Running thermal drift by material_id only (no explicit CTE/TCR) uses material specs
    r_cu = client.post(
        "/api/v1/analyze/thermal",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "unloaded_q": 4000.0,
            "num_points": 151,
            "material_id": "red_copper",
            "delta_temp_c": 60.0,
        },
    )
    assert r_cu.status_code == 200, r_cu.text
    d_cu = r_cu.json()["data"]
    assert d_cu["material_id"] == "red_copper"
    assert d_cu["cte_ppm_per_c"] == mats["red_copper"]["cte_ppm_per_c"]
    assert d_cu["tcr_per_c"] == mats["red_copper"]["tcr_per_c"]
    # Heating copper degrades Q_u (q_scale_factor < 1) and increases passband IL
    assert 0.8 < d_cu["q_scale_factor"] < 1.0
    assert d_cu["shifted_passband_il_db"] > d_cu["nominal_passband_il_db"]

    # Aluminum 6061 has larger magnitude frequency shift than Red Copper for same dT
    r_al = client.post(
        "/api/v1/analyze/thermal",
        json={
            "matrix": mat,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "unloaded_q": 4000.0,
            "num_points": 151,
            "material_id": "aluminum_6061",
            "delta_temp_c": 60.0,
        },
    )
    assert r_al.status_code == 200
    assert abs(r_al.json()["data"]["freq_shift_mhz"]) > abs(d_cu["freq_shift_mhz"])

    # Unknown material_id or cryogenic linear TCR extrapolation returns 422
    r_bad_mat = client.post(
        "/api/v1/analyze/thermal",
        json={"matrix": mat, "material_id": "unobtainium", "delta_temp_c": 50.0},
    )
    assert r_bad_mat.status_code == 422

    r_cryo = client.post(
        "/api/v1/analyze/thermal",
        json={"matrix": mat, "material_id": "aluminum_6061", "delta_temp_c": -200.0},
    )
    assert r_cryo.status_code == 422

    r_bad_tcr = client.post(
        "/api/v1/analyze/thermal",
        json={"matrix": mat, "cte_ppm_per_c": 16.5, "tcr_per_c": 0.02, "delta_temp_c": -60.0},
    )
    assert r_bad_tcr.status_code == 422

    # Composite preset is explicitly flagged as a model estimate, single materials are not
    assert mats["al_invar_comp"]["is_composite_estimate"] is True
    assert mats["aluminum_6061"]["is_composite_estimate"] is False
    assert mats["red_copper"]["is_composite_estimate"] is False
