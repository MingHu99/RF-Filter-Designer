"""Regression & parity tests for v0.4.0 backend additions:
  1. Multi-revision side-by-side comparison (`compare_project_revisions` & `/revisions/compare`)
  2. Exact single-frequency analytical adjoint sensitivity (`compute_local_frequency_sensitivity`
     & `POST /api/v1/analyze/local-sensitivity`) verified against central finite differences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.matrix import CouplingMatrix
from app.core.response import simulate_coupling_matrix
from app.core.sensitivity import compute_local_frequency_sensitivity
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.project_workspace import (
    compare_project_revisions,
    save_managed_project,
    snapshot_project_revision,
)


def test_local_frequency_sensitivity_matches_finite_differences() -> None:
    """Analytical adjoint ∂|S11|/∂M_pq and ∂|S21|/∂M_pq must match central FD to < 1e-4."""
    cm = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[1.5j, -1.5j],
        topology="cq",
    ).matrix
    # Slightly detune R2 so |S11| is non-zero and asymmetric across ports
    m_detuned = cm.matrix.copy()
    m_detuned[2, 2] += 0.12
    cm_det = CouplingMatrix.from_array(m_detuned, "cq")

    f_query = 2382.0
    f0 = 2400.0
    bw = 100.0
    qu = [3200.0, 2800.0, 3500.0, 3100.0]

    res = compute_local_frequency_sensitivity(
        cm_det,
        freq_mhz=f_query,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        unloaded_q=qu,
        filter_type="bandpass",
        target_param="s11",
    )
    assert len(res.items) >= 9  # 4 resonators + 2 I/O + 3 main + 1 cross (M1,4)
    assert abs(sum(it.share_pct for it in res.items) - 100.0) < 0.8
    assert res.items == sorted(res.items, key=lambda x: (-x.score, x.param_key))

    eps = 1e-5
    f_arr = np.asarray([f_query], dtype=np.float64)
    for item in res.items:
        m_p = m_detuned.copy()
        m_m = m_detuned.copy()
        r, c = item.row, item.col
        m_p[r, c] += eps
        m_m[r, c] -= eps
        if r != c:
            m_p[c, r] += eps
            m_m[c, r] -= eps
        sp = simulate_coupling_matrix(
            CouplingMatrix.from_array(m_p, "cq"),
            center_freq_mhz=f0,
            bandwidth_mhz=bw,
            freq_mhz=f_arr,
            unloaded_q=qu,
        )
        sm = simulate_coupling_matrix(
            CouplingMatrix.from_array(m_m, "cq"),
            center_freq_mhz=f0,
            bandwidth_mhz=bw,
            freq_mhz=f_arr,
            unloaded_q=qu,
        )
        fd_s11_mag = float((abs(sp.s11[0]) - abs(sm.s11[0])) / (2.0 * eps))
        fd_s21_mag = float((abs(sp.s21[0]) - abs(sm.s21[0])) / (2.0 * eps))
        fd_s11_db = float((sp.s11_db[0] - sm.s11_db[0]) / (2.0 * eps))
        fd_s21_db = float((sp.s21_db[0] - sm.s21_db[0]) / (2.0 * eps))

        assert abs(item.ds11_mag_per_m - fd_s11_mag) < 1e-4, f"{item.param_key} d|S11|"
        assert abs(item.ds21_mag_per_m - fd_s21_mag) < 1e-4, f"{item.param_key} d|S21|"
        assert abs(item.ds11_db_per_m - fd_s11_db) < 2e-2, f"{item.param_key} dS11_dB"
        assert abs(item.ds21_db_per_m - fd_s21_db) < 2e-2, f"{item.param_key} dS21_dB"

        # Verify 3D target schema
        if r == c:
            assert item.target_3d == {"kind": "resonator", "index": r}
        elif r == 0:
            assert item.target_3d == {"kind": "port", "index": 1}
        elif c == 5:
            assert item.target_3d == {"kind": "port", "index": 2}
        else:
            assert item.target_3d == {"kind": "coupling", "pair": [r, c]}


def test_local_sensitivity_api_endpoint_bandpass_and_lowpass() -> None:
    client = TestClient(app)
    cm = synthesize_coupling_matrix(4, 20.0, [1.5j, -1.5j], topology="cq").matrix

    resp = client.post(
        "/api/v1/analyze/local-sensitivity",
        json={
            "matrix": cm.matrix.tolist(),
            "freq_mhz": 2365.0,
            "filter_type": "bandpass",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "target_param": "s11",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    data = body["data"]
    assert data["freq_mhz"] == pytest.approx(2365.0)
    assert data["target_param"] == "s11"
    assert len(data["items"]) >= 9
    assert data["items"][0]["share_pct"] >= data["items"][-1]["share_pct"]

    resp_lp = client.post(
        "/api/v1/analyze/local-sensitivity",
        json={
            "matrix": cm.matrix.tolist(),
            "freq_mhz": 1200.0,
            "filter_type": "lowpass",
            "center_freq_mhz": 1000.0,
            "bandwidth_mhz": 1000.0,
            "target_param": "s21",
        },
    )
    assert resp_lp.status_code == 200
    assert resp_lp.json()["data"]["target_param"] == "s21"


def test_multi_revision_compare_kpis_and_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    pid = "multi_rev_demo"

    freq = [2250.0, 2300.0, 2350.0, 2400.0, 2450.0, 2500.0, 2550.0]

    def _bundle(
        *,
        rl_db: float,
        il_db: float,
        gd_pb: list[float],
        sb_s21: float,
        bbox_size: list[float],
        iris_w: list[float],
        yield_pct: float,
        iters: int,
        topology: str,
    ) -> dict:
        s11 = [-0.5, -1.0, -rl_db, -rl_db - 2.0, -rl_db, -1.0, -0.5]
        s21 = [sb_s21, sb_s21, -il_db, -il_db + 0.1, -il_db, sb_s21, sb_s21]
        gd = [2.0, 4.0, gd_pb[0], gd_pb[1], gd_pb[2], 4.0, 2.0]
        return {
            "name": "Multi-Rev Filter",
            "structure": {
                "spec": {
                    "name": "Multi-Rev Filter",
                    "filter_type": "bandpass",
                    "order": 4,
                    "center_freq_mhz": 2400.0,
                    "bandwidth_mhz": 100.0,
                    "return_loss_db": 20.0,
                    "topology": topology,
                },
                "cavity_config": {"filterKind": "coaxial_cavity", "cavityWidthMm": 24.0},
            },
            "data": {
                "response": {
                    "freq_mhz": freq,
                    "s11_db": s11,
                    "s21_db": s21,
                    "group_delay_ns": gd,
                },
                "em_space_mapping": {
                    "converged": True,
                    "iterations_used": iters,
                    "final_rl_db": rl_db,
                    "final_il_db": il_db,
                    "freq_mhz": freq,
                    "s11_db": s11,
                    "s21_db": s21,
                    "final_design": {
                        "filter_kind": "coaxial_cavity",
                        "resonator_lengths_mm": [24.2, 24.1, 24.1, 24.2],
                        "coupling_dims_mm": iris_w,
                        "port_dims_mm": [3.2, 3.2],
                    },
                },
                "em_scene_data": {
                    "bounding_box_mm": {"min": [0, 0, 0], "max": bbox_size, "size": bbox_size},
                },
                "em_cnc_tol": {"pass_rate_pct": yield_pct},
            },
        }

    save_managed_project(
        pid,
        _bundle(
            rl_db=19.2,
            il_db=0.62,
            gd_pb=[14.5, 11.2, 14.5],
            sb_s21=-42.0,
            bbox_size=[110.0, 32.0, 30.0],
            iris_w=[9.5, 8.2, 9.5],
            yield_pct=91.5,
            iters=5,
            topology="inline",
        ),
    )
    snapshot_project_revision(pid, "rev_inline", note="Inline baseline")

    save_managed_project(
        pid,
        _bundle(
            rl_db=21.4,
            il_db=0.48,
            gd_pb=[13.1, 11.5, 13.1],
            sb_s21=-58.0,
            bbox_size=[62.0, 56.0, 30.0],
            iris_w=[9.8, 7.6, 9.8],
            yield_pct=96.4,
            iters=3,
            topology="cq",
        ),
    )
    snapshot_project_revision(pid, "rev_cq", note="Compact CQ")

    save_managed_project(
        pid,
        _bundle(
            rl_db=20.1,
            il_db=0.55,
            gd_pb=[12.4, 11.9, 12.4],
            sb_s21=-50.0,
            bbox_size=[66.0, 54.0, 28.0],
            iris_w=[10.4, 8.8, 10.4],
            yield_pct=98.2,
            iters=4,
            topology="folded",
        ),
    )
    snapshot_project_revision(pid, "rev_folded", note="High-yield folded")

    cmp_data = compare_project_revisions(pid, ["rev_inline", "rev_cq", "rev_folded"])
    assert len(cmp_data["revisions"]) == 3
    best = cmp_data["best_by_metric"]
    assert best["final_rl_db"] == "rev_cq"
    assert best["final_il_db"] == "rev_cq"
    assert best["gd_ripple_ns"] == "rev_folded"
    assert best["stopband_rej_db"] == "rev_cq"
    assert best["volume_cm3"] == "rev_folded"  # 66*54*28=99.79 < 62*56*30=104.16 < 110*32*30=105.6
    assert best["min_feature_mm"] == "rev_folded"  # 8.8 > 8.2 > 7.6
    assert best["yield_pct"] == "rev_folded"
    assert best["em_iterations"] == "rev_cq"
    assert cmp_data["changed_count"] >= 3

    client = TestClient(app)
    r_ok = client.get(f"/api/v1/projects/{pid}/revisions/compare?revs=rev_inline,rev_cq,rev_folded")
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert len(r_ok.json()["data"]["revisions"]) == 3

    # Must reject < 2 or > 4 distinct revisions
    r_bad1 = client.get(f"/api/v1/projects/{pid}/revisions/compare?revs=rev_inline")
    assert r_bad1.status_code == 422
    r_bad5 = client.get(f"/api/v1/projects/{pid}/revisions/compare?revs=a,b,c,d,e")
    assert r_bad5.status_code == 422
