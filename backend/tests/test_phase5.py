"""Phase 5 verification suite: 3D EM Bridge, Parametric CAD (.step/.dxf/mesh) & Space Mapping."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.opt import (
    evaluate_calibration,
    invert_calibration,
    optimize_minimax_lm,
    run_em_calibration_wizard,
    run_space_mapping,
)
from app.core.synth import synthesize_coupling_matrix
from app.main import app

client = TestClient(app)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


def test_phase5_opt_core_is_zero_io() -> None:
    """AST guard: backend/app/core/opt.py must remain strictly zero-IO."""
    forbidden = {"fastapi", "starlette", "httpx", "skrf", "sqlite3", "pathlib", "io", "os", "urllib"}
    path = Path(__file__).resolve().parents[1] / "app" / "core" / "opt.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden, f"Forbidden IO import '{root}' in opt.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in forbidden, f"Forbidden IO import '{root}' in opt.py"


def test_bounded_minimax_and_lm_optimizer() -> None:
    """Verify generic bounded LM and Minimax optimizer on an overdetermined equiripple problem."""
    # Fit constant c to [1.0, 2.0, 5.0]: LM gives mean=2.667 (max err 2.333), Minimax gives midrange=3.0 (max err 2.0)
    targets = np.array([1.0, 2.0, 5.0])
    res_lm = optimize_minimax_lm(
        lambda x: x[0] - targets,
        x0=np.array([0.0]),
        lower_bounds=np.array([-10.0]),
        upper_bounds=np.array([10.0]),
        mode="lm",
    )
    res_mm = optimize_minimax_lm(
        lambda x: x[0] - targets,
        x0=np.array([0.0]),
        lower_bounds=np.array([-10.0]),
        upper_bounds=np.array([10.0]),
        mode="minimax",
    )
    assert res_lm.converged and abs(float(res_lm.x_opt[0]) - 8.0 / 3.0) < 1e-4
    assert res_mm.max_abs_residual < res_lm.max_abs_residual
    assert abs(float(res_mm.x_opt[0]) - 3.0) < 0.05


@pytest.mark.parametrize("filter_kind", ["coaxial_cavity", "microstrip_hairpin"])
def test_calibration_wizard_and_space_mapping_convergence_in_3_to_6_iters(filter_kind: str) -> None:
    """DoD 1 & 2: Initial analytical assembly f0 < 3%, BW < 15%; ASM+CME converges RL > 18 dB in <= 6 iters."""
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix

    # 1. Calibration Wizard monotonic sweeps & round-trip inversion
    cal = run_em_calibration_wizard(cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, filter_kind=filter_kind)
    for curve in (cal.single_cavity_curve, cal.port_qe_curve, cal.coupling_k_curve):
        mid_d = float(np.median(curve.dims))
        p_val = evaluate_calibration(curve, mid_d)
        d_back = invert_calibration(curve, p_val)
        assert abs(d_back - mid_d) < 1e-4

    # 2. Aggressive Space Mapping closed-loop optimization with live Phase 4 CME extraction
    sm = run_space_mapping(
        target_cm=cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind=filter_kind,
        target_rl_db=18.5,
        max_iterations=6,
    )
    assert sm.initial_f0_error_pct < 3.0, f"{filter_kind} initial f0 err {sm.initial_f0_error_pct:.2f}% >= 3%"
    assert sm.initial_bw_error_pct < 15.0, f"{filter_kind} initial BW err {sm.initial_bw_error_pct:.2f}% >= 15%"
    assert sm.converged, f"{filter_kind} Space Mapping did not converge (final RL={sm.final_rl_db:.2f} dB)"
    assert sm.iterations_used <= 6
    assert sm.final_rl_db >= 18.0, f"{filter_kind} final RL {sm.final_rl_db:.2f} dB < 18 dB"
    assert sm.final_rl_db > sm.initial_rl_db + 10.0


def test_parametric_3d_cad_step_dxf_and_watertight_meshes() -> None:
    """DoD 3: Parametric coaxial & microstrip 3D models produce watertight meshes, valid STEP, valid DXF."""
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    mat_list = cm.matrix.tolist()

    for kind in ("coaxial_cavity", "microstrip_hairpin", "microstrip_coupled_line"):
        # 1. Three.js 3D mesh preview via API
        r_prev = client.post(
            "/api/v1/em/geometry/preview",
            json={
                "filter_kind": kind,
                "matrix": mat_list,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
            },
        )
        assert r_prev.status_code == 200, f"{kind} preview failed: {r_prev.text}"
        mesh = r_prev.json()["data"]
        assert mesh["watertight"] is True, f"{kind} 3D mesh is NOT watertight!"
        assert mesh["total_triangles"] > 40
        assert len(mesh["parts"]) >= 4
        bbox = mesh["bounding_box_mm"]
        assert all(s > 0.0 for s in bbox["size"])

        # 2. ISO 10303-21 STEP export validation (header, footer, MANIFOLD_SOLID_BREP, zero dangling #id refs)
        r_step = client.post(
            "/api/v1/em/geometry/export",
            json={
                "filter_kind": kind,
                "matrix": mat_list,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "fmt": "step",
            },
        )
        assert r_step.status_code == 200, f"{kind} STEP export failed: {r_step.text}"
        step_text = r_step.json()["data"]["content"]
        assert step_text.strip().startswith("ISO-10303-21;")
        assert step_text.strip().endswith("END-ISO-10303-21;")
        assert "MANIFOLD_SOLID_BREP" in step_text
        assert "CLOSED_SHELL" in step_text
        # Verify zero dangling STEP entity references
        defined_ids = set(re.findall(r"(?m)^#(\d+)\s*=", step_text))
        data_section = step_text.split("DATA;", 1)[1]
        referenced_ids = set(re.findall(r"#(\d+)", data_section))
        dangling = referenced_ids - defined_ids
        assert not dangling, f"{kind} STEP has dangling entity references: {sorted(dangling)[:10]}"

        # 3. AutoCAD DXF export validation
        r_dxf = client.post(
            "/api/v1/em/geometry/export",
            json={
                "filter_kind": kind,
                "matrix": mat_list,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "fmt": "dxf",
            },
        )
        assert r_dxf.status_code == 200, f"{kind} DXF export failed: {r_dxf.text}"
        dxf_text = r_dxf.json()["data"]["content"]
        assert "SECTION" in dxf_text
        assert "ENTITIES" in dxf_text
        assert "EOF" in dxf_text


def test_independent_bridge_em_process_and_phase5_apis_without_hfss() -> None:
    """Verify independent bridge_em server, graceful offline fallback, and Phase 5 REST endpoints."""
    from bridge_em.server import app as bridge_app

    # 1. Main backend /api/v1/em/health succeeds cleanly even without HFSS or live bridge daemon
    r_h = client.get("/api/v1/em/health")
    assert r_h.status_code == 200
    assert r_h.json()["ok"] is True
    assert r_h.json()["data"]["fallback_available"] is True

    # 2. Independent bridge_em FastAPI app health + async job submission
    bridge_client = TestClient(bridge_app)
    rb_h = bridge_client.get("/health")
    assert rb_h.status_code == 200
    assert rb_h.json()["service"] == "bridge_em"
    assert rb_h.json()["solvers"]["surrogate_em"]["available"] is True

    rb_job = bridge_client.post(
        "/jobs/simulate",
        json={"solver": "pyaedt", "filter_kind": "coaxial_cavity", "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
    )
    assert rb_job.status_code == 200
    job_id = rb_job.json()["job_id"]
    rb_poll = bridge_client.get(f"/jobs/{job_id}")
    assert rb_poll.status_code == 200
    assert rb_poll.json()["job_id"] == job_id

    # 3. Main backend Space Mapping, Calibration, and Solver Script endpoints
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    mat_list = cm.matrix.tolist()

    r_cal = client.post(
        "/api/v1/em/calibration",
        json={"matrix": mat_list, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "filter_kind": "coaxial_cavity"},
    )
    assert r_cal.status_code == 200
    assert r_cal.json()["data"]["estimated_qu"] > 1000.0

    # Evanescent iris-wall physics: thicker wall attenuates k_ij more, requiring wider calibrated iris apertures
    # (tested at realizable 50 MHz BW inside compact 20 mm cavity so 5.0 mm septum walls remain below 0.90*W clamp)
    cm_cq = synthesize_coupling_matrix(6, 25.0, [1.5j, -1.5j], topology="cq").matrix
    mat_cq = cm_cq.matrix.tolist()
    r_thin = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_cq,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 50.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "iris_thickness_mm": 1.5,
        },
    )
    r_nom = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_cq,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 50.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "iris_thickness_mm": 3.0,
        },
    )
    r_thick = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_cq,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 50.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "iris_thickness_mm": 5.0,
        },
    )
    assert r_thin.status_code == 200 and r_nom.status_code == 200 and r_thick.status_code == 200
    w_thin = r_thin.json()["data"]["initial_dimensions"]["coupling_dims_mm"]
    w_nom = r_nom.json()["data"]["initial_dimensions"]["coupling_dims_mm"]
    w_thick = r_thick.json()["data"]["initial_dimensions"]["coupling_dims_mm"]
    assert all(a < b < c for a, b, c in zip(w_thin, w_nom, w_thick, strict=True))
    c_thin = r_thin.json()["data"]["initial_dimensions"]["cross_dims_mm"]
    c_nom = r_nom.json()["data"]["initial_dimensions"]["cross_dims_mm"]
    c_thick = r_thick.json()["data"]["initial_dimensions"]["cross_dims_mm"]
    assert len(c_thin) >= 1 and all(a < b < c for a, b, c in zip(c_thin, c_nom, c_thick, strict=True))

    # Coupling tuning screw & reversed-post cross-coupling physics:
    # inserting a coupling screw boosts net k_ij -> narrower iris required;
    # reversed_post (interdigital) has stronger constructive E+H coupling -> narrower cross iris required
    r_screw = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_cq,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 50.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "iris_thickness_mm": 3.0,
            "iris_coupling_screw_depth_mm": 4.0,
            "cross_coupling_style": "coupling_screw_window",
        },
    )
    r_rev = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_cq,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 50.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "iris_thickness_mm": 3.0,
            "cross_coupling_style": "reversed_post",
        },
    )
    assert r_screw.status_code == 200 and r_rev.status_code == 200
    w_screw = r_screw.json()["data"]["initial_dimensions"]["coupling_dims_mm"]
    assert all(a < b for a, b in zip(w_screw, w_nom, strict=True))
    c_rev = r_rev.json()["data"]["initial_dimensions"]["cross_dims_mm"]
    assert len(c_rev) >= 1 and all(a < b for a, b in zip(c_rev, c_nom, strict=True))

    r_sm = client.post(
        "/api/v1/em/space-mapping",
        json={"matrix": mat_list, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "filter_kind": "coaxial_cavity"},
    )
    assert r_sm.status_code == 200
    sm_data = r_sm.json()["data"]
    assert sm_data["converged"] is True
    assert sm_data["final_rl_db"] >= 18.0
    assert client.get(f"/api/v1/tasks/{sm_data['task_id']}").status_code == 200

    # Space Mapping starting from Step 1-3 wizard geometry preserves cavity height, SIR rod length, and Step 2 tap height!
    r_sm_wiz = client.post(
        "/api/v1/em/space-mapping",
        json={
            "matrix": mat_cq,
            "topology": "cq",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 20.0,
            "cavity_height_mm": 20.0,
            "rod_diameter_mm": 6.0,
            "rod_lengths_mm": [16.5] * 6,
            "iris_widths_mm": [10.7, 9.3, 9.8, 9.3, 10.7],
            "tap_heights_mm": [3.52, 3.52],
            "cross_dims_mm": [6.1],
        },
    )
    assert r_sm_wiz.status_code == 200, r_sm_wiz.text
    wiz_final = r_sm_wiz.json()["data"]["final_design"]
    assert wiz_final["cavity_height_mm"] == pytest.approx(20.0, abs=1e-3)
    assert all(14.5 <= rl <= 17.5 for rl in wiz_final["resonator_lengths_mm"])
    assert all(2.5 <= th <= 4.8 for th in wiz_final["port_dims_mm"])

    for solver in ("pyaedt", "openems", "palace"):
        r_scr = client.post(
            "/api/v1/em/scripts",
            json={"solver": solver, "filter_kind": "coaxial_cavity", "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        )
        assert r_scr.status_code == 200
        assert r_scr.json()["ok"] is True


def test_phase5_verification_regressions() -> None:
    """Regressions for all Phase 5 verification findings."""
    # 1. Empty / non-finite residual vectors rejected consistently in both LM and Minimax modes
    for mode in ("lm", "minimax"):
        with pytest.raises(ValueError, match="non-empty finite"):
            optimize_minimax_lm(lambda _x: np.array([]), x0=np.array([0.0]), mode=mode)
        with pytest.raises(ValueError, match="non-empty finite"):
            optimize_minimax_lm(lambda _x: np.array([float("nan")]), x0=np.array([0.0]), mode=mode)

    # 2. Space Mapping does NOT falsely report converged=True when coarse error >= 0.03
    cm_inline = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    r_short = client.post(
        "/api/v1/em/space-mapping",
        json={
            "matrix": cm_inline.matrix.tolist(),
            "topology": "inline",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "filter_kind": "coaxial_cavity",
            "target_rl_db": 18.5,
            "max_iterations": 2,
        },
    )
    assert r_short.status_code == 200
    short_data = r_short.json()["data"]
    assert short_data["history"][-1]["parameter_error_norm"] >= 0.03
    assert short_data["converged"] is False

    # 3. Cross-coupled 4-2 CQ matrix is explicitly represented in Space Mapping & U-folded 3D CAD
    cm_cq = synthesize_coupling_matrix(
        4, 20.0, [complex(0.0, -1.5), complex(0.0, 1.5)], topology="cq"
    ).matrix
    sm_cq = run_space_mapping(
        target_cm=cm_cq,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        target_rl_db=18.5,
        max_iterations=6,
    )
    assert sm_cq.converged is True
    assert sm_cq.final_design.cross_pairs == ((1, 4),)
    assert len(sm_cq.final_design.cross_dims_mm) == 1
    assert sm_cq.final_rl_db >= 18.5
    r_cq_prev = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "filter_kind": "coaxial_cavity",
            "matrix": cm_cq.matrix.tolist(),
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
        },
    )
    assert r_cq_prev.status_code == 200
    assert r_cq_prev.json()["data"]["watertight"] is True

    # 4. Zero-port and disconnected matrices fail cleanly with HTTP 422 at API boundaries
    zero_mat = np.zeros((6, 6)).tolist()
    disc_mat = cm_inline.matrix.copy()
    disc_mat[2, 3] = disc_mat[3, 2] = 0.0
    for bad_mat in (zero_mat, disc_mat.tolist()):
        for endpoint in ("/api/v1/em/space-mapping", "/api/v1/em/calibration", "/api/v1/em/geometry/preview"):
            resp = client.post(
                endpoint,
                json={"matrix": bad_mat, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "filter_kind": "coaxial_cavity"},
            )
            assert resp.status_code == 422, f"{endpoint} did not return 422 for invalid matrix"

