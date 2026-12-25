"""Wave 1 (P0-1 / P0-2 / P0-3) Comprehensive Tests:
  * P0-1: Decoupled Two-Stage Planar / SIW Closed-Loop HFSS Auto-ASM
  * P0-2: Managed Project Workspace Writeback & Revision Archiving
  * P0-3: Fabrication-Grade 2D PCB / SIW Engineering Drawing DXF
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.matrix import CouplingMatrix
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.response import simulate_coupling_matrix
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.planar_asm import (
    PlanarAutoAsmManager,
    apply_planar_asm_vector,
    build_planar_asm_var_plan,
)
from app.services.project_workspace import list_project_revisions, load_managed_project
from app.services.touchstone import export_raw_s2p_string
from app.services.workspace_sync import writeback_hfss_job_to_project
from bridge_em import server as bridge_server
from bridge_em.dxf_export import decode_dxf_gb_text, export_dxf_string


def _build_siw_payload(cm: CouplingMatrix, f0_mhz: float = 28000.0, bw_mhz: float = 1400.0) -> dict[str, Any]:
    res = synthesize_siw_filter(
        cm,
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
        feed_type="microstrip_taper",
    )
    return {
        "filter_kind": "siw_cavity",
        "order": cm.order,
        "siw_cavity_shape": res.cavity_shape,
        "siw_layout": res.layout,
        "siw_feed_type": res.feed.feed_type,
        "substrate_preset": res.substrate["preset_id"],
        "substrate_er": res.substrate["er"],
        "substrate_tan_d": res.substrate["tan_d"],
        "substrate_height_mm": res.substrate["height_mm"],
        "copper_thickness_mm": res.substrate["copper_thickness_mm"],
        "roughness_rq_um": res.substrate["roughness_rq_um"],
        "z0_ohm": res.z0_ohm,
        "via_diameter_mm": res.via_diameter_mm,
        "via_pitch_mm": res.via_pitch_mm,
        "siw_cavities": [
            [c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in res.cavities
        ],
        "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in res.apertures if a.aperture_width_mm > 0],
        "siw_cross_slots": [],
        "feed_width_mm": res.feed.feed_width_mm,
        "feed_length_mm": res.feed.feed_length_mm,
        "taper_width_mm": res.feed.taper_width_mm,
        "taper_length_mm": res.feed.taper_length_mm,
        "equivalent_wall_mode": False,
    }


def _build_hairpin_payload(cm: CouplingMatrix, f0_mhz: float = 5200.0, bw_mhz: float = 400.0) -> dict[str, Any]:
    res = synthesize_microstrip_filter(
        cm,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        substrate_preset="rogers_4350b",
    )
    return {
        "filter_kind": "microstrip_hairpin",
        "order": cm.order,
        "substrate_preset": res.substrate["preset_id"],
        "substrate_er": res.substrate["er"],
        "substrate_tan_d": res.substrate["tan_d"],
        "substrate_height_mm": res.substrate["height_mm"],
        "copper_thickness_mm": res.substrate["copper_thickness_mm"],
        "roughness_rq_um": res.substrate["roughness_rq_um"],
        "z0_ohm": res.z0_ohm,
        "feed_width_mm": res.feed_width_mm,
        "feed_length_mm": res.feed_length_mm,
        "strip_widths_mm": [res.resonator_width_mm] * len(res.resonator_lengths_mm),
        "strip_lengths_mm": list(res.resonator_lengths_mm),
        "gaps_mm": list(res.coupling_gaps_mm),
        "tap_offset_mm": res.tap_offset_mm,
        "miter_cut_mm": res.miter_cut_mm,
    }


class _MockPlanarAedtWorker:
    """Physics-faithful mock AEDT worker reading design_variables from generated scripts."""

    def __init__(
        self,
        *,
        cm_target: CouplingMatrix,
        plan: list[Any],
        true_opt_x: np.ndarray,
        f0_mhz: float,
        bw_mhz: float,
    ) -> None:
        self.cm_target = cm_target
        self.plan = plan
        self.true_opt_x = true_opt_x
        self.f0_mhz = f0_mhz
        self.bw_mhz = bw_mhz
        self.fbw = bw_mhz / f0_mhz
        self.current_vars: dict[str, float] = {}
        self.seen_eqwall_flags: list[bool] = []
        self.pruned = False

    def start(self) -> dict[str, Any]:
        return {"ok": True}

    def _parse_script(self, build_script_path: str) -> None:
        txt = Path(build_script_path).read_text(encoding="utf-8")
        # Extract design_variables block and equivalent_wall_mode
        m_eq = re.search(r'"equivalent_wall_mode":\s*(true|false)', txt)
        if m_eq:
            self.seen_eqwall_flags.append(m_eq.group(1) == "true")
        parsed: dict[str, float] = {}
        for spec in self.plan:
            m = re.search(rf'"{re.escape(spec.name)}":\s*"([-0-9.]+)mm"', txt)
            if m:
                parsed[spec.name] = float(m.group(1))
        self.current_vars = parsed

    def init_project(self, *, project_path: str, build_script_path: str, **kwargs: Any) -> dict[str, Any]:
        self._parse_script(build_script_path)
        return {"ok": True}

    def rebuild_stage(self, *, build_script_path: str, **kwargs: Any) -> dict[str, Any]:
        self._parse_script(build_script_path)
        return {"ok": True}

    def solve(self, *, variables: dict[str, str], s2p_out: str, **kwargs: Any) -> dict[str, Any]:
        mat = self.cm_target.matrix.copy()
        for idx, spec in enumerate(self.plan):
            x_val = self.current_vars.get(spec.name, spec.init_val)
            dx = x_val - float(self.true_opt_x[idx])
            if spec.kind in ("cav_dim", "res_len"):
                d_m = (+2.0 / (max(0.5, spec.init_val) * self.fbw)) * dx
            elif spec.kind in ("iris_w", "io_iris_w"):
                d_m = (+2.4 / max(0.3, spec.init_val)) * dx
            elif spec.kind == "gap":
                d_m = (-1.6 / max(0.15, spec.init_val)) * dx
            else:
                d_m = (+1.2 / max(0.3, spec.init_val)) * dx
            for r, c in spec.cm_pairs:
                if r == c:
                    mat[r, c] += d_m
                else:
                    sgn = 1.0 if mat[r, c] >= 0 else -1.0
                    new_mag = max(0.05, abs(mat[r, c]) + d_m)
                    mat[r, c] = sgn * new_mag
                    mat[c, r] = sgn * new_mag

        cm_cur = CouplingMatrix.from_array(mat, "custom")
        sim = simulate_coupling_matrix(
            cm_cur,
            center_freq_mhz=self.f0_mhz,
            bandwidth_mhz=self.bw_mhz,
            num_points=201,
            span_factor=2.5,
            unloaded_q=600.0,
        )
        s2p_txt = export_raw_s2p_string(
            sim.freq_mhz,
            sim.s11,
            sim.s21,
            sim.s22,
            s12=sim.s12,
        )
        Path(s2p_out).write_text(s2p_txt, encoding="utf-8")
        return {"ok": True, "s2p_out": s2p_out}

    def apply_vars(self, *, variables: dict[str, str]) -> dict[str, Any]:
        return {"ok": True}

    def verify_full(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    def prune_non_nominal(self) -> dict[str, Any]:
        self.pruned = True
        return {"ok": True, "pruned": 3}

    def close(self) -> None:
        pass


def test_p0_1_siw_two_stage_auto_asm_converges_and_writes_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    cm = synthesize_coupling_matrix(order=4, return_loss_db=22.0, transmission_zeros=[], topology="inline").matrix
    payload = _build_siw_payload(cm, f0_mhz=28000.0, bw_mhz=1400.0)
    plan = build_planar_asm_var_plan(payload, cm.matrix)
    # Symmetric 4th-order SIW: 2 unique cav_dim + 2 unique iris_w + 1 io_iris_w = 5 vars
    assert len(plan) == 5

    # Perturb "true" EM optimum away from analytical Pass-0 so Pass-0 RL is poor (< 8 dB)
    x0 = np.array([v.init_val for v in plan], dtype=np.float64)
    offsets = np.array([+0.09, -0.07, +0.10, -0.08, +0.09], dtype=np.float64)
    true_opt_x = x0 + offsets

    holder: dict[str, _MockPlanarAedtWorker] = {}

    def _factory(_job_dir: Path) -> _MockPlanarAedtWorker:
        w = _MockPlanarAedtWorker(
            cm_target=cm,
            plan=plan,
            true_opt_x=true_opt_x,
            f0_mhz=28000.0,
            bw_mhz=1400.0,
        )
        holder["worker"] = w
        return w

    mgr = PlanarAutoAsmManager()
    st = mgr.start_job(
        payload=payload,
        target_matrix=cm.matrix,
        topology="inline",
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        target_rl_db=20.0,
        max_iterations=8,
        two_stage_siw=True,
        snap_grid_mm=0.01,
        auto_writeback_project_id="siw_28g_auto_wb",
        worker_factory=_factory,
    )
    job_id = st["job_id"]
    deadline = time.time() + 25.0
    while time.time() < deadline:
        cur = mgr.get_job(job_id)
        if cur["status"] in ("converged", "completed", "failed", "stopped"):
            break
        time.sleep(0.05)

    final = mgr.get_job(job_id)
    assert final["status"] == "converged", f"Unexpected status: {final}"
    assert final["best_rl_db"] >= 20.0
    assert final["history"][0]["inband_rl_db"] < 12.0  # Pass-0 was genuinely detuned
    # Verify two-stage transition: EqWall (True) followed by Discrete Vias (False)!
    w = holder["worker"]
    assert True in w.seen_eqwall_flags and False in w.seen_eqwall_flags
    assert w.seen_eqwall_flags[0] is True
    assert w.seen_eqwall_flags[-1] is False
    assert w.pruned is True

    # Verify P0-2 auto-writeback into managed project workspace
    wb = final["writeback_result"]
    assert wb is not None and wb["ok"] is True
    assert "top_copper.gtl" in wb["written_artifacts"]
    assert "drawing_2d.dxf" in wb["written_artifacts"]
    assert "final_hfss.s2p" in wb["written_artifacts"]
    assert "pcb_bom.md" in wb["written_artifacts"]

    loaded = load_managed_project("siw_28g_auto_wb")
    assert loaded["data"]["em_space_mapping"]["final_rl_db"] >= 20.0
    assert loaded["data"]["cme_s2p_text"] is not None
    revs = list_project_revisions("siw_28g_auto_wb")
    assert len(revs) == 1

    # Verify offline report generation
    rep = mgr.build_report(job_id)
    assert "Planar / SIW HFSS Auto-ASM Report" in rep["markdown"]
    assert "<table" in rep["html"]


def test_p0_1_hairpin_auto_asm_converges() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=22.0, transmission_zeros=[], topology="inline").matrix
    payload = _build_hairpin_payload(cm, f0_mhz=5200.0, bw_mhz=400.0)
    plan = build_planar_asm_var_plan(payload, cm.matrix)
    assert any(v.kind == "res_len" for v in plan)
    assert any(v.kind == "gap" for v in plan)
    assert any(v.kind == "tap_offset" for v in plan)

    x0 = np.array([v.init_val for v in plan], dtype=np.float64)
    delta = np.array([+0.12 if v.kind == "res_len" else (+0.04 if v.kind == "gap" else +0.10) for v in plan])
    true_opt_x = np.round((x0 + delta) / 0.01) * 0.01

    mgr = PlanarAutoAsmManager()
    st = mgr.start_job(
        payload=payload,
        target_matrix=cm.matrix,
        topology="inline",
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        target_rl_db=19.0,
        max_iterations=8,
        two_stage_siw=False,
        snap_grid_mm=0.01,
        worker_factory=lambda _d: _MockPlanarAedtWorker(
            cm_target=cm,
            plan=plan,
            true_opt_x=true_opt_x,
            f0_mhz=5200.0,
            bw_mhz=400.0,
        ),
    )
    job_id = st["job_id"]
    deadline = time.time() + 25.0
    while time.time() < deadline:
        cur = mgr.get_job(job_id)
        if cur["status"] in ("converged", "completed", "failed", "stopped"):
            break
        time.sleep(0.05)

    final = mgr.get_job(job_id)
    assert final["status"] == "converged", f"Unexpected hairpin status: {final}"
    assert final["best_rl_db"] >= 19.0
    # Verify 0.01 mm snapping on converged vars
    for val in final["best_vars_mm"].values():
        assert abs(round(val * 100.0) - val * 100.0) < 1e-3


def test_p0_1_siw_cavity_relayout_preserves_tangency() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    payload = _build_siw_payload(cm)
    plan = build_planar_asm_var_plan(payload, cm.matrix)
    x = np.array([v.init_val + (0.25 if v.kind == "cav_dim" else 0.0) for v in plan])
    out, _ = apply_planar_asm_vector(payload, plan, x, snap_grid_mm=0.01)
    cavs = out["siw_cavities"]
    for i in range(len(cavs) - 1):
        right_edge = cavs[i][0] + 0.5 * cavs[i][3]
        left_edge = cavs[i + 1][0] - 0.5 * cavs[i + 1][3]
        assert abs(right_edge - left_edge) < 1e-3


def test_p0_3_pcb_siw_engineering_dxf_drawing() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    for payload in (_build_siw_payload(cm), _build_hairpin_payload(cm)):
        req = bridge_server.GeometryBuildRequest.model_validate(payload)
        model = bridge_server._build_model_from_req(req)
        dxf_txt = export_dxf_string(model, three_view=True)
        decoded = decode_dxf_gb_text(dxf_txt)
        assert "AC1009" in dxf_txt
        assert "DIMENSIONS" in dxf_txt
        assert "COPPER_TOP" in dxf_txt
        assert "叠层剖面示意图" in decoded
        assert "钻孔与通孔统计表" in decoded
        assert "制板技术要求" in decoded
        assert "±0.10" in decoded
        if payload["filter_kind"] == "siw_cavity":
            assert "T01" in decoded
            assert "PTH" in decoded


def test_p0_2_api_revisions_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    payload = _build_hairpin_payload(cm)
    wb = writeback_hfss_job_to_project(
        project_id="hairpin_rev_test",
        job_state={
            "job_id": "pasm_unit_test",
            "filter_kind": "microstrip_hairpin",
            "order": 4,
            "status": "converged",
            "best_rl_db": 22.4,
            "best_il_db": 0.9,
            "best_vars_mm": {"res_len_1": 9.12},
            "best_payload": payload,
            "history": [],
        },
        center_freq_mhz=5200.0,
        bandwidth_mhz=400.0,
        revision_tag="v1_converged",
    )
    assert wb["ok"] is True
    client = TestClient(app)
    r = client.get("/api/v1/projects/hairpin_rev_test/revisions")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert len(body["data"]) == 1
    assert body["data"][0]["revision_tag"] == "v1_converged"


def test_carbon_r1_fixes_open_loop_siw_layouts_lpf_and_symmetry() -> None:
    from app.core.planar_synth import synthesize_microstrip_filter
    from app.services.planar_asm import (
        evaluate_lpf_composite_residual,
        is_matrix_symmetric,
    )
    from bridge_em.model_factory import build_model_from_payload

    # [P1-1] Asymmetric CT cross-coupling must NOT be classified as symmetric
    cm_ct = synthesize_coupling_matrix(order=3, return_loss_db=20.0, transmission_zeros=[2.2j], topology="ct").matrix
    m_asym = cm_ct.matrix.copy()
    m_asym[1, 3] = 0.25
    m_asym[3, 1] = 0.25
    # Add asymmetric cross-coupling on a 4-pole matrix: M13 != M24
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    m4_asym = cm4.matrix.copy()
    m4_asym[1, 3] = 0.15
    m4_asym[3, 1] = 0.15
    assert is_matrix_symmetric(m4_asym) is False

    # [P0-3] Open-loop per-resonator tuning actually moves 3D vertices
    ol_res = synthesize_microstrip_filter(
        cm4,
        filter_kind="microstrip_open_loop",
        center_freq_mhz=3500.0,
        bandwidth_mhz=250.0,
        substrate_preset="rogers_4350b",
    )
    ol_payload = {
        "filter_kind": "microstrip_open_loop",
        "order": 4,
        "substrate_preset": ol_res.substrate["preset_id"],
        "substrate_er": ol_res.substrate["er"],
        "substrate_tan_d": ol_res.substrate["tan_d"],
        "substrate_height_mm": ol_res.substrate["height_mm"],
        "copper_thickness_mm": ol_res.substrate["copper_thickness_mm"],
        "roughness_rq_um": ol_res.substrate["roughness_rq_um"],
        "z0_ohm": ol_res.z0_ohm,
        "feed_width_mm": ol_res.feed_width_mm,
        "feed_length_mm": ol_res.feed_length_mm,
        "strip_widths_mm": [ol_res.resonator_width_mm] * 4,
        "strip_lengths_mm": list(ol_res.resonator_lengths_mm),
        "gaps_mm": list(ol_res.coupling_gaps_mm),
        "tap_offset_mm": ol_res.tap_offset_mm,
        "open_loop_side_mm": ol_res.open_loop_side_mm,
        "open_loop_gap_mm": ol_res.open_loop_gap_mm,
        "shield_enabled": True,
        "shield_air_height_mm": 6.0,
    }
    ol_plan = build_planar_asm_var_plan(ol_payload, cm4.matrix)
    for v in ol_plan:
        assert v.lo <= v.init_val <= v.hi, f"Bound violation on {v}"
    x_base = np.array([v.init_val for v in ol_plan])
    x_pert = x_base.copy()
    x_pert[0] += 1.5  # Change res_len_1
    p_base, _ = apply_planar_asm_vector(ol_payload, ol_plan, x_base)
    p_pert, _ = apply_planar_asm_vector(ol_payload, ol_plan, x_pert)
    m_base = build_model_from_payload(p_base)
    m_pert = build_model_from_payload(p_pert)
    assert m_base.bounding_box_mm != m_pert.bounding_box_mm  # Geometry genuinely moved!

    # [P1-3] Microstrip shielded DXF emits feed width + gaps and places stackup title above shield lid
    dxf_ol = export_dxf_string(m_base, three_view=True)
    dec_ol = decode_dxf_gb_text(dxf_ol)
    assert "馈线宽 W_50=" in dec_ol
    assert "耦合间隙(mm):" in dec_ol
    assert "金属屏蔽罩净空:" in dec_ol

    # [P0-2] Coax-probe SIW DXF emits exact 2*r_pin (not hardcoded 0.300 mm!)
    siw_probe = synthesize_siw_filter(
        cm4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        cavity_shape="circular",
        substrate_preset="rogers_5880",
        feed_type="coax_probe",
    )
    siw_probe_payload = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "siw_cavity_shape": "circular",
        "siw_layout": siw_probe.layout,
        "siw_feed_type": "coax_probe",
        "substrate_preset": siw_probe.substrate["preset_id"],
        "substrate_er": siw_probe.substrate["er"],
        "substrate_tan_d": siw_probe.substrate["tan_d"],
        "substrate_height_mm": siw_probe.substrate["height_mm"],
        "copper_thickness_mm": siw_probe.substrate["copper_thickness_mm"],
        "roughness_rq_um": siw_probe.substrate["roughness_rq_um"],
        "z0_ohm": siw_probe.z0_ohm,
        "via_diameter_mm": siw_probe.via_diameter_mm,
        "via_pitch_mm": siw_probe.via_pitch_mm,
        "siw_cavities": [[c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_probe.cavities],
        "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in siw_probe.apertures if a.aperture_width_mm > 0],
        "probe_diameter_mm": 1.27,
        "antipad_diameter_mm": 4.20,
        "probe_inset_mm": siw_probe.feed.probe_inset_mm,
    }
    m_probe = build_model_from_payload(siw_probe_payload)
    dxf_probe = decode_dxf_gb_text(export_dxf_string(m_probe, three_view=True))
    assert "Ø1.270" in dxf_probe

    # [P0-4] Circular inline SIW preserves overlapping chord distance (< 2*R_siw)
    c_plan = build_planar_asm_var_plan(siw_probe_payload, cm4.matrix)
    p_circ, _ = apply_planar_asm_vector(siw_probe_payload, c_plan, np.array([v.init_val for v in c_plan]))
    cc = p_circ["siw_cavities"]
    assert (cc[1][0] - cc[0][0]) < 0.5 * (cc[0][2] + cc[1][2]) - 0.05

    # [P0-4] Folded CQ SIW keeps cavities centered & cross-slot synced inside cavity footprint
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-2.0j, 2.0j], topology="cq").matrix
    siw_cq = synthesize_siw_filter(
        cm_cq,
        center_freq_mhz=20000.0,
        bandwidth_mhz=1000.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
    )
    cq_slots = []
    for a in siw_cq.apertures:
        if a.kind == "cross_slot" and a.slot_length_mm > 0:
            c1, c2 = siw_cq.cavities[a.i - 1], siw_cq.cavities[a.j - 1]
            cq_slots.append([0.5 * (c1.center_x_mm + c2.center_x_mm), 0.5 * (c1.center_y_mm + c2.center_y_mm), a.slot_length_mm, a.slot_width_mm, 90.0])
    cq_payload = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "siw_cavity_shape": "rectangular",
        "siw_layout": siw_cq.layout,
        "siw_feed_type": "microstrip_taper",
        "substrate_preset": siw_cq.substrate["preset_id"],
        "substrate_er": siw_cq.substrate["er"],
        "substrate_tan_d": siw_cq.substrate["tan_d"],
        "substrate_height_mm": siw_cq.substrate["height_mm"],
        "copper_thickness_mm": siw_cq.substrate["copper_thickness_mm"],
        "roughness_rq_um": siw_cq.substrate["roughness_rq_um"],
        "z0_ohm": 50.0,
        "via_diameter_mm": siw_cq.via_diameter_mm,
        "via_pitch_mm": siw_cq.via_pitch_mm,
        "siw_cavities": [[c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_cq.cavities],
        "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in siw_cq.apertures if a.aperture_width_mm > 0],
        "siw_cross_slots": cq_slots,
    }
    cq_plan = build_planar_asm_var_plan(cq_payload, cm_cq.matrix)
    p_cq, _ = apply_planar_asm_vector(cq_payload, cq_plan, np.array([v.init_val for v in cq_plan]))
    xs_cq = [c[0] for c in p_cq["siw_cavities"]]
    x_min_edge = min(c[0] - 0.5 * c[3] for c in p_cq["siw_cavities"])
    x_max_edge = max(c[0] + 0.5 * c[3] for c in p_cq["siw_cavities"])
    assert abs(x_min_edge + x_max_edge) < 0.05  # Outer cavity footprint centered around x=0
    if p_cq["siw_cross_slots"]:
        slx = p_cq["siw_cross_slots"][0][0]
        assert min(xs_cq) - 0.5 <= slx <= max(xs_cq) + 0.5

    # [P1-1] Coupled-line N=4 maps cleanly to 2 symmetric length vars with exact resonator pairs
    cl_res = synthesize_microstrip_filter(
        cm4, filter_kind="microstrip_coupled_line", center_freq_mhz=6000.0, bandwidth_mhz=500.0, substrate_preset="rogers_4350b"
    )
    cl_payload = {
        "filter_kind": "microstrip_coupled_line",
        "order": 4,
        "strip_widths_mm": [float(s["width_mm"]) for s in cl_res.stages],
        "strip_lengths_mm": [float(s["length_mm"]) for s in cl_res.stages],
        "gaps_mm": [float(s["gap_mm"]) for s in cl_res.stages],
        "feed_width_mm": cl_res.feed_width_mm,
    }
    cl_plan = build_planar_asm_var_plan(cl_payload, cm4.matrix)
    len_vars = [v for v in cl_plan if v.kind == "res_len"]
    assert len(len_vars) == 2
    assert len_vars[0].cm_pairs == ((1, 1), (4, 4))
    assert len_vars[1].cm_pairs == ((2, 2), (3, 3))

    # [P0-5] LPF composite residual penalizes cutoff drift
    freqs = np.linspace(200.0, 10000.0, 200)
    s21_on = 1.0 / np.sqrt(1.0 + (freqs / 4000.0) ** 8)
    s21_drifted = 1.0 / np.sqrt(1.0 + (freqs / 7000.0) ** 8)
    s11_good = np.full_like(freqs, 0.05, dtype=np.complex128)
    c_on, _ = evaluate_lpf_composite_residual(freqs, s11_good, s21_on.astype(np.complex128), cutoff_mhz=4000.0, target_rl_db=20.0)
    c_drift, _ = evaluate_lpf_composite_residual(freqs, s11_good, s21_drifted.astype(np.complex128), cutoff_mhz=4000.0, target_rl_db=20.0)
    assert c_drift > c_on + 0.5


def test_carbon_r1_fixes_coax_writeback_immutable_revs_and_com_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.com_slot import release_com_slot, try_acquire_com_slot

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))

    # [P1-4] Reject path traversal strictly
    with pytest.raises(ValueError):
        writeback_hfss_job_to_project(project_id="../escape", job_state={"job_id": "bad"})

    # [P0-7] Coaxial writeback parity: bom.md + drawing_2d.dxf + frontend-schema-valid space_mapping & timeline
    coax_payload = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 20.0,
        "cavity_height_mm": 26.0,
        "rod_diameter_mm": 6.0,
        "rod_lengths_mm": [20.5, 20.8, 20.8, 20.5],
        "iris_widths_mm": [8.5, 6.2, 8.5],
        "tuning_screw_depths_mm": [0.5, 0.5, 0.5, 0.5],
        "tap_heights_mm": [7.5, 7.5],
    }
    wb1 = writeback_hfss_job_to_project(
        project_id="coax_parity_proj",
        job_state={
            "job_id": "hfss_asm_unit1",
            "filter_kind": "coaxial_cavity",
            "order": 4,
            "status": "completed",
            "converged": True,
            "best_rl_db": 22.8,
            "best_il_db": 0.42,
            "best_payload": coax_payload,
            "best_design": {"rod_lengths_mm": coax_payload["rod_lengths_mm"]},
            "history": [{"iteration": 1, "inband_rl_db": 22.8}],
        },
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        revision_tag="v1_rel",
    )
    assert "bom.md" in wb1["written_artifacts"]
    assert "drawing_2d.dxf" in wb1["written_artifacts"]
    assert "model_3d.step" in wb1["written_artifacts"]

    loaded = load_managed_project("coax_parity_proj")
    sm = loaded["data"]["em_space_mapping"]
    assert len(sm["freq_mhz"]) >= 2 and isinstance(sm["final_design"], dict) and sm["final_rl_db"] == 22.8
    assert sm["converged"] is True
    tl = loaded["structure"]["tuning_timeline"]
    assert tl[-1]["source"] == "hfss" and len(tl[-1]["screwDepths"]) == 4 and tl[-1]["converged"] is True
    ov = loaded["structure"]["em_live_tune_overrides"]
    assert ov["perRodLengths"] == coax_payload["rod_lengths_mm"]
    assert ov["perIrisWidths"] == coax_payload["iris_widths_mm"]
    assert ov["perScrewDepths"] == coax_payload["tuning_screw_depths_mm"]
    assert ov["overrideTapHeights"] == coax_payload["tap_heights_mm"]

    # [P1-4] Repeated writeback with same revision_tag NEVER overwrites prior revision
    wb2 = writeback_hfss_job_to_project(
        project_id="coax_parity_proj",
        job_state={
            "job_id": "hfss_asm_unit1",
            "filter_kind": "coaxial_cavity",
            "order": 4,
            "status": "converged",
            "best_rl_db": 23.1,
            "best_payload": coax_payload,
        },
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        revision_tag="v1_rel",
    )
    assert wb2["revision_tag"] != wb1["revision_tag"]
    assert len(list_project_revisions("coax_parity_proj")) == 2

    # [P1-2] Shared COM slot prevents concurrent coaxial & planar sessions
    assert try_acquire_com_slot("job_coax_1") is None
    assert try_acquire_com_slot("job_planar_2") == "job_coax_1"
    release_com_slot("job_coax_1")
    assert try_acquire_com_slot("job_planar_2") is None
    release_com_slot("job_planar_2")


def test_carbon_r2_fixes_b1_b2_b3_b4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.planar_asm import is_matrix_symmetric

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    # [B4] Signed symmetry check rejects opposite-polarity cross-couplings
    m_opp = cm4.matrix.copy()
    m_opp[1, 3] = +0.25
    m_opp[3, 1] = +0.25
    m_opp[2, 4] = -0.25
    m_opp[4, 2] = -0.25
    assert is_matrix_symmetric(m_opp) is False

    # [B4] Asymmetric microstrip_coupled_line covers 100% of sections with zero overlap for N=2 and N=4
    for n_ord in (2, 4):
        cm_n = synthesize_coupling_matrix(order=n_ord, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
        pl_n = {
            "filter_kind": "microstrip_coupled_line",
            "order": n_ord,
            "strip_lengths_mm": [10.0 + 0.1 * k for k in range(n_ord + 1)],
            "gaps_mm": [0.25] * (n_ord + 1),
            "feed_width_mm": 1.0,
        }
        plan_asym = build_planar_asm_var_plan(pl_n, cm_n.matrix, symmetric=False)
        len_vars = [v for v in plan_asym if v.kind == "res_len"]
        assert len(len_vars) == n_ord
        all_owned = [idx for v in len_vars for idx in v.indices]
        assert sorted(all_owned) == list(range(n_ord + 1))

    # [B3] Circular inline SIW Pass-0 matches siw_synth.py centers within 0.02 mm
    siw_c = synthesize_siw_filter(
        cm4, center_freq_mhz=28000.0, bandwidth_mhz=1400.0, cavity_shape="circular", substrate_preset="rogers_5880"
    )
    circ_payload = {
        "filter_kind": "siw_cavity",
        "order": 4,
        "siw_cavity_shape": "circular",
        "siw_layout": siw_c.layout,
        "siw_feed_type": "microstrip_taper",
        "substrate_preset": siw_c.substrate["preset_id"],
        "substrate_er": siw_c.substrate["er"],
        "substrate_tan_d": siw_c.substrate["tan_d"],
        "substrate_height_mm": siw_c.substrate["height_mm"],
        "copper_thickness_mm": siw_c.substrate["copper_thickness_mm"],
        "roughness_rq_um": siw_c.substrate["roughness_rq_um"],
        "z0_ohm": 50.0,
        "via_diameter_mm": siw_c.via_diameter_mm,
        "via_pitch_mm": siw_c.via_pitch_mm,
        "siw_cavities": [[c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_c.cavities],
        "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in siw_c.apertures if a.aperture_width_mm > 0],
    }
    c_plan = build_planar_asm_var_plan(circ_payload, cm4.matrix)
    p_c0, _ = apply_planar_asm_vector(circ_payload, c_plan, np.array([v.init_val for v in c_plan]), snap_grid_mm=0.0)
    for orig, rel in zip(circ_payload["siw_cavities"], p_c0["siw_cavities"]):
        assert abs(orig[0] - rel[0]) < 0.02, f"Circular Pass-0 shift too large: {orig[0]} vs {rel[0]}"

    # [B2] Converged SIW DXF export via API returns HTTP 200 (no 0.0 feed field HTTP 422!)
    client = TestClient(app)
    r_exp = client.post(
        "/api/v1/em/geometry/export",
        json={
            **p_c0,
            "matrix": None,
            "fmt": "dxf",
            "feed_width_mm": siw_c.feed.feed_width_mm,
            "feed_length_mm": siw_c.feed.feed_length_mm,
            "taper_width_mm": siw_c.feed.taper_width_mm,
            "taper_length_mm": siw_c.feed.taper_length_mm,
        },
    )
    assert r_exp.status_code == 200, r_exp.text
    assert r_exp.json()["ok"] is True

    # [B1] Written-back project satisfies ALL frontend validateProjectFile & SpaceMappingData invariants
    wb = writeback_hfss_job_to_project(
        project_id="b1_full_schema_proj",
        job_state={
            "job_id": "pasm_b1_test",
            "filter_kind": "siw_cavity",
            "order": 4,
            "status": "converged",
            "target_rl_db": 20.0,
            "best_rl_db": 22.1,
            "best_il_db": 1.1,
            "best_vars_mm": {"cav_dim_1": 5.12},
            "best_payload": p_c0,
            "history": [{"iteration": 0, "inband_rl_db": 6.5, "cme_residual": 0.4}, {"iteration": 3, "inband_rl_db": 22.1, "cme_residual": 0.02}],
        },
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
    )
    assert wb["ok"] is True
    proj = load_managed_project("b1_full_schema_proj")
    sp = proj["structure"]["spec"]
    assert sp["filter_type"] == "bandpass"
    assert sp["return_loss_db"] > 0
    assert isinstance(sp["transmission_zeros"], list)
    sm = proj["data"]["em_space_mapping"]
    assert sm["converged"] is True
    assert isinstance(sm["initial_f0_error_pct"], (int, float))
    assert isinstance(sm["initial_bw_error_pct"], (int, float))
    assert isinstance(sm["initial_rl_db"], (int, float))
    assert isinstance(sm["final_design"]["resonator_lengths_mm"], list)
    assert isinstance(sm["final_design"]["coupling_dims_mm"], list)
    n_f = len(sm["freq_mhz"])
    assert n_f >= 2
    for h in sm["history"]:
        assert isinstance(h["passband_rl_db"], (int, float))
        assert isinstance(h["parameter_error_norm"], (int, float))
        assert isinstance(h["measured_f0_mhz"], (int, float))
        assert len(h["s11_db"]) == n_f
        assert len(h["s21_db"]) == n_f
        assert isinstance(h["design"]["resonator_lengths_mm"], list)
    tl = proj["structure"]["tuning_timeline"][-1]
    assert tl["rlDb"] == 22.1 and tl["converged"] is True and tl["source"] == "hfss"


def test_waveguide_iris_auto_asm_and_writeback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full waveguide_iris pipeline: payload resolve, var plan, Auto-ASM mock loop, HFSS script & writeback."""
    from app.main import _resolve_geometry_payload
    from app.schemas import Geometry3DRequest
    from app.services.planar_asm import (
        PlanarAutoAsmManager,
        apply_planar_asm_vector,
        build_planar_asm_var_plan,
    )
    from app.services.workspace_sync import writeback_hfss_job_to_project

    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path / "projects"))
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix

    # 1. Resolve canonical WR-90 waveguide_iris geometry payload
    req = Geometry3DRequest(
        filter_kind="waveguide_iris",
        matrix=cm4.matrix.tolist(),
        order=4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
    )
    payload = _resolve_geometry_payload(req)
    assert payload["filter_kind"] == "waveguide_iris"
    assert payload["band_name"] == "WR-90"
    assert len(payload["cavity_lengths_mm"]) == 4
    assert len(payload["iris_widths_mm"]) == 5

    # 2. Symmetric variable plan + vector mutation
    plan = build_planar_asm_var_plan(payload, cm4.matrix, symmetric=True)
    var_names = [v.name for v in plan]
    assert "wg_cav_len_1" in var_names and "wg_io_iris" in var_names
    assert len(plan) == 5  # 2 symmetric cavity lengths + 3 symmetric iris widths
    x0 = np.array([v.init_val for v in plan], dtype=np.float64)
    mut_payload, vmap = apply_planar_asm_vector(payload, plan, x0 + 0.05, snap_grid_mm=0.01)
    assert mut_payload["cavity_lengths_mm"][0] == mut_payload["cavity_lengths_mm"][-1]
    assert mut_payload["iris_widths_mm"][0] == mut_payload["iris_widths_mm"][-1]
    assert "wg_cav_len_1" in vmap

    # 3. Run mock-worker Auto-ASM loop (verifying worker-compatible script with do_renorm=False)
    captured_scripts: list[str] = []

    class _MockWgWorker:
        def __init__(self, _job_dir: Path) -> None:
            self.closed = False

        def start(self) -> dict:
            return {"ok": True, "owned_desktop": True}

        def init_project(self, *, build_script_path: str, **_kw) -> dict:
            captured_scripts.append(Path(build_script_path).read_text(encoding="utf-8"))
            return {"ok": True}

        def rebuild_stage(self, *, build_script_path: str, **_kw) -> dict:
            captured_scripts.append(Path(build_script_path).read_text(encoding="utf-8"))
            return {"ok": True}

        def solve(self, *, s2p_out: str, **_kw) -> dict:
            from app.core.response import simulate_coupling_matrix

            sim = simulate_coupling_matrix(cm4, center_freq_mhz=10000.0, bandwidth_mhz=400.0, num_points=101, span_factor=3.0)
            lines = ["# MHZ S RI R 50"]
            for f, s11, s21 in zip(sim.freq_mhz, sim.s11, sim.s21):
                lines.append(
                    f"{f:.4f} {s11.real:.6f} {s11.imag:.6f} {s21.real:.6f} {s21.imag:.6f} "
                    f"{s21.real:.6f} {s21.imag:.6f} {s11.real:.6f} {s11.imag:.6f}"
                )
            Path(s2p_out).write_text("\n".join(lines), encoding="utf-8")
            return {"ok": True}

        def close(self) -> None:
            self.closed = True

    mgr = PlanarAutoAsmManager(exports_root=tmp_path / "hfss_jobs")
    started = mgr.start_job(
        payload=payload,
        target_matrix=cm4.matrix,
        topology="inline",
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        target_rl_db=19.0,
        max_iterations=2,
        show_gui=True,
        worker_factory=_MockWgWorker,
    )
    job_id = started["job_id"]
    deadline = time.time() + 15.0
    st = started
    while time.time() < deadline:
        st = mgr.get_job(job_id)
        if st["status"] in ("converged", "completed", "stopped", "failed"):
            break
        time.sleep(0.05)

    assert st["status"] == "converged", st
    assert st["best_rl_db"] >= 19.0
    assert captured_scripts and "__WORKER_PROJECT__" in captured_scripts[0]
    assert '"do_renorm": false' in captured_scripts[0]

    # 4. Writeback generates STEP + DXF + waveguide BOM (no PCB Gerber crash!)
    wb = writeback_hfss_job_to_project(
        project_id="wg_wr90_test",
        job_state=st,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
    )
    assert wb["ok"] is True
    assert "model_3d.step" in wb["written_artifacts"]
    assert "drawing_2d.dxf" in wb["written_artifacts"]
    assert "bom.md" in wb["written_artifacts"]
    assert "top_copper.gtl" not in wb["written_artifacts"]

