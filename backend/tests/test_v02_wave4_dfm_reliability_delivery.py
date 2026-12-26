"""Wave 4 verification suite: DFM truth, multi-family Stage 5 reliability, Release Pack & Workspace Sync."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.core.analysis import compute_power_handling, compute_thermal_drift
from app.core.dfm_pcb import (
    evaluate_microstrip_dfm_rules,
    evaluate_siw_dfm_rules,
    evaluate_waveguide_dfm_rules,
)
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.project_workspace import (
    diff_project_revisions,
    load_managed_project,
    save_managed_project,
    snapshot_project_revision,
)
from app.services.release_pack import build_release_pack_zip
from bridge_em.dfm_rules import evaluate_coax_dfm_rules
from bridge_em.geometry_3d import CoaxialCavity3DParams

client = TestClient(app)


def test_coax_dfm_2d_locknut_cul_de_sac_probe_ligament_and_diel_split() -> None:
    params = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=10.0,
        cavity_height_mm=16.0,
        rod_diameter_mm=3.5,
        rod_lengths_mm=(12.0, 12.0, 12.0, 12.0),
        iris_widths_mm=(4.5, 4.5, 4.5),
        iris_thickness_mm=1.2,
        tap_heights_mm=(4.0, 4.0),
        tuning_screw_diameter_mm=4.0,  # large M4 screw inside 10 mm cavity -> tight ligament
        tuning_screw_depths_mm=(0.15, 0.15, 0.15, 0.15),
        cross_iris=((0, 3, 2.5),),
        negative_cross_pairs=((0, 3),),
        cross_coupling_style="capacitive_probe",
        cross_probe_pens_mm=((0, 3, 3.1),),
        top_diel_enabled=True,
        top_diel_er=9.8,
        top_diel_od_mm=8.5,
        top_diel_id_mm=5.0,
        top_diel_thickness_mm=3.75,  # leaves 0.25 mm air gap (< 0.30 mm -> restricted!)
    )
    rep = evaluate_coax_dfm_rules(params)
    cats = {r["category"]: r for r in rep["rules"]}
    assert "locknut_wrench_spacing" in cats
    assert "screw_bore_wall_ligament" in cats
    assert cats["ceramic_air_gap_sensitivity"]["severity"] == "restricted"
    assert "cross_probe_post_gap" in cats

    # Also verify prohibited bore ligament when screw is huge relative to cavity width
    tight_bore = CoaxialCavity3DParams(
        order=4,
        cavity_width_mm=8.0,
        cavity_height_mm=16.0,
        rod_diameter_mm=2.5,
        rod_lengths_mm=(12.0, 12.0, 12.0, 12.0),
        iris_widths_mm=(4.5, 4.5, 4.5),
        iris_thickness_mm=1.2,
        tap_heights_mm=(4.0, 4.0),
        tuning_screw_diameter_mm=7.4,  # leaves 0.30 mm < 0.45 mm ligament -> prohibited!
        tuning_screw_depths_mm=(1.0, 1.0, 1.0, 1.0),
    )
    rep_tb = evaluate_coax_dfm_rules(tight_bore)
    cats_tb = {r["category"]: r for r in rep_tb["rules"]}
    assert cats_tb["screw_bore_wall_ligament"]["severity"] == "prohibited"


def test_pcb_siw_and_waveguide_dfm_rules() -> None:
    # 1. Separate min_trace vs min_gap overrides + drill vs aspect + annular ring + dielectric box mode
    ms_dfm = evaluate_microstrip_dfm_rules(
        strip_widths_mm=[0.12],
        gaps_mm=[0.16],
        substrate_height_mm=0.508,
        er=10.2,
        center_freq_mhz=6000.0,
        bandwidth_mhz=400.0,
        ground_via_diameter_mm=0.12,  # below 0.15 mm min_drill -> DFM-PCB-04A prohibited!
        ground_via_pad_diameter_mm=0.20,  # annular ring 0.04 mm < 0.05 mm -> DFM-PCB-06 prohibited!
        enclosure_width_mm=16.0,
        enclosure_height_mm=4.0,
        process_tier="rf_precision_pcb",
        min_gap_mm_override=0.15,
        min_trace_mm_override=0.10,
    )
    by_id = {r["rule_id"]: r for r in ms_dfm["rules"]}
    assert by_id["DFM-PCB-01"]["severity"] == "warning"  # uses min_trace=0.10, NOT 0.15!
    assert by_id["DFM-PCB-02"]["severity"] == "warning"  # uses min_gap=0.15
    assert by_id["DFM-PCB-04A"]["severity"] == "prohibited"
    assert by_id["DFM-PCB-06"]["severity"] == "prohibited"
    assert "DFM-PCB-05" in by_id

    # 2. SIW drill vs aspect separated + annular ring
    siw_dfm = evaluate_siw_dfm_rules(
        cavity_span_mm=6.0,
        via_diameter_mm=0.12,
        via_pitch_mm=0.35,
        substrate_height_mm=0.254,
        er=2.2,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1000.0,
        process_tier="rf_precision_pcb",
    )
    siw_ids = {r["rule_id"]: r for r in siw_dfm["rules"]}
    assert siw_ids["DFM-SIW-04A"]["severity"] == "prohibited"
    assert siw_ids["DFM-SIW-04"]["severity"] == "pass"
    assert "DFM-SIW-09" in siw_ids

    # 3. Waveguide CNC DFM (rectangular + circular)
    wg_bad = evaluate_waveguide_dfm_rules(
        filter_kind="waveguide_iris",
        wall_thickness_mm=1.2,
        iris_thickness_mm=0.3,
        a_mm=22.86,
        b_mm=10.16,
        iris_widths_mm=[0.35, 6.0, 22.4],
    )
    assert wg_bad["status"] == "prohibited"
    assert wg_bad["prohibited_count"] >= 3

    cwg_ok = evaluate_waveguide_dfm_rules(
        filter_kind="waveguide_circular",
        wall_thickness_mm=3.5,
        iris_thickness_mm=1.5,
        diameter_mm=20.0,
        iris_diameters_mm=[9.0, 6.5, 9.0],
    )
    assert cwg_ok["status"] == "pass"


def test_multifamily_power_handling_and_thermal_drift() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix

    # Waveguide TE101 vs Coax top-dielectric vs SIW
    p_coax = compute_power_handling(
        cm, center_freq_mhz=2400.0, bandwidth_mhz=100.0, resonator_gap_mm=3.0, filter_kind="coaxial_cavity"
    )
    p_coax_td = compute_power_handling(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        resonator_gap_mm=3.0,
        filter_kind="coaxial_cavity",
        top_diel_thickness_mm=2.0,
        top_diel_er=9.8,
    )
    # Ceramic reduces effective gap from 3.0 mm to 1.0 + 2.0/9.8 = 1.204 mm -> higher E-field in air gap
    assert p_coax_td.peak_efield_v_per_m_at_1w > 2.0 * p_coax.peak_efield_v_per_m_at_1w

    p_wg = compute_power_handling(
        cm,
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        filter_kind="waveguide_iris",
        waveguide_a_mm=22.86,
        waveguide_b_mm=10.16,
        cavity_length_mm=18.0,
    )
    assert p_wg.resonator_gap_mm == 10.16
    assert p_wg.estimated_air_breakdown_power_w > 1000.0

    p_cwg = compute_power_handling(
        cm,
        center_freq_mhz=12000.0,
        bandwidth_mhz=300.0,
        filter_kind="waveguide_circular",
        radius_mm=9.5,
        cavity_length_mm=15.0,
    )
    assert p_cwg.resonator_gap_mm == 19.0
    assert p_cwg.estimated_air_breakdown_power_w > 1000.0

    # DR ceramic tau_f thermal drift: negative tau_f + positive housing CTE -> near-zero net drift!
    th_dr = compute_thermal_drift(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        cte_ppm_per_c=23.6,
        delta_temp_c=50.0,
        filter_kind="dielectric_resonator",
        ceramic_tau_f_ppm_per_c=2.8,
    )
    assert abs(th_dr.cte_ppm_per_c) < 1.0


def test_wideband_spurious_bandstop_diplexer_cwg_and_dr() -> None:
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix

    # 1. Bandstop notch MUST have ~0 dB passband away from f0 and deep notches at f0 and 3*f0
    bs = analyze_wideband_spurious(
        cm,
        filter_kind="bandstop_notch",
        filter_type="bandstop",
        center_freq_mhz=2000.0,
        bandwidth_mhz=80.0,
        max_freq_mult=4.0,
    )
    pb_away = bs.s21_db[(bs.freq_mhz >= 1200.0) & (bs.freq_mhz <= 1600.0)]
    notch_f0 = float(np.min(bs.s21_db[np.abs(bs.freq_mhz - 2000.0) <= 60.0]))
    notch_3f0 = float(np.min(bs.s21_db[np.abs(bs.freq_mhz - 6000.0) <= 120.0]))
    assert float(np.median(pb_away)) > -1.5
    assert notch_f0 < -20.0
    assert notch_3f0 < -15.0

    # 2. Diplexer manifold highlights Ch2 passband & Ch1 harmonic overlap
    dpx_sp = analyze_wideband_spurious(
        cm,
        filter_kind="diplexer_manifold",
        center_freq_mhz=1950.0,
        bandwidth_mhz=60.0,
        ch2_center_freq_mhz=2140.0,
        ch2_bandwidth_mhz=60.0,
        max_freq_mult=4.0,
    )
    assert any("Ch2" in m.mode_name for m in dpx_sp.spurious_modes)

    # 3. Circular waveguide respects explicit radius_mm
    cwg_sp = analyze_wideband_spurious(
        cm,
        filter_kind="waveguide_circular",
        center_freq_mhz=10000.0,
        bandwidth_mhz=300.0,
        radius_mm=10.5,
        max_freq_mult=3.0,
    )
    fc11_exp = (1.8412 * 299792.458) / (2.0 * np.pi * 10.5)
    tm01 = next(m for m in cwg_sp.spurious_modes if "TM01" in m.mode_name)
    assert abs(tm01.freq_mhz - fc11_exp * (2.4048 / 1.8412)) < 2.0


def test_release_pack_diplexer_s3p_dr_bom_and_workspace_revision_diff(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RF_PROJECTS_DIR", str(tmp_path))

    # 1. Diplexer release pack emits .s3p + BOM/CSV + reliability/bench HTML sections
    z_bytes, manifest = build_release_pack_zip(
        project_name="dpx_demo",
        filter_kind="diplexer_manifold",
        spec={"order": 4, "center_freq_mhz": 1950.0, "bandwidth_mhz": 60.0, "return_loss_db": 20.0},
        geometry_payload={
            "ch1_order": 4,
            "ch1_center_freq_mhz": 1950.0,
            "ch1_bandwidth_mhz": 60.0,
            "ch2_order": 4,
            "ch2_center_freq_mhz": 2140.0,
            "ch2_bandwidth_mhz": 60.0,
        },
        reliability_summary={"击穿功率 (大气)": "420 W", "温漂 (ΔT=50°C)": "-2.1 MHz"},
        bench_summary={"CME RMSE": "0.0042", "CAT 最佳 RL": "22.4 dB"},
    )
    with zipfile.ZipFile(io.BytesIO(z_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "05_Touchstone/dpx_demo.s3p" in names
        assert "04_BOM_CNC_CSV/diplexer_manifold_bom.md" in names
        assert "04_BOM_CNC_CSV/diplexer_manifold_dimensions.csv" in names
        html_txt = zf.read("01_Design_Report.html").decode("utf-8")
        assert "420 W" in html_txt
        assert "22.4 dB" in html_txt
    assert manifest["file_count"] >= 6

    # 2. Workspace persistence of planar_asm_converged, Stage 5 caches, extended artifacts & revision diff
    save_managed_project(
        "rev_diff_test",
        {
            "name": "RevDiffTest",
            "structure": {
                "spec": {"order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0, "return_loss_db": 20.0},
                "cavity_config": {"filterKind": "siw_cavity", "substrateEr": 2.2, "substrateHeightMm": 0.254},
            },
            "data": {
                "planar_asm_converged": {"filter_kind": "siw_cavity", "best_rl_db": 18.5, "best_vars_mm": {"cav_w": 7.1}},
                "spurious_analysis": {"first_spurious_mhz": 18200.0},
            },
        },
        artifacts={"top_soldermask.gts": "G04 test*", "blueprint_2d.svg": "<svg/>"},
    )
    snapshot_project_revision("rev_diff_test", "rev_a", note="initial")
    loaded = load_managed_project("rev_diff_test")
    assert loaded["manifest"]["summary"]["has_asm"] is True
    assert "top_soldermask.gts" in loaded["manifest"]["structure_files"]
    assert "blueprint_2d.svg" in loaded["manifest"]["structure_files"]
    assert loaded["data"]["spurious_analysis"]["first_spurious_mhz"] == 18200.0

    save_managed_project(
        "rev_diff_test",
        {
            "name": "RevDiffTest",
            "structure": {
                "spec": {"order": 4, "center_freq_mhz": 10100.0, "bandwidth_mhz": 420.0, "return_loss_db": 20.0},
                "cavity_config": {"filterKind": "siw_cavity", "substrateEr": 2.2, "substrateHeightMm": 0.254},
            },
            "data": {
                "planar_asm_converged": {"filter_kind": "siw_cavity", "best_rl_db": 22.1, "best_vars_mm": {"cav_w": 7.05}},
            },
        },
    )
    snapshot_project_revision("rev_diff_test", "rev_b", note="tuned")
    diff = diff_project_revisions("rev_diff_test", "rev_a", "rev_b")
    changed_params = {d["param"] for d in diff["param_diffs"] if d["changed"]}
    assert "spec:f0_MHz" in changed_params
    assert "var:cav_w" in changed_params
