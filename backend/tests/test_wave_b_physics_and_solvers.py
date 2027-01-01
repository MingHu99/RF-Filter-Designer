"""Wave B regressions for deterministic physics, coax self-calibration, OOF rescue, and mmWave probes."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest

from app.core.dimension import (
    simulate_single_resonator_unit,
)
from app.core.dimension_waveguide import synthesize_circular_waveguide_filter
from app.core.dr_bandstop_synth import (
    synthesize_bandstop_notch_filter,
    synthesize_dr_filter,
)
from app.core.opt_calibration import build_initial_physical_design
from app.core.synth import synthesize_coupling_matrix
from app.schemas import Geometry3DRequest
from app.services.geometry_resolver import resolve_geometry_payload
from app.services.hfss_auto_asm_eval import (
    _estimate_oof_resonance_mhz,
    _estimate_oof_resonance_with_confidence,
    _evaluate_s2p_metrics,
)
from app.services.touchstone import export_raw_s2p_string
from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.coax_native_hfss_spec import (
    extract_coaxial_port_planes,
    extract_native_coax_hfss_spec,
)
from bridge_em.coax_subassemblies_cross import (
    CROSS_PROBE_MATERIAL,
    _resolve_mmwave_cross_probe_dims,
)
from bridge_em.dxf_export import export_dxf_string
from bridge_em.gerber_export import export_pcb_gerber_bundle
from bridge_em.hfss_scripts_opensource import build_openems_palace_bundle
from bridge_em.model_factory import (
    build_coax_params_from_payload,
    build_model_from_payload,
)
from bridge_em.opensource_runner import (
    _discover_s2p_text,
    convert_palace_csv_to_s2p,
)
from bridge_em.primitives_3d import (
    BoxPrimitive3D,
    CylinderPrimitive3D,
    PolygonPrismPrimitive3D,
)


@pytest.fixture()
def workspace_tmp_dir() -> Path:
    """Workspace-local scratch directory on G: drive (never writes to C:)."""
    base = Path(__file__).resolve().parent / "_tmp_wave_b_work"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Circular Waveguide Auto-Corrected Radius Retention
# ---------------------------------------------------------------------------


def test_circular_waveguide_retains_cutoff_corrected_radius_in_dual_mode():
    """N=4, 2400 MHz, radius=30mm dual-mode retains TE11-corrected radius and builds 3D model."""
    cwg_synth = synthesize_circular_waveguide_filter(
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        radius_mm=30.0,
        dual_mode=True,
    )
    assert cwg_synth["radius_auto_corrected"] is True
    assert cwg_synth["requested_radius_mm"] == pytest.approx(30.0)
    assert cwg_synth["radius_mm"] > 40.0
    assert cwg_synth["warnings"]

    req = Geometry3DRequest(
        filter_kind="waveguide_circular",
        order=4,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        return_loss_db=20.0,
        radius_mm=30.0,
        dual_mode=True,
    )
    payload = resolve_geometry_payload(req)

    assert payload["radius_mm"] == pytest.approx(cwg_synth["radius_mm"], rel=1e-6)
    assert payload["requested_radius_mm"] == pytest.approx(30.0)
    assert payload["radius_auto_corrected"] is True
    assert payload["radius_correction_warning"] is not None
    assert any("TE11" in w for w in payload["warnings"])
    assert payload["metadata"]["radius_auto_corrected"] is True

    R = float(payload["radius_mm"])
    for d_mm in payload["iris_diameters_mm"]:
        assert 0.08 * R <= float(d_mm) <= 2.0 * R - 0.10

    model = build_model_from_payload(payload)
    assert len(model.parts) >= 4
    assert model.metadata["radius_mm"] == pytest.approx(R, rel=1e-5)


def test_circular_waveguide_preserves_valid_user_radius_without_warning():
    req = Geometry3DRequest(
        filter_kind="waveguide_circular",
        order=4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=150.0,
        return_loss_db=20.0,
        radius_mm=11.5,
        dual_mode=True,
    )
    payload = resolve_geometry_payload(req)
    assert payload["radius_mm"] == pytest.approx(11.5)
    assert payload["radius_auto_corrected"] is False
    assert payload.get("radius_correction_warning") is None
    assert payload["warnings"] == []


# ---------------------------------------------------------------------------
# 2. TE01d Dielectric Resonator No Silent Fallback to All-Pole Inline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("order", "zeros", "expected_edge"),
    [
        (3, [1.5j], "(1, 3)"),
        (5, [-1.5j, 1.5j], "(1, 3)"),
    ],
)
def test_dr_rejects_unsupported_ct_cross_couplings_without_silent_inline_fallback(
    order: int,
    zeros: list[complex],
    expected_edge: str,
):
    synth = synthesize_coupling_matrix(order, 20.0, zeros, "ct")
    assert synth.target_met

    with pytest.raises(ValueError, match="unsupported cross-coupling edge") as exc_core:
        synthesize_dr_filter(
            synth.matrix,
            center_freq_mhz=3500.0,
            bandwidth_mhz=40.0,
        )
    assert expected_edge in str(exc_core.value)

    req = Geometry3DRequest(
        filter_kind="dielectric_resonator",
        order=order,
        center_freq_mhz=3500.0,
        bandwidth_mhz=40.0,
        return_loss_db=20.0,
        matrix=synth.matrix.matrix.tolist(),
    )
    with pytest.raises(ValueError, match="unsupported cross-coupling edge") as exc_res:
        resolve_geometry_payload(req)
    assert expected_edge in str(exc_res.value)


def test_dr_supports_even_order_cq_and_all_pole_inline():
    cq_synth = synthesize_coupling_matrix(4, 20.0, [-1.6j, 1.6j], "cq")
    req_cq = Geometry3DRequest(
        filter_kind="dielectric_resonator",
        order=4,
        center_freq_mhz=3500.0,
        bandwidth_mhz=40.0,
        return_loss_db=20.0,
        matrix=cq_synth.matrix.matrix.tolist(),
    )
    payload_cq = resolve_geometry_payload(req_cq)
    assert len(payload_cq["cross_iris"]) == 1
    model_cq = build_model_from_payload(payload_cq)
    assert model_cq.metadata["layout"] == "u_folded"
    assert any("cross_iris" in p.id for p in model_cq.parts)

    req_inline = Geometry3DRequest(
        filter_kind="dielectric_resonator",
        order=3,
        center_freq_mhz=3500.0,
        bandwidth_mhz=40.0,
        return_loss_db=20.0,
    )
    payload_inline = resolve_geometry_payload(req_inline)
    assert payload_inline.get("cross_iris", []) == []
    model_inline = build_model_from_payload(payload_inline)
    assert not any("cross_iris" in p.id for p in model_inline.parts)


# ---------------------------------------------------------------------------
# 3. Palace Dual-Mode 4-Port .s4p Conversion & Discovery
# ---------------------------------------------------------------------------


def test_palace_4port_csv_converts_to_s4p_with_dual_mode_mapping(workspace_tmp_dir: Path):
    post_dir = workspace_tmp_dir / "postpro"
    post_dir.mkdir(parents=True, exist_ok=True)
    csv_path = post_dir / "port-S.csv"

    header_cols = ["f (GHz)"]
    for r in range(1, 5):
        for c in range(1, 5):
            header_cols.append(f"|S[{r}][{c}]| (dB)")
            header_cols.append(f"arg(S[{r}][{c}]) (deg.)")

    rows_txt = [", ".join(header_cols)]
    freqs_ghz = [9.95, 10.00, 10.05]
    for idx_f, fg in enumerate(freqs_ghz):
        vals = [f"{fg:.6f}"]
        for r in range(1, 5):
            for c in range(1, 5):
                if r == c:
                    mag_db, ang_deg = -26.0, 0.0
                elif (r, c) in ((3, 1), (1, 3), (4, 2), (2, 4)):
                    # Co-polar transmission S31 / S42 (strictly passive lossy 4-port)
                    mag_db, ang_deg = -1.0, -90.0
                elif (r, c) in ((2, 1), (1, 2), (4, 3), (3, 4)):
                    # Cross-polar input/output leakage S21 / S43
                    mag_db, ang_deg = -38.0, 90.0
                else:
                    # Cross-polar transfer S41 / S32
                    mag_db, ang_deg = -32.0, -90.0
                vals.append(f"{mag_db:.4f}")
                vals.append(f"{ang_deg:.4f}")
        rows_txt.append(", ".join(vals))
    csv_path.write_text("\n".join(rows_txt) + "\n", encoding="utf-8")

    req_cwg = Geometry3DRequest(
        filter_kind="waveguide_circular",
        order=4,
        center_freq_mhz=10000.0,
        bandwidth_mhz=150.0,
        return_loss_db=20.0,
        radius_mm=11.5,
        dual_mode=True,
    )
    cwg_model = build_model_from_payload(resolve_geometry_payload(req_cwg))
    bundle = build_openems_palace_bundle(
        "waveguide_circular",
        10000.0,
        150.0,
        bbox_min_mm=cwg_model.bounding_box_min,
        bbox_max_mm=cwg_model.bounding_box_max,
        dual_mode=True,
    )
    palace_meta = bundle["palace_meta"]
    assert palace_meta["num_ports"] == 4
    assert palace_meta["touchstone_ext"] == ".s4p"
    port_mode_map = palace_meta["port_mode_map"]
    assert port_mode_map is not None
    assert port_mode_map["port_count"] == 4
    assert port_mode_map["co_polar_transmission"] == ["S31", "S42"]
    assert port_mode_map["cross_polar_leakage"] == ["S21", "S43"]

    quality: dict[str, object] = {}
    s4p_text = convert_palace_csv_to_s2p(
        csv_path,
        workspace_tmp_dir / "palace_em_result.s2p",
        quality_out=quality,
        port_mode_map=port_mode_map,
    )
    assert s4p_text
    assert quality["port_count"] == 4
    assert quality["status"] == "complete"
    assert quality["port_mode_map"]["co_polar_transmission"] == ["S31", "S42"]  # type: ignore[index]

    s4p_file = workspace_tmp_dir / "palace_em_result.s4p"
    assert s4p_file.is_file()
    assert not (workspace_tmp_dir / "palace_em_result.s3p").exists()
    assert (workspace_tmp_dir / "palace_port_map.json").is_file()

    saved_map = json.loads((workspace_tmp_dir / "palace_port_map.json").read_text(encoding="utf-8"))
    assert saved_map["port_count"] == 4
    assert saved_map["co_polar_transmission"] == ["S31", "S42"]

    assert "Co-polar transmission: S31, S42" in s4p_text
    assert "Cross-polar reflection/leakage: S21, S43" in s4p_text
    assert "# MHz S DB R 50" in s4p_text
    data_lines = [
        ln.strip()
        for ln in s4p_text.splitlines()
        if ln.strip() and not ln.lstrip().startswith(("!", "#"))
    ]
    # Touchstone v1.0 4-port: 4 lines per frequency point (4 dB/deg pairs per line)
    assert len(data_lines) == 4 * len(freqs_ghz)
    row1_nums = [float(t) for t in data_lines[0].split()]
    row3_nums = [float(t) for t in data_lines[2].split()]
    assert row1_nums[0] == pytest.approx(9950.0)
    # Row 1 has freq(MHz), S11_dB, S11_deg, S12_dB(-38), S12_deg, S13_dB(-1), S13_deg, S14_dB, S14_deg
    assert row1_nums[3] == pytest.approx(-38.0, abs=1e-3)
    assert row3_nums[0] == pytest.approx(-1.0, abs=1e-3)

    discovered = _discover_s2p_text(workspace_tmp_dir)
    assert discovered == ("palace_em_result.s4p", s4p_text)


# ---------------------------------------------------------------------------
# 4. Microstrip Bandstop Narrowband 125-Ohm Saturation & 3D Distinguishability
# ---------------------------------------------------------------------------


def test_microstrip_bandstop_narrowband_saturation_diagnostics_and_distinct_3d_geometry():
    s50 = synthesize_bandstop_notch_filter(
        order=4,
        center_freq_mhz=2400.0,
        stopband_bw_mhz=50.0,
    )
    s100 = synthesize_bandstop_notch_filter(
        order=4,
        center_freq_mhz=2400.0,
        stopband_bw_mhz=100.0,
    )
    for res in (s50, s100):
        assert res["microstrip_stub_saturated"] is True
        assert res["impedance_saturated"] is True
        assert res["saturated_stub_indices"] == [1, 2, 3, 4]
        assert res["min_realizable_direct_stub_bw_mhz"] > 100.0
        assert any("125.0" in w or "125" in w for w in res["warnings"])

    p50 = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="bandstop_notch",
            implementation_style="microstrip_stub",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=50.0,
            stopband_bw_mhz=50.0,
        )
    )
    p100 = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="bandstop_notch",
            implementation_style="microstrip_stub",
            order=4,
            center_freq_mhz=2400.0,
            bandwidth_mhz=100.0,
            stopband_bw_mhz=100.0,
        )
    )
    assert p50["microstrip_stub_saturated"] is True
    assert p100["microstrip_stub_saturated"] is True
    assert p50["warnings"] and p100["warnings"]

    m50 = build_model_from_payload(p50)
    m100 = build_model_from_payload(p100)
    assert m50.metadata["microstrip_stub_saturated"] is True
    assert m100.metadata["microstrip_stub_saturated"] is True
    assert all(g > 0.0 for g in m50.metadata["stub_coupling_gaps_mm"])
    assert all(g > 0.0 for g in m100.metadata["stub_coupling_gaps_mm"])
    assert m50.metadata["stub_coupling_pad_widths_mm"] != m100.metadata["stub_coupling_pad_widths_mm"]
    assert m50.metadata["stub_lengths_mm"] != m100.metadata["stub_lengths_mm"]

    stubs_50 = [p for p in m50.parts if p.id.startswith("bs_ms_stub_")]
    stubs_100 = [p for p in m100.parts if p.id.startswith("bs_ms_stub_")]
    assert len(stubs_50) == 4 and len(stubs_100) == 4
    for sp50, sp100 in zip(stubs_50, stubs_100, strict=True):
        prim50 = sp50.primitives[0]
        prim100 = sp100.primitives[0]
        assert isinstance(prim50, PolygonPrismPrimitive3D)
        assert isinstance(prim100, PolygonPrismPrimitive3D)
        assert prim50.points_xy != prim100.points_xy
        assert not np.allclose(sp50.vertices, sp100.vertices)

    # Verify 2D PCB manufacturing exports (DXF + Gerber) handle polygon T-head stubs cleanly
    dxf_50 = export_dxf_string(m50)
    dxf_100 = export_dxf_string(m100)
    assert dxf_50 != dxf_100
    gerbers_50 = export_pcb_gerber_bundle(m50)
    gerbers_100 = export_pcb_gerber_bundle(m100)
    assert "top_copper.gtl" in gerbers_50["files"]
    assert gerbers_50["files"]["top_copper.gtl"] != gerbers_100["files"]["top_copper.gtl"]


def test_microstrip_bandstop_wideband_unsaturated_uses_direct_shunt_stubs():
    p_wide = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="bandstop_notch",
            implementation_style="microstrip_stub",
            order=3,
            return_loss_db=10.0,
            center_freq_mhz=2400.0,
            bandwidth_mhz=1250.0,
            stopband_bw_mhz=1250.0,
        )
    )
    assert p_wide["microstrip_stub_saturated"] is False
    assert p_wide["warnings"] == []
    m_wide = build_model_from_payload(p_wide)
    assert m_wide.metadata["microstrip_stub_saturated"] is False
    assert all(g == 0.0 for g in m_wide.metadata["stub_coupling_gaps_mm"])
    stubs_wide = [p for p in m_wide.parts if p.id.startswith("bs_ms_stub_")]
    assert len(stubs_wide) == 3
    assert all(isinstance(sp.primitives[0], BoxPrimitive3D) for sp in stubs_wide)


# ---------------------------------------------------------------------------
# 5A. Coaxial Screwless Initial-Value Self-Consistency (< 0.1% Error)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cav_w_mm", [16.0, 24.0, 32.0, 40.0])
def test_coaxial_square_cavities_zero_screw_resonance_roundtrip_under_0_1_percent(
    cav_w_mm: float,
):
    f0_mhz = 2400.0
    bw_mhz = 80.0
    cm = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix

    design = build_initial_physical_design(
        cm,
        filter_kind="coaxial_cavity",
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        cavity_width_mm=cav_w_mm,
        cross_section="square",
        cavity_corner_radius_mm=0.0,
        tuning_screw_depths_mm=(0.0, 0.0, 0.0, 0.0),
    )
    for rl in design.resonator_lengths_mm:
        unit = simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=cav_w_mm,
            inner_diameter_mm=float(design.rod_diameter_mm),
            rod_length_mm=float(rl),
            cavity_height_mm=float(design.cavity_height_mm),
            cross_section="square",
            cavity_corner_radius_mm=0.0,
            tuning_screw_depth_mm=0.0,
        )
        rel_err_pct = 100.0 * abs(float(unit.f_res_mhz) - f0_mhz) / f0_mhz
        assert rel_err_pct < 0.1, (
            f"Square {cav_w_mm}mm cavity build_initial_physical_design f0={unit.f_res_mhz:.2f} MHz "
            f"(err={rel_err_pct:.4f}%)"
        )

    payload = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=f0_mhz,
            bandwidth_mhz=bw_mhz,
            return_loss_db=20.0,
            matrix=cm.matrix.tolist(),
            cavity_width_mm=cav_w_mm,
            cross_section="square",
            cavity_corner_radius_mm=0.0,
            tuning_screw_depths_mm=[0.0, 0.0, 0.0, 0.0],
        )
    )
    for rl in payload["rod_lengths_mm"]:
        unit = simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=cav_w_mm,
            inner_diameter_mm=float(payload["rod_diameter_mm"]),
            rod_length_mm=float(rl),
            cavity_height_mm=float(payload["cavity_height_mm"]),
            cross_section="square",
            cavity_corner_radius_mm=0.0,
            tuning_screw_depth_mm=0.0,
        )
        rel_err_pct = 100.0 * abs(float(unit.f_res_mhz) - f0_mhz) / f0_mhz
        assert rel_err_pct < 0.1, (
            f"Square {cav_w_mm}mm cavity resolve_geometry_payload f0={unit.f_res_mhz:.2f} MHz "
            f"(err={rel_err_pct:.4f}%)"
        )


@pytest.mark.parametrize(
    ("cross_section", "corner_r"),
    [
        ("circular", 0.0),
        ("square", 4.5),
    ],
)
def test_coaxial_cross_section_and_corner_fillet_roundtrip_consistency(
    cross_section: str,
    corner_r: float,
):
    f0_mhz = 2400.0
    cav_w_mm = 24.0
    cm = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix
    payload = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=f0_mhz,
            bandwidth_mhz=80.0,
            return_loss_db=20.0,
            matrix=cm.matrix.tolist(),
            cavity_width_mm=cav_w_mm,
            cross_section=cross_section,
            cavity_corner_radius_mm=corner_r,
            tuning_screw_depths_mm=[0.0, 0.0, 0.0, 0.0],
        )
    )
    for rl in payload["rod_lengths_mm"]:
        unit = simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=cav_w_mm,
            inner_diameter_mm=float(payload["rod_diameter_mm"]),
            rod_length_mm=float(rl),
            cavity_height_mm=float(payload["cavity_height_mm"]),
            cross_section=cross_section,
            cavity_corner_radius_mm=corner_r,
            tuning_screw_depth_mm=0.0,
        )
        assert 100.0 * abs(float(unit.f_res_mhz) - f0_mhz) / f0_mhz < 0.1


def test_coaxial_default_screw_reserve_recalibrates_rods_self_consistently():
    f0_mhz = 2400.0
    cm = synthesize_coupling_matrix(4, 20.0, [], "inline").matrix
    payload = resolve_geometry_payload(
        Geometry3DRequest(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=f0_mhz,
            bandwidth_mhz=80.0,
            return_loss_db=20.0,
            matrix=cm.matrix.tolist(),
            cavity_width_mm=24.0,
            cross_section="square",
        )
    )
    for rl, sd in zip(payload["rod_lengths_mm"], payload["tuning_screw_depths_mm"], strict=True):
        assert float(sd) > 0.0
        unit = simulate_single_resonator_unit(
            "coaxial",
            outer_diameter_mm=24.0,
            inner_diameter_mm=float(payload["rod_diameter_mm"]),
            rod_length_mm=float(rl),
            cavity_height_mm=float(payload["cavity_height_mm"]),
            cross_section="square",
            tuning_screw_depth_mm=float(sd),
        )
        assert 100.0 * abs(float(unit.f_res_mhz) - f0_mhz) / f0_mhz < 0.1


# ---------------------------------------------------------------------------
# 5B. HFSS Large-Detuning OOF Passband Island Selection & Low-Confidence Guard
# ---------------------------------------------------------------------------


def test_oof_3db_passband_estimator_selects_main_island_over_spurious_double_peak():
    """Double-peaked S21 trace must not average across the stopband valley."""
    freq_mhz = np.linspace(2100.0, 2700.0, 601)
    # Main 55-MHz wide passband centered at 2540 MHz (peak -0.5 dB)
    # Spurious narrow spike centered at 2220 MHz (peak -2.0 dB, width ~5 MHz)
    main_mag = 10.0 ** (-0.5 / 20.0) / np.sqrt(1.0 + ((freq_mhz - 2540.0) / 27.5) ** 8)
    spur_mag = 10.0 ** (-2.0 / 20.0) / np.sqrt(1.0 + ((freq_mhz - 2220.0) / 2.5) ** 6)
    noise_floor = np.full_like(freq_mhz, 10.0 ** (-55.0 / 20.0))
    s21_mag = np.maximum(np.maximum(main_mag, spur_mag), noise_floor)
    phase = -0.04 * (freq_mhz - 2540.0)
    s21 = s21_mag * np.exp(1j * phase)
    s11_mag = np.sqrt(np.clip(1.0 - s21_mag**2, 1e-4, 1.0))
    s11 = s11_mag * np.exp(-1j * 0.02 * (freq_mhz - 2540.0))

    s2p_text = export_raw_s2p_string(freq_mhz, s11, s21, s11)
    metrics = _evaluate_s2p_metrics(s2p_text, center_freq_mhz=2400.0, bandwidth_mhz=50.0)

    # Without contiguous island grouping, 0.5*(2220 + 2540) = 2380 MHz (in the -55 dB valley!).
    assert abs(float(metrics["f_mid_mhz"]) - 2540.0) < 3.0
    assert 48.0 <= float(metrics["bw3_mhz"]) <= 62.0

    f_est, conf, _method = _estimate_oof_resonance_with_confidence(
        freq_mhz, s11, s21, 2400.0, 50.0
    )
    assert f_est is not None and conf >= 0.70
    assert abs(f_est - 2540.0) < 3.0
    assert abs(_estimate_oof_resonance_mhz(freq_mhz, s11, s21, 2400.0, 50.0) - 2540.0) < 3.0


def test_oof_estimator_rejects_weak_flat_low_confidence_trace_without_blind_pull():
    """Weak flat trace must return (None, 0.0) so ASM never forces df = -0.75 * BW."""
    freq_mhz = np.linspace(2200.0, 2600.0, 401)
    s21 = (10.0 ** (-62.0 / 20.0)) * np.exp(-1j * 0.0002 * (freq_mhz - 2400.0))
    s11 = (10.0 ** (-0.01 / 20.0)) * np.exp(-1j * 0.0001 * (freq_mhz - 2400.0))

    f_est, conf, method = _estimate_oof_resonance_with_confidence(
        freq_mhz, s11, s21, center_freq_mhz=2400.0, bandwidth_mhz=80.0
    )
    assert f_est is None
    assert conf == 0.0
    assert method == "low_confidence"
    # Legacy float wrapper returns center_freq_mhz (df = 0.0, never -0.75 * BW)
    assert _estimate_oof_resonance_mhz(freq_mhz, s11, s21, 2400.0, 80.0) == pytest.approx(2400.0)


# ---------------------------------------------------------------------------
# 5C. mmWave Capacitive Cross-Coupling Probe CAD / HFSS Unification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("topology", "order", "zeros"),
    [
        ("box", 4, [1.6j]),
        ("ct", 3, [-1.5j]),
    ],
)
def test_mmwave_cross_probe_unifies_cad_and_hfss_dimensions_and_material(
    topology: str,
    order: int,
    zeros: list[complex],
):
    synth = synthesize_coupling_matrix(order, 20.0, zeros, topology)
    assert synth.target_met

    req = Geometry3DRequest(
        filter_kind="coaxial_cavity",
        order=order,
        center_freq_mhz=50000.0,
        bandwidth_mhz=1500.0,
        return_loss_db=20.0,
        cavity_width_mm=2.2,
        cavity_height_mm=1.8,
        rod_diameter_mm=0.72,
        wall_thickness_mm=0.8,
        iris_thickness_mm=0.35,
        tuning_screw_diameter_mm=0.8,
        iris_screw_diameter_mm=0.8,
        feedthrough_preset="bead_020_mmwave",
        tap_arm_width_mm=0.35,
        tap_arm_thickness_mm=0.25,
        tap_wall_clearance_mm=0.20,
        matrix=synth.matrix.matrix.tolist(),
        cross_coupling_style="capacitive_probe",
        tuning_screw_depths_mm=[0.0] * order,
    )
    payload = resolve_geometry_payload(req)
    coax_params = build_coax_params_from_payload(payload)
    cad_model = build_model_from_payload(payload)
    hfss_spec = extract_native_coax_hfss_spec(coax_params, half_symmetry=False)

    cad_probes = [p for p in cad_model.parts if p.id.startswith("cross_probe_")]
    assert len(cad_probes) >= 1
    assert len(hfss_spec["cross_probes"]) == len(cad_probes)

    for p_cad in cad_probes:
        assert p_cad.material == CROSS_PROBE_MATERIAL == "copper"
        cyl = p_cad.primitives[0]
        assert isinstance(cyl, CylinderPrimitive3D)
        # Must scale proportionally for 2.2 x 1.8 mm mmWave cavity (< old 0.35 mm floor!)
        assert 0.03 <= cyl.radius < 0.35

    for cp in hfss_spec["cross_probes"]:
        ci, cj = int(cp["ci"]), int(cp["cj"])
        w_span = (
            max(0.25, 0.5 * (coax_params.cavity_width_mm - coax_params.iris_thickness_mm))
            if (topology == "ct" and str(cp.get("axis", "Y")).upper() == "Y")
            else coax_params.cavity_width_mm
        )
        r_bush_exp, r_probe_exp, r_hole_exp, z_probe_exp, z_slot_exp = (
            _resolve_mmwave_cross_probe_dims(
                w_span,
                coax_params.cavity_height_mm,
                coax_params.rod_lengths_mm[ci],
                coax_params.rod_lengths_mm[cj],
            )
        )
        assert cp["material"] == "copper"
        assert cp["r_bush"] == pytest.approx(round(r_bush_exp, 4))
        assert cp["r_probe"] == pytest.approx(round(r_probe_exp, 4))
        assert cp["r_probe_hole"] == pytest.approx(round(r_hole_exp, 4))
        assert cp["cz"] == pytest.approx(round(z_probe_exp, 4))
        assert cp["z_slot_bot"] == pytest.approx(round(z_slot_exp, 4))
        assert cp["ptfe_wall_thickness_mm"] > 0.0
        assert cp["cad_bore_wall_thickness_mm"] > 0.0
        assert cp["r_probe"] < 0.35
        assert 0.03 <= cp["z_slot_bot"] < coax_params.cavity_height_mm - cp["r_bush"]

    # Match each HFSS probe against its CAD cylinder radius & center Z
    cad_radii_and_z = sorted(
        (
            round(float(p.primitives[0].radius), 4),
            round(float(p.primitives[0].center_start[2]), 4),
        )
        for p in cad_probes
    )
    hfss_radii_and_z = sorted(
        (round(float(cp["r_probe"]), 4), round(float(cp["cz"]), 4))
        for cp in hfss_spec["cross_probes"]
    )
    assert cad_radii_and_z == hfss_radii_and_z

    port_planes = extract_coaxial_port_planes(cad_model)
    aedt_script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=order,
        center_freq_mhz=50000.0,
        bandwidth_mhz=1500.0,
        step_path="G:/AI_SELF/RF_Fliterdesigner/_dummy_mmw.step",
        project_path="G:/AI_SELF/RF_Fliterdesigner/_dummy_mmw.aedt",
        s2p_path="G:/AI_SELF/RF_Fliterdesigner/_dummy_mmw.s2p",
        status_path="G:/AI_SELF/RF_Fliterdesigner/_dummy_mmw_status.json",
        bbox_min_mm=cad_model.bounding_box_min,
        bbox_max_mm=cad_model.bounding_box_max,
        port_planes=port_planes,
        native_coax_spec=hfss_spec,
    )
    assert "'z_slot_bot'" in aedt_script
    assert "cp_mat = str(cp.get('material') or 'copper')" in aedt_script
