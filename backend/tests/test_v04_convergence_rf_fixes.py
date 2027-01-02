"""Regression cases for the 2026.1 inline and planar convergence audit."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from app.core.asm_math import extract_asm_coupling_matrix_adaptive
from app.core.dispersive_cme import simulate_dispersive_coupling_matrix
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.response import bandpass_to_lowpass_omega
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.services.em_bridge_client import _ensure_project_root_on_path

_ensure_project_root_on_path()

from bridge_em.aedt_universal_template import build_universal_aedt_script
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.coax_params import CoaxialCavity3DParams
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth


def _matrix(cq=False):
    return synthesize_coupling_matrix(
        order=4, return_loss_db=20, topology="cq" if cq else "inline",
        transmission_zeros=[1.8j, -1.8j] if cq else [],
    ).matrix


@pytest.mark.parametrize("face", ["end_wall", "bottom_floor"])
def test_longitudinal_port_coordinates_are_evaluated_after_split(face):
    params = CoaxialCavity3DParams(
        order=4, rod_lengths_mm=(21.0,) * 4, iris_widths_mm=(12, 11, 12),
        port_face=face, port_heights_mm=(2.9002, 2.9002),
    )
    spec = extract_native_coax_hfss_spec(params, half_symmetry=True)
    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity", order=4, center_freq_mhz=2400, bandwidth_mhz=100,
        step_path="", project_path="", s2p_path="", status_path="", port_planes=[],
        bbox_min_mm=(0, 0, 0), bbox_max_mm=(1, 1, 1), native_coax_spec=spec,
    )
    namespace = {}
    exec(script.split("def build_from_step(")[0], namespace)
    namespace["write_status"] = MagicMock()
    editor, design = MagicMock(), MagicMock()
    editor.GetFaceIDs.side_effect = lambda name: {"Port1_Sheet": [1], "Port2_Sheet": [2]}.get(name, [3])
    editor.GetFaceCenter.side_effect = lambda fid: {
        1: ("-56.5", "0.435", "2.9002"), 2: ("56.5", "0.435", "2.9002"), 3: (0, 0, 1),
    }[fid]
    namespace["build_native_coax"](editor, design, spec, sym_mode="longitudinal_h")
    boundary = design.GetModule.return_value
    boundary.ChangeImpedanceMult.assert_called_once_with(0.5)
    assert boundary.AssignWavePort.call_count == 2
    for idx, call in enumerate(boundary.AssignWavePort.call_args_list):
        args = call.args[0]
        mode = next(v for v in args if isinstance(v, list) and v[0] == "NAME:Modes")[1]
        line = next(v for v in mode if isinstance(v, list) and v[0] == "NAME:IntLine")
        for point, radius in [(line[2], "r_pin"), (line[4], "r_diel")]:
            assert point == [("-" if idx == 0 else "") + "56.5000mm",
                             f"{spec['ports'][idx][radius]:.4f}mm", "2.9002mm"]


def _planar(style, bw, **kwargs):
    return synthesize_microstrip_filter(
        _matrix(style == "open_loop"), filter_kind="microstrip_" + style,
        center_freq_mhz=2400, bandwidth_mhz=bw, er=3.66, height_mm=0.508,
        copper_thickness_mm=0.035, **kwargs,
    )


def test_coupled_line_tapped_arms_and_explicit_feed_override():
    result = _planar("coupled_line", 200)
    params = microstrip_params_from_synth(result)
    assert params.feed_mode == "tapped" and result.feed_auto_switched
    assert len(params.strip_lengths_mm) == 3
    assert params.strip_lengths_mm == pytest.approx(result.resonator_lengths_mm, abs=5e-5)
    assert 17.4 < params.strip_lengths_mm[0] < 18.0
    model = build_microstrip_filter_model(params)
    assert {"tap_riser_in", "tap_riser_out"} <= {p.id for p in model.parts}
    assert len(_planar("coupled_line", 200, feed_mode="coupled").stages) == 5


@pytest.mark.parametrize("style,bw", [("hairpin", 200), ("interdigital", 250)])
def test_arm_gap_tracks_modal_coupling_and_bandwidth(style, bw):
    result = _planar(style, bw)
    gaps = result.coupling_gaps_mm
    assert 0.5 < gaps[0] < gaps[1] < 1.2
    assert gaps[0] == pytest.approx(gaps[2])
    assert gaps[0] > _planar(style, 1.2 * bw).coupling_gaps_mm[0]
    assert 3.0 < result.tap_offset_mm < 4.0


def test_folded_cq_coupling_and_tap_limits():
    result = _planar("open_loop", 180)
    params = microstrip_params_from_synth(result)
    assert params.cross_coupling_electric
    assert 0.25 < params.gaps_mm[0] < params.gaps_mm[1] < params.cross_coupling_gap_mm
    assert 2.5 < params.tap_offset_mm < 4.5
    model = build_microstrip_filter_model(params)
    assert len(model.metadata["port_specs"]) == 2
    by_id = {p.id: p for p in model.parts}
    assert {"tap_riser_in", "tap_riser_out"} <= set(by_id)
    # Middle turnaround pair (R2, R3) must face closed backs (no open gap on Y=0 inner edge)
    r2_pts = by_id["open_loop_2"].primitives[0].points_xy
    r3_pts = by_id["open_loop_3"].primitives[0].points_xy
    r2_ymin = min(y for _, y in r2_pts)
    r3_ymax = max(y for _, y in r3_pts)
    # Closed back is a single continuous horizontal edge (only 2 vertices at r2_ymin / r3_ymax)
    assert sum(1 for _, y in r2_pts if abs(y - r2_ymin) < 1e-4) == 2
    assert sum(1 for _, y in r3_pts if abs(y - r3_ymax) < 1e-4) == 2
    # Increasing tap_offset_mm from 0.0 (closed-back symmetry plane) moves tap_riser_in outward along
    # the top closed back, and beyond back_span wraps onto the left vertical arm toward the open gap.
    p0 = build_microstrip_filter_model(
        microstrip_params_from_synth(result).model_copy(update={"tap_offset_mm": 0.0, "tap_offset_in_mm": 0.0, "tap_offset_out_mm": 0.0})
        if hasattr(params, "model_copy")
        else params.__class__(**{**params.__dict__, "tap_offset_mm": 0.0, "tap_offset_in_mm": 0.0, "tap_offset_out_mm": 0.0})
    )
    p1 = build_microstrip_filter_model(
        params.__class__(**{**params.__dict__, "tap_offset_mm": 1.5, "tap_offset_in_mm": 1.5, "tap_offset_out_mm": 1.5})
    )
    p_side = build_microstrip_filter_model(
        params.__class__(**{**params.__dict__, "tap_offset_mm": 6.5, "tap_offset_in_mm": 6.5, "tap_offset_out_mm": 6.5})
    )
    dx_riser_0 = sum(x for x, _ in next(p for p in p0.parts if p.id == "tap_riser_in").primitives[0].points_xy) / 4.0 - sum(
        x for x, _ in next(p for p in p0.parts if p.id == "open_loop_1").primitives[0].points_xy
    ) / 16.0
    dx_riser_1 = sum(x for x, _ in next(p for p in p1.parts if p.id == "tap_riser_in").primitives[0].points_xy) / 4.0 - sum(
        x for x, _ in next(p for p in p1.parts if p.id == "open_loop_1").primitives[0].points_xy
    ) / 16.0
    assert dx_riser_1 < dx_riser_0 - 1.4
    y_in_0 = sum(y for _, y in next(p for p in p0.parts if p.id == "port_in").primitives[0].points_xy) / 4.0
    y_in_side = sum(y for _, y in next(p for p in p_side.parts if p.id == "port_in").primitives[0].points_xy) / 4.0
    assert y_in_side < y_in_0 - 2.0


def test_siw_posts_follow_iris_without_pitch_quantization():
    synth = synthesize_siw_filter(
        _matrix(), center_freq_mhz=10000, bandwidth_mhz=500,
        substrate_preset="rogers_4350b", er=3.66, height_mm=0.508,
    )
    params = siw_params_from_synth(synth)
    hits = build_siw_filter_model(params).metadata["via_hits_xy_d_mm"]
    d = params.via_diameter_mm
    offset = 1.08 * d**2 / params.via_pitch_mm
    for i, j, aperture in params.iris_apertures:
        if i == 0 or j > 4:
            continue
        x, y, _, length = params.cavities[i - 1]
        row = [vy for vx, vy, _ in hits if abs(vx - x - length / 2) < 1e-4]
        assert 3.0 < aperture < 4.5
        assert 2 * min(abs(vy - y) for vy in row) - offset == pytest.approx(aperture - d / 2, abs=2e-5)


def test_cme_wide_band_mesh_transition_and_port_polarity():
    target = _matrix()
    f = np.linspace(2040, 2760, 201)
    omega = bandpass_to_lowpass_omega(f, 2400, 200)
    fits = []
    for scale, polarity in [(2.3, 1), (2.2, -1)]:
        physical = target.matrix.copy()
        physical[1:-1, 1:-1] *= scale
        physical[0, 1] = physical[1, 0] = physical[-1, -2] = physical[-2, -1] = 1.36
        slope = 0.07 * physical
        s11, s21, s22 = simulate_dispersive_coupling_matrix(
            physical, slope, omega_norm=omega, sigma_loss=0.17,
        )
        phasor = np.exp(1j * (0.2 - 0.03 * (f - 2400) / 100))
        _, matrix, meta = extract_asm_coupling_matrix_adaptive(
            freq_mhz=f, s11=s11 * phasor**2, s22=s22 * phasor**2,
            s21=polarity * s21 * phasor**2, center_freq_mhz=2400, bandwidth_mhz=200,
            order=4, target_topology="inline", target_matrix=target,
        )
        assert meta["eff_rmse"] < 0.02
        assert np.linalg.norm(matrix - physical) < 0.25
        fits.append(matrix)
    assert np.linalg.norm(fits[0] - fits[1]) < 0.4
