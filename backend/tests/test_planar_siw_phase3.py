"""Phase 3 tests for Native Parametric Microstrip & SIW HFSS 2026.1 COM Script Builders."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.core.planar_synth import synthesize_microstrip_filter
from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from bridge_em.hfss_planar_siw import _extract_planar_spec, build_native_planar_or_siw_hfss_script
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth


def _extract_embedded_cfg(script: str) -> dict:
    m = re.search(r'CFG = json\.loads\("""(.*?)"""\)', script, flags=re.DOTALL)
    assert m is not None, "Embedded CFG JSON block not found in generated HFSS script"
    return json.loads(m.group(1).replace("\\\\", "\\"))


def test_all_5_microstrip_topologies_generate_valid_hfss_scripts():
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-2.0, 2.0], topology="cq").matrix
    cases = [
        ("microstrip_coupled_line", cm, False, 50.0),
        ("microstrip_hairpin", cm, True, 50.0),
        ("microstrip_open_loop", cm_cq, False, 50.0),
        ("microstrip_interdigital", cm, False, 75.0),
        ("microstrip_stepped_lpf", cm, False, 50.0),
    ]
    for kind, cmat, shield_on, z0 in cases:
        res = synthesize_microstrip_filter(
            cmat,
            filter_kind=kind,
            center_freq_mhz=10000.0,
            bandwidth_mhz=800.0,
            substrate_preset="rogers_4350b",
            height_mm=0.508,
            z0_ohm=z0,
            shield_enabled=shield_on,
        )
        mdl = build_microstrip_filter_model(microstrip_params_from_synth(res))
        script = build_native_planar_or_siw_hfss_script(
            mdl,
            project_path=f"exports/test_{kind}.aedt",
            s2p_out_path=f"exports/test_{kind}.s2p",
            center_freq_mhz=10000.0,
            bandwidth_mhz=800.0,
            waveport_deembed=True,
            run_simulation=True,
        )
        # Must parse & compile cleanly as valid Python 3
        ast.parse(script)
        compile(script, f"{kind}.py", "exec")
        cfg = _extract_embedded_cfg(script)
        assert cfg["filter_kind"] == kind
        assert cfg["z0_ohm"] == z0
        assert cfg["shield_enabled"] is shield_on
        assert len(cfg["port_specs"]) == 2
        assert len(cfg["copper_polys"]) >= 3
        if kind == "microstrip_interdigital":
            assert len(cfg["vias"]) == 4
        assert "AssignWavePort" in script
        assert "Copper_Rough_Cond" in script
        assert "Shield_Enclosure_Ports" in script
        assert "Rad_OpenAir" in script


def test_siw_all_shapes_two_stage_and_all_feeds_generate_valid_hfss_scripts():
    cm_inline = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-2.2, 2.2], topology="cq").matrix
    combos = [
        ("rectangular", cm_inline, "microstrip_taper", True, 50.0),
        ("rectangular", cm_inline, "microstrip_taper", False, 50.0),
        ("circular", cm_inline, "gcpw_taper", True, 50.0),
        ("circular", cm_inline, "gcpw_taper", False, 50.0),
        ("hexagonal", cm_cq, "coax_probe", True, 75.0),
        ("hexagonal", cm_cq, "coax_probe", False, 75.0),
    ]
    for shape, cm, feed, eq_mode, z0 in combos:
        synth = synthesize_siw_filter(
            cm,
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
            cavity_shape=shape,
            substrate_preset="rogers_5880",
            height_mm=0.254,
            feed_type=feed,
            z0_ohm=z0,
        )
        mdl = build_siw_filter_model(siw_params_from_synth(synth, equivalent_wall_mode=eq_mode))
        spec = _extract_planar_spec(mdl, center_freq_mhz=28000.0, bandwidth_mhz=1400.0)
        assert spec["equivalent_wall_mode"] is eq_mode
        assert spec["cavity_shape"] == shape
        assert spec["feed_type"] == feed
        assert spec["z0_ohm"] == z0
        if eq_mode:
            assert len(spec["vias"]) == 0
        else:
            assert len(spec["vias"]) >= 25
        if feed == "coax_probe":
            assert len(spec["probe_specs"]) == 2
        else:
            assert len(spec["port_specs"]) == 2
            # Verify WavePort edges land cleanly at the board edges
            bx0, bx1 = spec["board_x0"], spec["board_x1"]
            for ps in spec["port_specs"]:
                if ps["side"] == "-x":
                    assert abs(ps["x_edge"] - bx0) < 1e-3
                else:
                    assert abs(ps["x_edge"] - bx1) < 1e-3

        script = build_native_planar_or_siw_hfss_script(
            mdl,
            project_path=f"exports/siw_{shape}_{feed}.aedt",
            s2p_out_path=f"exports/siw_{shape}_{feed}.s2p",
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
        )
        ast.parse(script)
        compile(script, f"siw_{shape}_{feed}.py", "exec")
        assert "_build_siw_equivalent_walls" in script
        assert "CoaxOuter_" in script
