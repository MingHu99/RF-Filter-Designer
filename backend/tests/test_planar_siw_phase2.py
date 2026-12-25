"""Phase 2 verification tests: 3D CAD for 5 Microstrip Topologies + 3 SIW Shapes, Gerber RS-274X, Excellon Drill, STEP & DXF."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.dxf_export import export_dxf_string  # noqa: E402
from bridge_em.geometry_3d import (  # noqa: E402
    Microstrip3DParams,
    model_to_three_mesh_dict,
)
from bridge_em.gerber_export import export_pcb_gerber_bundle  # noqa: E402
from bridge_em.microstrip_3d import build_microstrip_filter_model  # noqa: E402
from bridge_em.pcb_bom import build_pcb_fabrication_bom  # noqa: E402
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth  # noqa: E402
from bridge_em.step_export import export_step_string  # noqa: E402


def test_five_microstrip_3d_models_gerber_dxf_and_step() -> None:
    """Verify all 5 microstrip 3D builders + mitered bends + ground vias + shield box + Gerber/DXF/STEP."""
    configs = [
        Microstrip3DParams(
            order=3, style="coupled_line", substrate_preset="rogers_4350b", substrate_er=3.66,
            substrate_height_mm=0.508, strip_widths_mm=(1.0, 1.0, 1.0, 1.0),
            strip_lengths_mm=(4.5, 4.5, 4.5, 4.5), gaps_mm=(0.25, 0.45, 0.45, 0.25),
            feed_width_mm=1.08, feed_length_mm=3.5,
        ),
        Microstrip3DParams(
            order=4, style="hairpin", substrate_preset="rogers_4350b", substrate_er=3.66,
            substrate_height_mm=0.508, strip_widths_mm=(1.05,) * 4,
            strip_lengths_mm=(8.2,) * 4, gaps_mm=(0.45, 0.55, 0.45),
            feed_width_mm=1.08, feed_length_mm=3.5, miter_cut_mm=0.58,
            tap_offset_mm=1.10, shield_enabled=True, shield_air_height_mm=3.0,
        ),
        Microstrip3DParams(
            order=4, style="open_loop", substrate_preset="rogers_6010lm", substrate_er=10.7,
            substrate_height_mm=0.635, strip_widths_mm=(0.55,) * 4,
            strip_lengths_mm=(9.0,) * 4, gaps_mm=(0.35, 0.45, 0.35),
            feed_width_mm=0.56, feed_length_mm=2.5, miter_cut_mm=0.32,
            open_loop_side_mm=3.2, open_loop_gap_mm=0.45, cross_coupling_gap_mm=0.60,
        ),
        Microstrip3DParams(
            order=4, style="interdigital", substrate_preset="rogers_4003c", substrate_er=3.55,
            substrate_height_mm=0.508, strip_widths_mm=(1.0,) * 4,
            strip_lengths_mm=(4.6,) * 4, gaps_mm=(0.35, 0.48, 0.35),
            feed_width_mm=1.10, feed_length_mm=3.0, ground_via_diameter_mm=0.30,
        ),
        Microstrip3DParams(
            order=5, style="stepped_lpf", substrate_preset="rogers_4350b", substrate_er=3.66,
            substrate_height_mm=0.508, strip_widths_mm=(0.25, 3.2, 0.25, 3.2, 0.25),
            strip_lengths_mm=(2.8, 2.2, 3.6, 2.2, 2.8), gaps_mm=(),
            feed_width_mm=1.08, feed_length_mm=3.0,
        ),
    ]
    for cfg in configs:
        mdl = build_microstrip_filter_model(cfg)
        mesh = model_to_three_mesh_dict(mdl)
        assert len(mesh["parts"]) >= 4
        dxf = export_dxf_string(mdl, three_view=False)
        assert "AC1009" in dxf and "COPPER_TOP" in dxf
        gerb = export_pcb_gerber_bundle(mdl)
        assert "%MOMM*%" in gerb["files"]["top_copper.gtl"]
        assert "G36*" in gerb["files"]["top_copper.gtl"]
        assert "M02*" in gerb["files"]["board_outline.gko"]
        assert "M30" in gerb["files"]["drill_vias.drl"]
        bom = build_pcb_fabrication_bom(mdl)
        assert "PCB 制板工艺单" in bom["markdown"]
        if cfg.style == "interdigital":
            # 4 resonator ground vias + edge-launch SMA CPWG stitching vias
            assert gerb["summary"]["drill_hole_count"] == 4 + gerb["summary"]["cpwg_stitch_via_count"]
            assert "T01C" in gerb["files"]["drill_vias.drl"]
        if cfg.style == "hairpin":
            assert any(p.id == "shield_enclosure_lid" for p in mdl.parts)
            step = export_step_string(mdl, use_cadquery=False)
            assert "ISO-10303-21;" in step


def test_siw_rect_circ_hex_3d_models_gerber_excellon_and_equiv_mode() -> None:
    """Verify Rectangular, Circular, and Hexagonal SIW 3D models, via fences, 3 feed types, Gerber & Excellon."""
    cm_inline = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-1.8, 1.8], topology="cq").matrix

    for shape, cm, feed in (
        ("rectangular", cm_inline, "microstrip_taper"),
        ("circular", cm_inline, "gcpw_taper"),
        ("hexagonal", cm_cq, "coax_probe"),
    ):
        synth = synthesize_siw_filter(
            cm,
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
            cavity_shape=shape,  # type: ignore[arg-type]
            substrate_preset="rogers_5880",
            height_mm=0.254,
            feed_type=feed,  # type: ignore[arg-type]
        )
        p3d = siw_params_from_synth(synth, equivalent_wall_mode=False)
        mdl = build_siw_filter_model(p3d)
        assert mdl.filter_kind == "siw_cavity"
        assert mdl.metadata["via_count"] >= 24, f"{shape} SIW should have discrete via fence"

        mesh = model_to_three_mesh_dict(mdl)
        assert any(p["id"] == "siw_via_fence" for p in mesh["parts"])

        dxf = export_dxf_string(mdl, three_view=False)
        assert "AC1009" in dxf and "\nCIRCLE\n" in dxf

        gerb = export_pcb_gerber_bundle(mdl)
        assert gerb["summary"]["drill_hole_count"] >= 24
        assert "T01C" in gerb["files"]["drill_vias.drl"]
        if feed == "coax_probe":
            assert "%LPC*%" in gerb["files"]["bottom_ground.gbl"]
        if any(a.kind == "cross_slot" for a in synth.apertures):
            assert "%LPC*%" in gerb["files"]["top_copper.gtl"]

        bom = build_pcb_fabrication_bom(mdl, dfm=synth.dfm)
        assert shape in bom["markdown"]

        # Fast equivalent_wall_mode omits discrete vias (for 4-6x faster coarse HFSS stage!)
        mdl_eq = build_siw_filter_model(siw_params_from_synth(synth, equivalent_wall_mode=True))
        assert mdl_eq.metadata["via_count"] == 0
        assert not any(p.id == "siw_via_fence" for p in mdl_eq.parts)
