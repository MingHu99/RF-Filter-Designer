"""v0.3.0 Wave 1 (P0-4 CAD/CAM): Single-Source PCB Fabrication Data & DFM Truth Parity Suite.

Verifies:
  1. ``dxf_pcb``, ``pcb_svg_drawing``, and ``pcb_bom`` never import or invoke ``export_pcb_gerber_bundle``,
     and ``_resolve_cpwg_launch_summary`` fails loudly on non-planar models instead of silently swallowing errors.
  2. 1:1 drill count, CPWG pad/via coordinates, coax probe bore coordinates, and ``T01..Tk`` drill tool parity
     across ``extract_pcb_fabrication_data``, ``export_pcb_gerber_bundle``, ``dxf_pcb``, ``pcb_svg_drawing``,
     and standalone ``build_pcb_fabrication_bom`` for SIW (``microstrip_taper`` and ``coax_probe``) and
     Microstrip Hairpin / Interdigital CPWG models.
  3. ``build_pcb_fabrication_bom`` DFM truth handling across ``dfm_error``, ``status in ("error", "failed",
     "prohibited")``, ``dfm=None`` (``"not_evaluated"``), and ``status="pass"``.
"""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
for _p in (REPO_ROOT, BACKEND_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.core.planar_synth import synthesize_microstrip_filter  # noqa: E402
from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em import gerber_export  # noqa: E402
from bridge_em.coax_params import CoaxialCavity3DParams, Microstrip3DParams  # noqa: E402
from bridge_em.dxf_canvas import decode_dxf_gb_text  # noqa: E402
from bridge_em.dxf_pcb import (  # noqa: E402
    _collect_pcb_drill_table,
    _resolve_cpwg_launch_summary,
    export_planar_siw_dxf_string,
)
from bridge_em.geometry_3d import Filter3DModel, build_coaxial_cavity_model  # noqa: E402
from bridge_em.gerber_export import export_pcb_gerber_bundle  # noqa: E402
from bridge_em.microstrip_3d import (  # noqa: E402
    build_microstrip_filter_model,
    microstrip_params_from_synth,
)
from bridge_em.model_factory import build_model_from_payload  # noqa: E402
from bridge_em.pcb_bom import build_pcb_fabrication_bom  # noqa: E402
from bridge_em.pcb_fabrication_data import (  # noqa: E402
    PcbFabricationData,
    extract_pcb_fabrication_data,
)
from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string  # noqa: E402
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth  # noqa: E402


def _parse_excellon_drl(drl_text: str) -> tuple[list[tuple[str, float]], dict[str, list[tuple[float, float]]]]:
    """Parse Excellon 2 tool definitions ``(Txx, diam_mm)`` and per-tool ``(x, y)`` drill hits."""
    tool_defs: list[tuple[str, float]] = []
    hits_by_tool: dict[str, list[tuple[float, float]]] = {}
    in_header = False
    cur_tool = ""
    for raw in drl_text.splitlines():
        ln = raw.strip()
        if ln == "M48":
            in_header = True
            continue
        if ln == "%":
            in_header = False
            continue
        if in_header:
            m_def = re.match(r"^(T\d{2})C([0-9.]+)$", ln)
            if m_def:
                t_name = m_def.group(1)
                tool_defs.append((t_name, round(float(m_def.group(2)), 4)))
                hits_by_tool[t_name] = []
        else:
            if re.match(r"^T\d{2}$", ln) and ln != "T00":
                cur_tool = ln
            elif ln.startswith("X") and "Y" in ln and cur_tool:
                m_xy = re.match(r"^X(-?[0-9.]+)Y(-?[0-9.]+)$", ln)
                assert m_xy is not None, f"Malformed Excellon hit line: {ln!r}"
                hits_by_tool[cur_tool].append((round(float(m_xy.group(1)), 4), round(float(m_xy.group(2)), 4)))
    return tool_defs, hits_by_tool


def _parse_dxf_circles(dxf_text: str) -> list[tuple[str, float, float, float]]:
    """Extract ``(layer, cx, cy, radius)`` for all ``CIRCLE`` entities in an R12 DXF string."""
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    circles: list[tuple[str, float, float, float]] = []
    i = 0
    in_entities = False
    while i + 1 < len(lines):
        code, val = lines[i], lines[i + 1]
        if code == "2" and val == "ENTITIES":
            in_entities = True
            i += 2
            continue
        if in_entities and code == "0" and val == "ENDSEC":
            break
        if in_entities and code == "0" and val == "CIRCLE":
            layer = ""
            cx = cy = r = 0.0
            i += 2
            while i + 1 < len(lines) and lines[i] != "0":
                c_k, c_v = lines[i], lines[i + 1]
                if c_k == "8":
                    layer = c_v
                elif c_k == "10":
                    cx = float(c_v)
                elif c_k == "20":
                    cy = float(c_v)
                elif c_k == "40":
                    r = float(c_v)
                i += 2
            circles.append((layer, round(cx, 4), round(cy, 4), round(r, 4)))
            continue
        i += 2
    return circles


def _build_parity_models() -> list[tuple[str, Filter3DModel]]:
    cm4_inline = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline"
    ).matrix
    cm4_cq = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix

    # 1. SIW with microstrip_taper (SIW via fence + edge-launch CPWG ground pads & stitching vias)
    siw_ms_syn = synthesize_siw_filter(
        cm4_cq,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        feed_type="microstrip_taper",
        substrate_preset="rogers_5880",
        height_mm=0.254,
    )
    siw_ms_model = build_siw_filter_model(siw_params_from_synth(siw_ms_syn))

    # 2. SIW with coax_probe (default matching 0.30 mm via/probe diameter -> merged single tool T01)
    siw_prb_same_syn = synthesize_siw_filter(
        cm4_cq,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        feed_type="coax_probe",
        substrate_preset="rogers_5880",
        height_mm=0.254,
    )
    siw_prb_same_model = build_siw_filter_model(siw_params_from_synth(siw_prb_same_syn))

    # 3. SIW with coax_probe and distinct probe_diameter_mm=0.85 != via_diameter_mm -> multi-tool T01, T02
    siw_prb_multi_params = siw_params_from_synth(siw_prb_same_syn)
    siw_prb_multi_model = build_model_from_payload(
        {
            "filter_kind": "siw_cavity",
            "order": 4,
            "siw_cavity_shape": siw_prb_multi_params.cavity_shape,
            "siw_layout": siw_prb_multi_params.layout,
            "siw_feed_type": "coax_probe",
            "substrate_preset": siw_prb_multi_params.substrate_preset,
            "substrate_er": siw_prb_multi_params.substrate_er,
            "substrate_tan_d": siw_prb_multi_params.substrate_tan_d,
            "substrate_height_mm": siw_prb_multi_params.substrate_height_mm,
            "copper_thickness_mm": siw_prb_multi_params.copper_thickness_mm,
            "via_diameter_mm": 0.30,
            "via_pitch_mm": siw_prb_multi_params.via_pitch_mm,
            "siw_cavities": [list(c) for c in siw_prb_multi_params.cavities],
            "siw_iris_apertures": [list(a) for a in siw_prb_multi_params.iris_apertures],
            "probe_diameter_mm": 0.85,
            "antipad_diameter_mm": 2.40,
            "probe_inset_mm": siw_prb_multi_params.probe_inset_mm,
        }
    )

    # 4. Microstrip Hairpin / CPWG synthesized model
    hp_syn = synthesize_microstrip_filter(
        cm4_inline,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        substrate_preset="rogers_4350b",
    )
    hp_model = build_microstrip_filter_model(microstrip_params_from_synth(hp_syn))

    # 5. Microstrip mmWave Hairpin (<0.45 mm feed triggering CPWG pin tapers) & Interdigital (ground + CPWG vias)
    hp_mmw_model = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="hairpin",
            strip_widths_mm=(0.34, 0.34, 0.34),
            strip_lengths_mm=(4.2, 4.3, 4.2),
            gaps_mm=(0.18, 0.18),
            feed_width_mm=0.32,
            feed_length_mm=2.5,
            substrate_height_mm=0.254,
        )
    )
    id_cpwg_model = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="interdigital",
            strip_widths_mm=(0.38, 0.38, 0.38),
            strip_lengths_mm=(3.6, 3.6, 3.6),
            gaps_mm=(0.20, 0.20),
            feed_width_mm=0.34,
            feed_length_mm=2.4,
            ground_via_diameter_mm=0.22,
        )
    )

    return [
        ("siw_microstrip_taper", siw_ms_model),
        ("siw_coax_probe_merged_tool", siw_prb_same_model),
        ("siw_coax_probe_multi_tool", siw_prb_multi_model),
        ("microstrip_hairpin_cpwg", hp_model),
        ("microstrip_hairpin_mmwave_taper", hp_mmw_model),
        ("microstrip_interdigital_cpwg", id_cpwg_model),
    ]


def test_dxf_pcb_svg_bom_never_import_or_invoke_gerber_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    """dxf_pcb, pcb_svg_drawing, and pcb_bom must not import or call export_pcb_gerber_bundle."""
    for rel_path in (
        "bridge_em/dxf_pcb.py",
        "bridge_em/pcb_svg_drawing.py",
        "bridge_em/pcb_bom.py",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "gerber_export" not in alias.name, f"{rel_path} still imports gerber_export"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "gerber_export" not in mod, f"{rel_path} still imports from {mod}"
                for alias in node.names:
                    assert alias.name != "export_pcb_gerber_bundle", (
                        f"{rel_path} still imports export_pcb_gerber_bundle"
                    )
            elif isinstance(node, ast.Name):
                assert node.id != "export_pcb_gerber_bundle", (
                    f"{rel_path} still references export_pcb_gerber_bundle"
                )
            elif isinstance(node, ast.Attribute):
                assert node.attr != "export_pcb_gerber_bundle", (
                    f"{rel_path} still calls .export_pcb_gerber_bundle"
                )

    hp_model = build_model_from_payload(
        {
            "filter_kind": "microstrip_hairpin",
            "order": 3,
            "strip_widths_mm": [0.55, 0.55, 0.55],
            "strip_lengths_mm": [11.0, 11.2, 11.0],
            "gaps_mm": [0.25, 0.25],
            "feed_width_mm": 0.65,
            "feed_length_mm": 3.5,
        }
    )

    def _forbidden_gerber_call(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise AssertionError("export_pcb_gerber_bundle must never be invoked by DXF/SVG/BOM exporters!")

    monkeypatch.setattr(gerber_export, "export_pcb_gerber_bundle", _forbidden_gerber_call)

    fab = extract_pcb_fabrication_data(hp_model)
    assert isinstance(fab, PcbFabricationData)
    with pytest.raises(FrozenInstanceError):
        fab.board_bounds_xy_mm = ((0.0, 0.0), (1.0, 1.0))  # type: ignore[misc]

    pads, vias = _resolve_cpwg_launch_summary(hp_model)
    assert pads == list(fab.cpwg_ground_pads_xy) and len(pads) > 0
    assert vias == list(fab.cpwg_vias_xy_d_mm) and len(vias) > 0
    assert _collect_pcb_drill_table(hp_model) == [dict(t) for t in fab.drill_tools]

    dxf_txt = export_planar_siw_dxf_string(hp_model)
    svg_txt = export_planar_siw_svg_string(hp_model)
    bom_res = build_pcb_fabrication_bom(hp_model)
    assert "AC1009" in dxf_txt
    assert "<svg" in svg_txt
    assert bom_res["cpwg_via_count"] == len(fab.cpwg_vias_xy_d_mm) > 0

    # Verify _resolve_cpwg_launch_summary does NOT silently swallow errors into ([], [])
    coax_model = build_coaxial_cavity_model(
        CoaxialCavity3DParams(
            order=3,
            cavity_width_mm=20.0,
            cavity_height_mm=24.0,
            rod_diameter_mm=5.6,
            rod_lengths_mm=(18.0, 18.0, 18.0),
            iris_widths_mm=(8.0, 8.0),
        )
    )
    with pytest.raises(ValueError, match="planar microstrip and SIW"):
        _resolve_cpwg_launch_summary(coax_model)


@pytest.mark.parametrize(("case_name", "model"), _build_parity_models())
def test_1to1_drill_cpwg_and_tool_parity_across_all_5_pcb_cam_outputs(
    case_name: str,
    model: Filter3DModel,
) -> None:
    """Verify 1:1 drill count, CPWG pads/vias, probe bores, and T01..Tk tool table across all 5 CAM outputs."""
    fab = extract_pcb_fabrication_data(model)
    gerb = export_pcb_gerber_bundle(model)
    g_sum = gerb["summary"]
    dxf_pads, dxf_cpwg_vias = _resolve_cpwg_launch_summary(model)
    dxf_drill_rows = _collect_pcb_drill_table(model)
    dxf_txt = export_planar_siw_dxf_string(model)
    dxf_decoded = decode_dxf_gb_text(dxf_txt)
    svg_txt = export_planar_siw_svg_string(model)
    bom_standalone = build_pcb_fabrication_bom(model)
    bom_explicit = build_pcb_fabrication_bom(model, extra_drills=g_sum["cpwg_vias_xy_d_mm"])

    expected_total_drills = (
        len(fab.pth_vias_xy_d_mm) + len(fab.cpwg_vias_xy_d_mm) + len(fab.probe_bores_xy_rpin_rap_mm)
    )
    assert expected_total_drills > 0, f"{case_name} expected at least one drilled hole"

    if "coax_probe" in case_name:
        assert len(fab.probe_bores_xy_rpin_rap_mm) == 2
        assert len(fab.cpwg_vias_xy_d_mm) == 0
        assert len(fab.cpwg_ground_pads_xy) == 0
    else:
        assert len(fab.cpwg_ground_pads_xy) >= 2
        assert len(fab.cpwg_vias_xy_d_mm) >= 4

    # 1. Board bounds parity
    (bx0, by0), (bx1, by1) = fab.board_bounds_xy_mm
    assert g_sum["board_x_mm"] == round(bx1 - bx0, 3)
    assert g_sum["board_y_mm"] == round(by1 - by0, 3)
    assert bom_standalone["board_x_mm"] == round(bx1 - bx0, 3)
    assert bom_standalone["board_y_mm"] == round(by1 - by0, 3)

    # 2. CPWG ground pad & stitching via coordinate parity
    assert g_sum["cpwg_ground_pads_xy"] == list(fab.cpwg_ground_pads_xy)
    assert g_sum["cpwg_vias_xy_d_mm"] == list(fab.cpwg_vias_xy_d_mm)
    assert g_sum["cpwg_stitch_via_count"] == len(fab.cpwg_vias_xy_d_mm)
    assert dxf_pads == list(fab.cpwg_ground_pads_xy)
    assert dxf_cpwg_vias == list(fab.cpwg_vias_xy_d_mm)
    assert svg_txt.count("<title>CPWG Launch Ground Pad</title>") == len(fab.cpwg_ground_pads_xy)
    assert svg_txt.count("<title>CPWG Stitching Via ") == len(fab.cpwg_vias_xy_d_mm)

    # 3. Excellon .drl tool header & coordinate hits parity
    drl_tool_defs, drl_hits_by_tool = _parse_excellon_drl(gerb["files"]["drill_vias.drl"])
    assert len(drl_tool_defs) == len(fab.drill_tools)
    assert g_sum["drill_hole_count"] == expected_total_drills
    assert g_sum["drill_tools_mm"] == [t["diameter_mm"] for t in fab.drill_tools]

    all_drl_xy: list[tuple[float, float]] = []
    for tool_dict, (t_code, t_diam) in zip(fab.drill_tools, drl_tool_defs, strict=True):
        assert tool_dict["tool"] == t_code
        assert tool_dict["diameter_mm"] == t_diam
        assert tool_dict["plating"] == "PTH"
        assert len(drl_hits_by_tool[t_code]) == tool_dict["count"]
        all_drl_xy.extend(drl_hits_by_tool[t_code])

    expected_xy = [(round(x, 4), round(y, 4)) for x, y, _d in fab.all_drills_xy_d_mm]
    assert sorted(all_drl_xy) == sorted(expected_xy)
    assert len(set(all_drl_xy)) == expected_total_drills

    # 4. DXF 2D plan view circle entities & ruled Excellon drill table parity
    assert dxf_drill_rows == [dict(t) for t in fab.drill_tools]
    dxf_circles = _parse_dxf_circles(dxf_txt)
    via_circles = [(cx, cy, round(2.0 * r, 4)) for lyr, cx, cy, r in dxf_circles if lyr == "TUNING_SCREWS"]
    expected_top_vias = [*fab.pth_vias_xy_d_mm, *fab.cpwg_vias_xy_d_mm]
    assert sorted(via_circles) == sorted(expected_top_vias)

    probe_pin_circles = [(cx, cy, r) for lyr, cx, cy, r in dxf_circles if lyr == "PORTS"]
    expected_probe_pins = [
        (round(px, 4), round(py, 4), round(r_pin, 4))
        for px, py, r_pin, _r_ap in fab.probe_bores_xy_rpin_rap_mm
    ]
    assert sorted(probe_pin_circles) == sorted(expected_probe_pins)

    for t in fab.drill_tools:
        assert str(t["tool"]) in dxf_decoded
        assert f"Ø{float(t['diameter_mm']):.3f}" in dxf_decoded
        assert str(t["usage"]) in dxf_decoded

    # 5. SVG 2D engineering blueprint via/probe circle count & drill table parity
    pth_svg_prefix = "SIW Via Fence" if model.filter_kind == "siw_cavity" else "RF Ground Via"
    assert svg_txt.count(f"<title>{pth_svg_prefix} ") == len(fab.pth_vias_xy_d_mm)
    assert svg_txt.count(" Anti-Pad</title>") == len(fab.probe_bores_xy_rpin_rap_mm)
    assert svg_txt.count(" Pin</title>") == len(fab.probe_bores_xy_rpin_rap_mm)
    for t in fab.drill_tools:
        assert f">{t['tool']}<" in svg_txt
        assert f">Ø{float(t['diameter_mm']):.3f}<" in svg_txt
        assert f">{t['count']}<" in svg_txt

    # 6. Standalone PCB BOM parity (extra_drills=None matches explicit extra_drills & fab.drill_tools 1:1)
    assert bom_standalone == bom_explicit
    assert bom_standalone["cpwg_via_count"] == len(fab.cpwg_vias_xy_d_mm)
    assert bom_standalone["via_count"] == len(fab.pth_vias_xy_d_mm) + len(fab.cpwg_vias_xy_d_mm)
    assert bom_standalone["probe_count"] == len(fab.probe_bores_xy_rpin_rap_mm)
    assert bom_standalone["via_count"] + bom_standalone["probe_count"] == expected_total_drills
    assert sum(row["count"] for row in bom_standalone["drill_summary"]) == expected_total_drills
    assert [
        (r["tool"], r["diameter_mm"], r["count"], r["plating"], r["usage"])
        for r in bom_standalone["drill_summary"]
    ] == [
        (t["tool"], t["diameter_mm"], t["count"], t["plating"], t["usage"])
        for t in fab.drill_tools
    ]


def test_pcb_bom_dfm_error_prohibited_and_not_evaluated_truth() -> None:
    """build_pcb_fabrication_bom must surface dfm_error / error / failed / prohibited truthfully."""
    model = build_model_from_payload(
        {
            "filter_kind": "microstrip_hairpin",
            "order": 3,
            "strip_widths_mm": [0.55, 0.55, 0.55],
            "strip_lengths_mm": [11.0, 11.2, 11.0],
            "gaps_mm": [0.25, 0.25],
            "feed_width_mm": 0.65,
            "feed_length_mm": 3.5,
        }
    )

    # 1. Explicit dfm_error with dfm=None -> dfm_all_ok=False, dfm_status="error", surfaced in markdown
    bom_crash = build_pcb_fabrication_bom(model, dfm=None, dfm_error="simulated DFM crash")
    assert bom_crash["dfm_all_ok"] is False
    assert bom_crash["dfm_status"] == "error"
    assert bom_crash["dfm_error"] == "simulated DFM crash"
    assert "ERROR" in bom_crash["markdown"]
    assert "simulated DFM crash" in bom_crash["markdown"]

    # 2. dfm dict reporting status="error" or status="failed" -> dfm_all_ok=False, dfm_status="error"
    for bad_status in ("error", "failed"):
        bom_bad = build_pcb_fabrication_bom(
            model,
            dfm={"status": bad_status, "error": f"rule engine {bad_status}"},
        )
        assert bom_bad["dfm_all_ok"] is False
        assert bom_bad["dfm_status"] == "error"
        assert bom_bad["dfm_error"] == f"rule engine {bad_status}"
        assert "ERROR" in bom_bad["markdown"]
        assert f"rule engine {bad_status}" in bom_bad["markdown"]

    # 3. dfm dict reporting status="prohibited" -> dfm_all_ok=False, dfm_status="prohibited"
    bom_proh = build_pcb_fabrication_bom(
        model,
        dfm={
            "status": "prohibited",
            "process_label": "普通多层 PCB 工艺",
            "prohibited_count": 2,
            "warning_count": 1,
            "pass_count": 3,
        },
    )
    assert bom_proh["dfm_all_ok"] is False
    assert bom_proh["dfm_status"] == "prohibited"
    assert bom_proh["dfm_error"] is None
    assert "PROHIBITED" in bom_proh["markdown"]
    assert "禁止直接投板" in bom_proh["markdown"]

    # 4. Standalone call without dfm or dfm_error -> dfm_status="not_evaluated", dfm_all_ok=True
    bom_none = build_pcb_fabrication_bom(model)
    assert bom_none["dfm_all_ok"] is True
    assert bom_none["dfm_status"] == "not_evaluated"
    assert bom_none["dfm_error"] is None

    # 5. Normal passing DFM dict -> dfm_status="pass", dfm_all_ok=True
    bom_pass = build_pcb_fabrication_bom(
        model,
        dfm={
            "status": "pass",
            "process_label": "高频精密射频制板工艺",
            "prohibited_count": 0,
            "warning_count": 0,
            "pass_count": 6,
        },
    )
    assert bom_pass["dfm_all_ok"] is True
    assert bom_pass["dfm_status"] == "pass"
    assert bom_pass["dfm_error"] is None
    assert "`PASS`" in bom_pass["markdown"]
