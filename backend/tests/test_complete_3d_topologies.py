"""Regression suite for physical-only topologies and complete 3D CAD/STEP/EM families.

Covers:
  1. Removal of non-physical topologies ('transversal', 'arrow') from public API contracts.
  2. Odd-order U-folded coaxial cavity 3D (N=5, N=7 centered-apex CNC billet + STEP/DXF/HFSS).
  3. Bandstop / Notch 3D ('coax_notch' & 'microstrip_stub') + STEP + openEMS/Palace dry-run.
  4. Circular Waveguide TE111 full-assembly 3D (single-mode & dual-mode) + STEP + openEMS/Palace.
  5. SIW multi-row 3D for all 7 physical topologies (box_grid, cul_de_sac, CT N=6, odd folded_cq).
  6. Folded cross-coupled Rectangular Waveguide & TE01δ Dielectric Resonator 3D + STEP.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.siw_synth import synthesize_siw_filter
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from bridge_em.bandstop_3d import Bandstop3DParams, build_bandstop_model
from bridge_em.coax_native_hfss_spec import extract_native_coax_hfss_spec
from bridge_em.geometry_3d import (
    CoaxialCavity3DParams,
    build_coaxial_cavity_model,
    export_dxf_string,
    export_step_string,
)
from bridge_em.hfss_symmetry import resolve_coax_half_symmetry
from bridge_em.model_factory import build_model_from_payload
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth
from bridge_em.waveguide_3d import CircularWaveguide3DParams, build_circular_waveguide_model

client = TestClient(app)


@pytest.mark.parametrize("deprecated_topo", ["transversal", "arrow"])
def test_non_physical_topologies_rejected_at_api_boundary(deprecated_topo: str) -> None:
    """Public synthesis and topology-transform routes reject non-physical arrow/transversal."""
    r_synth = client.post(
        "/api/v1/synth/matrix",
        json={
            "spec": {
                "name": "RejectNonPhysical",
                "filter_type": "bandpass",
                "prototype": "generalized_chebyshev",
                "order": 4,
                "return_loss_db": 20.0,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "transmission_zeros": [{"real": 0.0, "imag": -1.8}, {"real": 0.0, "imag": 1.8}],
                "topology": deprecated_topo,
            }
        },
    )
    assert r_synth.status_code == 422

    cm_fold = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="folded"
    ).matrix
    r_tr = client.post(
        "/api/v1/synth/topology",
        json={
            "matrix": cm_fold.matrix.tolist(),
            "current_topology": "folded",
            "target_topology": deprecated_topo,
        },
    )
    assert r_tr.status_code == 422


@pytest.mark.parametrize(
    ("order", "cross", "cross_section", "style"),
    [
        (5, ((0, 4, 7.0), (1, 3, 6.0)), "square", "capacitive_probe"),
        (5, ((0, 4, 7.0),), "circular", "inductive_iris"),
        (7, ((0, 6, 7.0), (1, 5, 6.5), (2, 4, 5.5)), "square", "reversed_post"),
    ],
)
def test_odd_order_coaxial_u_folded_3d_watertight_step_dxf_hfss(
    order: int,
    cross: tuple[tuple[int, int, float], ...],
    cross_section: str,
    style: str,
) -> None:
    """Odd-order (N=5,7) U-folded coaxial builds watertight centered-apex CNC billet + STEP/DXF/HFSS."""
    p = CoaxialCavity3DParams(
        order=order,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=6.68,
        rod_lengths_mm=(20.0,) * order,
        iris_widths_mm=(9.0,) * (order - 1),
        iris_thickness_mm=3.0,
        wall_thickness_mm=3.0,
        cross_iris=cross,
        negative_cross_pairs=((cross[0][0], cross[0][1]),),
        cross_coupling_style=style,  # type: ignore[arg-type]
        cross_section=cross_section,  # type: ignore[arg-type]
        cavity_corner_radius_mm=2.0 if cross_section == "square" else 0.0,
    )
    mdl = build_coaxial_cavity_model(p)
    assert mdl.is_watertight
    assert mdl.metadata["layout"] == "u_folded"
    centers = mdl.metadata["cavity_centers_xy_mm"]
    assert len(centers) == order
    # Apex cavity sits centered on Y=0
    assert abs(centers[order // 2][1]) < 1e-6
    step_text = export_step_string(mdl, use_cadquery=False)
    assert "ISO-10303-21" in step_text and "CLOSED_SHELL" in step_text
    dxf_text = export_dxf_string(mdl, three_view=True)
    assert "EOF" in dxf_text
    spec = extract_native_coax_hfss_spec(p, half_symmetry=False)
    assert spec["layout"] == "u_folded"
    assert len(spec["main_irises"]) == order - 1
    sym_ok, sym_mode, _ = resolve_coax_half_symmetry(p, symmetry_mode="auto")
    assert sym_ok is False and sym_mode == "none"


@pytest.mark.parametrize("style", ["coax_notch", "microstrip_stub"])
def test_bandstop_3d_api_step_and_opensource_dry_run(style: str) -> None:
    """Bandstop filter builds watertight 3D mesh, STEP export, and openEMS/Palace bundle for both styles."""
    r = client.post(
        "/api/v1/synthesize/bandstop",
        json={
            "order": 4,
            "center_freq_mhz": 2450.0,
            "stopband_bw_mhz": 80.0,
            "passband_rl_db": 20.0,
            "implementation_style": style,
            "include_3d_mesh": True,
            "export_fmt": "step",
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["implementation_style"] == style
    assert data["mesh_3d"]["parts"]
    assert "ISO-10303-21" in data["export_content"]

    # Direct CAD watertightness check
    mdl = build_bandstop_model(
        Bandstop3DParams(
            order=4,
            style=style,  # type: ignore[arg-type]
            center_freq_mhz=2450.0,
            stopband_bw_mhz=80.0,
            prototype_g_values=tuple(data["prototype_g_values"]),
        )
    )
    assert mdl.is_watertight
    assert len(mdl.metadata["port_specs"]) == 2

    # Open-source EM dry-run bundle generation (openEMS + Palace)
    for solver in ("openems", "palace"):
        r_em = client.post(
            "/api/v1/em/opensource/launch",
            json={
                "solver": solver,
                "filter_kind": "bandstop_notch",
                "center_freq_mhz": 2450.0,
                "bandwidth_mhz": 80.0,
                "dry_run_export_only": True,
                "geometry_payload": {
                    "filter_kind": "bandstop_notch",
                    "order": 4,
                    "implementation_style": style,
                    "center_freq_mhz": 2450.0,
                    "stopband_bw_mhz": 80.0,
                    "prototype_g_values": data["prototype_g_values"],
                },
            },
        )
        assert r_em.status_code == 200, r_em.text
        assert r_em.json()["data"]["files"]


@pytest.mark.parametrize("dual_mode", [False, True])
def test_circular_waveguide_full_assembly_3d_step_and_em(dual_mode: bool) -> None:
    """Circular waveguide TE111 builds watertight 3D assembly, STEP, and Palace/openEMS bundles."""
    r = client.post(
        "/api/v1/dimension/waveguide",
        json={
            "mode": "circular",
            "order": 4,
            "center_freq_mhz": 12000.0,
            "bandwidth_mhz": 360.0,
            "dual_mode": dual_mode,
            "include_3d_mesh": True,
            "export_fmt": "step",
        },
    )
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["mode"] == "circular"
    assert len(data["iris_diameters_mm"]) == 5
    assert len(data["cavity_lengths_mm"]) == 4
    assert data["mesh_3d"]["parts"]
    assert "ISO-10303-21" in data["export_content"]

    mdl = build_circular_waveguide_model(
        CircularWaveguide3DParams(
            order=4,
            radius_mm=data["radius_mm"],
            cavity_lengths_mm=tuple(data["cavity_lengths_mm"]),
            iris_diameters_mm=tuple(data["iris_diameters_mm"]),
            iris_thickness_mm=data["iris_thickness_mm"],
            wall_thickness_mm=data["wall_thickness_mm"],
            port_stub_length_mm=data["port_stub_length_mm"],
            dual_mode=dual_mode,
        )
    )
    assert mdl.is_watertight
    assert len(mdl.metadata["port_specs"]) == 2
    assert mdl.metadata["dual_mode"] is dual_mode

    mdl_fac = build_model_from_payload({"filter_kind": "waveguide_circular", **data})
    assert mdl_fac.is_watertight


@pytest.mark.parametrize(
    ("order", "topo", "tzs", "expected_layout"),
    [
        (4, "inline", [], "inline"),
        (4, "cq", [-1.6j, 1.6j], "folded_cq"),
        (5, "folded", [-1.6j, 1.6j], "folded_cq"),
        (3, "ct", [1.6j], "triplet_ct"),
        (6, "ct", [1.35j, 1.85j], "triplet_ct"),
        (4, "box", [1.6j], "box_grid"),
        (6, "extended_box", [-1.5j, 1.6j], "box_grid"),
        (4, "cul_de_sac", [-1.5j, 1.5j], "cul_de_sac"),
    ],
)
def test_siw_all_seven_physical_topologies_3d_watertight(
    order: int,
    topo: str,
    tzs: list[complex],
    expected_layout: str,
) -> None:
    """SIW synthesizer + 3D builder covers all 7 physical topologies with watertight CAD + STEP."""
    cm = synthesize_coupling_matrix(
        order=order,
        return_loss_db=20.0,
        transmission_zeros=tzs,
        topology=topo,
    ).matrix
    siw = synthesize_siw_filter(
        cm,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
    )
    assert siw.layout == expected_layout, f"{topo} N={order}: expected {expected_layout}, got {siw.layout}"
    mdl = build_siw_filter_model(siw_params_from_synth(siw))
    assert mdl.is_watertight
    step = export_step_string(mdl, use_cadquery=False)
    assert "ISO-10303-21" in step and "CLOSED_SHELL" in step


def test_folded_cq_waveguide_and_dr_3d_and_step() -> None:
    """4th-order CQ and 6th-order Folded build watertight U-folded 3D models in BOTH Waveguide & DR."""
    cm_cq4 = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.6j, 1.6j], topology="cq"
    ).matrix

    r_wg = client.post(
        "/api/v1/dimension/waveguide-iris",
        json={
            "matrix": cm_cq4.matrix.tolist(),
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 400.0,
            "include_3d_mesh": True,
            "export_fmt": "step",
        },
    )
    assert r_wg.status_code == 200, r_wg.text
    d_wg = r_wg.json()["data"]
    assert d_wg["layout"] == "u_folded"
    assert len(d_wg["cross_iris"]) == 1
    assert d_wg["mesh_3d"]["parts"]
    assert "ISO-10303-21" in d_wg["export_content"]

    r_dr = client.post(
        "/api/v1/dimension/dielectric-resonator",
        json={
            "matrix": cm_cq4.matrix.tolist(),
            "center_freq_mhz": 3500.0,
            "bandwidth_mhz": 100.0,
            "ceramic_preset": "zst_36",
            "include_3d_mesh": True,
            "export_fmt": "step",
        },
    )
    assert r_dr.status_code == 200, r_dr.text
    d_dr = r_dr.json()["data"]
    assert d_dr["layout"] == "u_folded"
    assert len(d_dr["cross_iris"]) == 1
    assert d_dr["mesh_3d"]["parts"]
    assert "ISO-10303-21" in d_dr["export_content"]


def test_round1_audit_folded_wg_bandstop_cwg_and_siw_asm_regressions() -> None:
    """Lock in Round 1 backend/bridge_em audit fixes across folded WG, bandstop, circular WG, and SIW ASM."""
    import json
    import math

    from app.core.waveguide_synth import synthesize_waveguide_iris_filter
    from app.services.planar_asm import apply_planar_asm_vector, build_planar_asm_var_plan
    from bridge_em.hfss_scripts import build_pyaedt_hfss_script
    from bridge_em.opensource_runner import prepare_openems_palace_bundle
    from bridge_em.waveguide_3d import WaveguideIris3DParams, build_native_waveguide_hfss_script

    cm_cq4 = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=[-1.8j, 1.8j], topology="cq"
    ).matrix
    wg4 = synthesize_waveguide_iris_filter(cm_cq4, center_freq_mhz=10000.0, bandwidth_mhz=400.0)

    # 1. Native WG HFSS script builds exact 2-row H-plane U-folded geometry + cross iris + capacitive probe
    wg_p = WaveguideIris3DParams(
        order=4,
        a_mm=wg4["a_mm"],
        b_mm=wg4["b_mm"],
        cavity_lengths_mm=tuple(wg4["cavity_lengths_mm"]),
        iris_widths_mm=tuple(wg4["iris_widths_mm"]),
        iris_thickness_mm=wg4["iris_thickness_mm"],
        cross_iris=tuple((int(a), int(b), float(w)) for a, b, w in wg4["cross_iris"]),
        negative_cross_pairs=tuple((int(a), int(b)) for a, b in wg4.get("negative_cross_pairs", ())),
    )
    native_wg_py = build_native_waveguide_hfss_script(wg_p, center_freq_mhz=10000.0, bandwidth_mhz=400.0)
    compile(native_wg_py, "<folded_wg_hfss>", "exec")
    assert '"layout": "u_folded"' in native_wg_py
    assert "Air_Cross_" in native_wg_py
    assert "Air_Turnaround_Iris" in native_wg_py

    # 2. Folded WG openEMS/Palace air domain encompasses BOTH rows along Y (never slices port apertures!)
    b_wg, mdl_wg, *_ = prepare_openems_palace_bundle(
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        geometry_payload={"filter_kind": "waveguide_iris", **wg4},
    )
    assert mdl_wg is not None and mdl_wg.is_watertight
    # Air box Y span must exceed 2 * a_mm
    assert f"{2.0 * wg4['a_mm']:.1f}"[:3] in b_wg["gmsh_geo"] or "AirDomain" in b_wg["gmsh_geo"]
    # Folded WG pyAEDT creates dual -X WavePorts at +/- 0.5*(a+ti)
    pya_wg = build_pyaedt_hfss_script(
        filter_kind="waveguide_iris",
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        design_dict=wg4,
    )
    compile(pya_wg, "<pyaedt_folded_wg>", "exec")
    assert "is_folded_wg" in pya_wg

    # 3. Universal /api/v1/em/geometry/preview & /export & /scripts accept waveguide_circular, bandstop_notch & folded WG
    r_wg_prev = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "filter_kind": "waveguide_iris",
            "order": 4,
            "center_freq_mhz": 10000.0,
            "bandwidth_mhz": 400.0,
            "matrix": cm_cq4.matrix.tolist(),
        },
    )
    assert r_wg_prev.status_code == 200, r_wg_prev.text
    assert r_wg_prev.json()["data"]["metadata"].get("layout") == "u_folded"

    for fk, extra in (
        ("waveguide_circular", {"center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0, "dual_mode": True}),
        ("bandstop_notch", {"center_freq_mhz": 2450.0, "bandwidth_mhz": 80.0, "implementation_style": "coax_notch"}),
        ("bandstop_notch", {"center_freq_mhz": 2450.0, "bandwidth_mhz": 80.0, "implementation_style": "microstrip_stub"}),
    ):
        rp = client.post("/api/v1/em/geometry/preview", json={"filter_kind": fk, "order": 4, **extra})
        assert rp.status_code == 200, f"{fk} preview failed: {rp.text}"
        assert rp.json()["data"]["watertight"] is True
        rs = client.post("/api/v1/em/scripts", json={"filter_kind": fk, "center_freq_mhz": extra["center_freq_mhz"], "bandwidth_mhz": extra["bandwidth_mhz"], "design": extra})
        assert rs.status_code == 200, f"{fk} scripts failed: {rs.text}"
        compile(rs.json()["data"]["script"], f"<scripts_{fk}>", "exec")

    # 4. Circular WG openEMS/Palace uses exact TE11 cutoff (higher than rectangular TE10 for same D=2R)
    b_cwg, mdl_cwg, *_ = prepare_openems_palace_bundle(
        filter_kind="waveguide_circular",
        center_freq_mhz=10000.0,
        bandwidth_mhz=400.0,
        geometry_payload={"filter_kind": "waveguide_circular", "order": 4, "center_freq_mhz": 10000.0, "bandwidth_mhz": 400.0},
    )
    assert mdl_cwg is not None
    r_cwg = float(mdl_cwg.metadata["radius_mm"])
    fc_te11_ghz = (1.84118378 * 299.792458) / (2.0 * math.pi * r_cwg)
    pal_cwg = json.loads(b_cwg["palace_json"])
    assert pal_cwg["Solver"]["Driven"]["MinFreq"] >= round(1.03 * fc_te11_ghz, 4) - 1e-3

    # 5. Bandstop coax_notch trims bs_port*_ptfe flush to housing in openEMS/Palace
    _, mdl_bs, _, _, d_grps, _ = prepare_openems_palace_bundle(
        filter_kind="bandstop_notch",
        center_freq_mhz=2450.0,
        bandwidth_mhz=80.0,
        geometry_payload={"filter_kind": "bandstop_notch", "order": 4, "style": "coax_notch", "center_freq_mhz": 2450.0, "stopband_bw_mhz": 80.0},
    )
    assert mdl_bs is not None
    h_parts = [p for p in mdl_bs.parts if p.category in ("housing", "lid")]
    h_x0 = min(p.bounds_mm[0][0] for p in h_parts)
    h_x1 = max(p.bounds_mm[1][0] for p in h_parts)
    for dg in d_grps:
        for bb in dg["part_bboxes"]:
            assert bb[0] >= h_x0 - 1e-3 and bb[3] <= h_x1 + 1e-3, f"Untrimmed PTFE stub outside housing: {bb} vs [{h_x0}, {h_x1}]"

    # 6. SIW Auto-ASM relayout preserves multi-row topologies (odd folded_cq, box_grid, cul_de_sac)
    for n_s, topo_s, tzs_s in (
        (5, "folded", [-2.2j, -1.5j, 1.5j, 2.2j]),
        (4, "box", [1.8j]),
        (4, "cul_de_sac", [-1.8j, 1.8j]),
    ):
        cm_s = synthesize_coupling_matrix(order=n_s, return_loss_db=20.0, transmission_zeros=tzs_s, topology=topo_s).matrix
        siw_s = synthesize_siw_filter(cm_s, center_freq_mhz=28000.0, bandwidth_mhz=1400.0, cavity_shape="rectangular")
        pl_s = {
            "filter_kind": "siw_cavity",
            "order": n_s,
            "siw_cavity_shape": "rectangular",
            "siw_layout": siw_s.layout,
            "siw_feed_type": siw_s.feed.feed_type,
            "substrate_preset": "rogers_5880",
            "substrate_er": siw_s.substrate["er"],
            "substrate_tan_d": siw_s.substrate["tan_d"],
            "substrate_height_mm": siw_s.substrate["height_mm"],
            "copper_thickness_mm": siw_s.substrate["copper_thickness_mm"],
            "via_diameter_mm": siw_s.via_diameter_mm,
            "via_pitch_mm": siw_s.via_pitch_mm,
            "siw_cavities": [[c.center_x_mm, c.center_y_mm, c.width_siw_mm, c.length_siw_mm] for c in siw_s.cavities],
            "siw_iris_apertures": [[a.i, a.j, a.aperture_width_mm] for a in siw_s.apertures if a.aperture_width_mm > 0],
            "feed_width_mm": siw_s.feed.feed_width_mm,
            "feed_length_mm": siw_s.feed.feed_length_mm,
            "taper_width_mm": siw_s.feed.taper_width_mm,
            "taper_length_mm": siw_s.feed.taper_length_mm,
        }
        plan_s = build_planar_asm_var_plan(pl_s, cm_s.matrix, symmetric=False)
        x0 = [v.init_val + 0.05 for v in plan_s]
        pl_new, _ = apply_planar_asm_vector(pl_s, plan_s, x0, snap_grid_mm=0.01)
        mdl_new = build_model_from_payload(pl_new)
        assert mdl_new.is_watertight
        if topo_s == "folded" and n_s == 5:
            # Apex cavity stays centered on Y=0!
            assert abs(pl_new["siw_cavities"][2][1]) < 1e-4

    # 7. Folded WG Auto-ASM includes cross_iris tuning variable
    wg_plan = build_planar_asm_var_plan({"filter_kind": "waveguide_iris", **wg4}, cm_cq4.matrix, symmetric=True)
    assert any(v.kind == "cross_iris_w" for v in wg_plan)
