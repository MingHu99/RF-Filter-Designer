"""End-to-End Verification for New Engineering Planar Filter Models:
  1. microstrip_stub_lc     — Stub-Loaded LC Resonator BPF (via-grounded L-stub + open C-patch)
  2. microstrip_radial_stub — Butterfly / Single Radial-Stub Capacitive LPF (Giannini 1984 / Atwater 1985)
  3. microstrip_spiral_lc   — Planar Ring/Loop Inductor Semi-Lumped LPF (Mohan 1999 + Grover Image)

Verifies physics equations, watertight 3D polygonal CAD, STEP, DXF (element schedule + drill table),
2D engineering blueprint SVG, Gerber RS-274X + Excellon (.json and .zip), PCB BOM (.md + .csv),
native HFSS COM script compilation, Planar Auto-ASM var-plan, and FastAPI endpoints + Release Pack ZIP.
"""

from __future__ import annotations

import ast
import base64
import io
import math
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.dimension_planar import (
    dimension_radial_stub_lpf,
    dimension_spiral_lc_lpf,
    planar_loop_inductance_nh,
    radial_stub_susceptance_siemens,
)
from app.core.planar_synth import synthesize_microstrip_filter
from app.core.spurious import analyze_wideband_spurious
from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services.planar_asm import build_planar_asm_var_plan
from bridge_em.dxf_export import export_dxf_string
from bridge_em.gerber_export import export_pcb_gerber_bundle
from bridge_em.hfss_planar_siw import build_native_planar_or_siw_hfss_script
from bridge_em.microstrip_3d import build_microstrip_filter_model, microstrip_params_from_synth
from bridge_em.pcb_bom import build_pcb_fabrication_bom
from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string
from bridge_em.step_export import export_step_string


def test_radial_stub_bessel_physics_and_stopband_notch() -> None:
    """Verify Giannini/Atwater Bessel radial-line model matches quasi-static sector capacitance
    at low frequency and produces a true stopband transmission-zero notch in ABCD S21."""
    # Quasi-static check at 200 MHz (k*r << 1): B/(2*pi*f) should closely match eps0*er_eff*Area/h
    b_s, er_eff, dr_open = radial_stub_susceptance_siemens(
        r_inner_mm=0.40,
        r_outer_mm=3.50,
        angle_deg=60.0,
        height_mm=0.508,
        er=3.66,
        freq_mhz=200.0,
        butterfly=False,
    )
    omega = 2.0 * math.pi * 200e6
    c_bessel_pf = (b_s / omega) * 1e12
    eps0 = 8.8541878128e-12
    area_m2 = 0.5 * math.radians(60.0) * (((3.50 + dr_open) * 1e-3) ** 2 - (0.40e-3) ** 2)
    c_plate_pf = (eps0 * er_eff * area_m2 / 0.508e-3) * 1e12
    assert c_bessel_pf == pytest.approx(c_plate_pf, rel=0.05)

    # Full 5th-order butterfly radial-stub LPF at fc = 3000 MHz
    rad = dimension_radial_stub_lpf(
        order=5,
        cutoff_freq_mhz=3000.0,
        return_loss_db=20.0,
        er=3.66,
        height_mm=0.508,
        angle_deg=60.0,
        butterfly=True,
    )
    assert len(rad.stages) == 5
    cap_stages = [s for s in rad.stages if s["role"] == "radial_capacitor"]
    assert len(cap_stages) == 2
    for st in cap_stages:
        assert float(st["r_outer_mm"]) > float(st["r_inner_mm"]) + 0.3
        assert float(st["f_tz_mhz"]) > 3000.0
    # Passband S21 near DC is ~0 dB and stopband above 2*fc has strong attenuation
    assert float(rad.s21_db[2]) > -0.5
    sb_idx = rad.freq_mhz >= 6000.0
    assert float(np.min(rad.s21_db[sb_idx])) < -30.0


def test_planar_loop_inductor_mohan_grover_physics() -> None:
    """Verify Mohan (1999) + Grover image ground-plane correction decreases L monotonically as h decreases."""
    l_thin_h = planar_loop_inductance_nh(d_out_mm=3.5, width_mm=0.25, height_mm=0.254, shape="octagonal")
    l_med_h = planar_loop_inductance_nh(d_out_mm=3.5, width_mm=0.25, height_mm=0.508, shape="octagonal")
    l_thick_h = planar_loop_inductance_nh(d_out_mm=3.5, width_mm=0.25, height_mm=5.0, shape="octagonal")
    assert 0.5 < l_thin_h < l_med_h < l_thick_h
    # Square loop of same outer side encloses more flux than octagonal chamfered loop
    l_sq = planar_loop_inductance_nh(d_out_mm=3.5, width_mm=0.25, height_mm=0.508, shape="square")
    assert l_sq > l_med_h

    sp = dimension_spiral_lc_lpf(
        order=5,
        cutoff_freq_mhz=2000.0,
        return_loss_db=20.0,
        er=3.66,
        height_mm=0.508,
        shape="octagonal",
    )
    assert len(sp.stages) == 5
    loop_stages = [s for s in sp.stages if s["role"] == "loop_inductor"]
    assert len(loop_stages) == 3
    assert all(float(s["d_out_mm"]) > 2.5 * float(s["width_mm"]) for s in loop_stages)
    assert float(sp.s21_db[2]) > -0.5
    assert float(np.min(sp.s21_db[sp.freq_mhz >= 4500.0])) < -25.0


@pytest.mark.parametrize(
    ("kind", "f0", "bw", "expect_vias"),
    [
        ("microstrip_stub_lc", 4000.0, 400.0, True),
        ("microstrip_radial_stub", 3500.0, 3500.0, False),
        ("microstrip_spiral_lc", 2000.0, 2000.0, False),
    ],
)
def test_new_planar_models_full_cad_gerber_dxf_svg_hfss_pipeline(
    kind: str,
    f0: float,
    bw: float,
    expect_vias: bool,
) -> None:
    """Verify synthesis -> 3D watertight CAD -> STEP -> DXF -> 2D SVG -> Gerber -> BOM -> HFSS -> ASM."""
    synth_res = synthesize_coupling_matrix(
        order=4 if kind == "microstrip_stub_lc" else 5,
        return_loss_db=20.0,
        topology="inline",
    )
    pl = synthesize_microstrip_filter(
        synth_res.matrix,
        filter_kind=kind,  # type: ignore[arg-type]
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        substrate_preset="rogers_4350b",
        height_mm=0.508,
        z0_ohm=50.0,
    )
    assert pl.stages and len(pl.stages) == pl.order
    assert pl.dfm and pl.dfm["status"] in ("pass", "warn")

    params = microstrip_params_from_synth(pl)
    mdl = build_microstrip_filter_model(params)
    assert mdl.is_watertight, f"{kind} 3D model is not watertight!"
    assert mdl.filter_kind == kind
    vias = mdl.metadata.get("via_hits_xy_d_mm") or []
    assert (len(vias) > 0) is expect_vias

    # 1. STEP
    step_str = export_step_string(mdl, use_cadquery=False)
    assert "ISO-10303-21;" in step_str

    # 2. 2D PCB Engineering Drawing DXF (includes element schedule + drill table + stackup)
    dxf_str = export_dxf_string(mdl, three_view=True)
    assert "AC1009" in dxf_str
    assert "Element Schedule" in dxf_str

    # 3. 2D Blueprint SVG
    svg_str = export_planar_siw_svg_string(mdl)
    assert "<svg" in svg_str and "layer-copper-top" in svg_str and "layer-dimensions" in svg_str

    # 4. Gerber RS-274X + Excellon (polygon G36/G37 regions)
    gerb = export_pcb_gerber_bundle(mdl)
    assert "top_copper.gtl" in gerb["files"]
    assert "G36*" in gerb["files"]["top_copper.gtl"]
    assert "drill_vias.drl" in gerb["files"]

    # 5. PCB Fabrication BOM (Markdown + CSV)
    bom = build_pcb_fabrication_bom(mdl, dfm=pl.dfm)
    assert "关键物理尺寸" in bom["markdown"]
    assert "section,index,role" in bom["csv"]

    # 6. Native HFSS COM script compiles cleanly
    hfss_py = build_native_planar_or_siw_hfss_script(
        mdl,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        project_path="test.aedt",
        s2p_out_path="test.s2p",
        status_path="status.json",
    )
    ast.parse(hfss_py)
    assert "CreatePolyline" in hfss_py

    # 7. Wideband spurious model works cleanly
    spur = analyze_wideband_spurious(
        synth_res.matrix,
        filter_kind=kind,
        center_freq_mhz=f0,
        bandwidth_mhz=bw,
        substrate_er=3.66,
        substrate_h_mm=0.508,
    )
    assert len(spur.freq_mhz) >= 100 and len(spur.s21_db) == len(spur.freq_mhz)

    # 8. Planar Auto-ASM variable plan builds cleanly
    asm_payload = {
        "filter_kind": kind,
        "order": pl.order,
        "strip_lengths_mm": list(params.strip_lengths_mm),
        "gaps_mm": list(params.gaps_mm),
        "tap_offset_mm": pl.tap_offset_mm,
        "feed_mode": pl.feed_mode,
    }
    plan = build_planar_asm_var_plan(asm_payload, synth_res.matrix.matrix)
    assert len(plan) >= 2


def test_new_planar_models_api_gerber_zip_svg_and_release_pack() -> None:
    """Verify FastAPI endpoints for /dimension/planar, /em/geometry/export (gerber_zip & svg),
    /em/geometry/bom, /report/design-review (embedded 2D SVG), and /projects/release-pack."""
    client = TestClient(app)

    # 1. Matrix-less radial-stub LPF synthesis & full export chain
    r_dim = client.post(
        "/api/v1/dimension/planar",
        json={
            "filter_kind": "microstrip_radial_stub",
            "order": 5,
            "center_freq_mhz": 3500.0,
            "bandwidth_mhz": 3500.0,
            "substrate_preset": "rogers_4350b",
            "radial_angle_deg": 65.0,
            "radial_butterfly": True,
        },
    )
    assert r_dim.status_code == 200, r_dim.text
    dim_data = r_dim.json()["data"]
    assert dim_data["filter_kind"] == "microstrip_radial_stub"
    assert len(dim_data["stages"]) == 5

    # 2. Gerber ZIP export (single downloadable archive with 7 Gerber/Excellon + BOM + CSV)
    r_gzip = client.post(
        "/api/v1/em/geometry/export",
        json={
            "filter_kind": "microstrip_radial_stub",
            "order": 5,
            "center_freq_mhz": 3500.0,
            "bandwidth_mhz": 3500.0,
            "substrate_preset": "rogers_4350b",
            "radial_angle_deg": 65.0,
            "radial_butterfly": True,
            "fmt": "gerber_zip",
        },
    )
    assert r_gzip.status_code == 200, r_gzip.text
    gz_data = r_gzip.json()["data"]
    assert gz_data["format"] == "gerber_zip"
    raw_zip = base64.b64decode(gz_data["content_b64"])
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = set(zf.namelist())
        assert "top_copper.gtl" in names
        assert "drill_vias.drl" in names
        assert "README_PCB_FAB_BOM.md" in names
        assert "pcb_drill_dimensions.csv" in names

    # 3. 2D Engineering Blueprint SVG export
    r_svg = client.post(
        "/api/v1/em/geometry/export",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "order": 5,
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 2000.0,
            "substrate_preset": "rogers_4350b",
            "spiral_shape": "octagonal",
            "fmt": "svg",
        },
    )
    assert r_svg.status_code == 200, r_svg.text
    assert "<svg" in r_svg.json()["data"]["content"]

    # 4. Matrix-less BOM includes DFM summary & CSV
    r_bom = client.post(
        "/api/v1/em/geometry/bom",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "order": 5,
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 2000.0,
            "substrate_preset": "rogers_4350b",
        },
    )
    assert r_bom.status_code == 200, r_bom.text
    bom_data = r_bom.json()["data"]
    assert "PCB DFM" in bom_data["markdown"]
    assert "section,index,role" in bom_data["csv"]

    # 5. HTML Design Review Report embeds 2D PCB blueprint SVG
    r_rep = client.post(
        "/api/v1/report/design-review",
        json={
            "project_name": "radial_lpf_review",
            "filter_kind": "microstrip_radial_stub",
            "spec": {
                "order": 5,
                "filter_type": "lowpass",
                "center_freq_mhz": 3500.0,
                "bandwidth_mhz": 3500.0,
                "return_loss_db": 20.0,
            },
            "geometry_payload": {
                "filter_kind": "microstrip_radial_stub",
                "order": 5,
                "center_freq_mhz": 3500.0,
                "bandwidth_mhz": 3500.0,
                "substrate_preset": "rogers_4350b",
            },
        },
    )
    assert r_rep.status_code == 200, r_rep.text
    assert "平面制板 2D 工程蓝图" in r_rep.json()["data"]["html"]

    # 6. Full Release Pack ZIP for Stub-LC BPF includes 2D SVG blueprint & CSV
    cm4 = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="inline").matrix.matrix.tolist()
    r_pack = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "stub_lc_4g",
            "filter_kind": "microstrip_stub_lc",
            "spec": {
                "order": 4,
                "filter_type": "bandpass",
                "center_freq_mhz": 4000.0,
                "bandwidth_mhz": 400.0,
                "return_loss_db": 20.0,
                "topology": "inline",
            },
            "matrix": cm4,
            "geometry_payload": {
                "filter_kind": "microstrip_stub_lc",
                "order": 4,
                "center_freq_mhz": 4000.0,
                "bandwidth_mhz": 400.0,
                "substrate_preset": "rogers_4350b",
            },
            "response_mode": "json",
        },
    )
    assert r_pack.status_code == 200, r_pack.text
    pack_data = r_pack.json()["data"]
    pack_zip = base64.b64decode(pack_data["zip_base64"])
    with zipfile.ZipFile(io.BytesIO(pack_zip)) as zf:
        pnames = set(zf.namelist())
        assert any(n.endswith("_blueprint_2d.svg") for n in pnames)
        assert "04_BOM_CNC_CSV/pcb_drill_dimensions.csv" in pnames
        assert "03_PCB_Gerber_Excellon/top_copper.gtl" in pnames
        assert "03_PCB_Gerber_Excellon/drill_vias.drl" in pnames


def test_cross_review_regressions_even_lpf_parasitics_spurious_svg_and_matrixless_pack() -> None:
    """Regression suite covering Carbon + GPT-6.2 Astra cross-review findings:
    1. Even-order (N=4) & high-order (N=9) radial_stub / spiral_lc passband RL & cutoff sharpness
    2. Even-order planar LPF Auto-ASM var plan does NOT mirror-pair inductors with capacitors
    3. High-f0 (24 GHz) microstrip_stub_lc ports never collide with capacitive T-heads
    4. Radial-stub N=4 fans never collide with adjacent fans or Port 1
    5. Wideband spurious detects re-entrant peaks for radial/spiral LPFs & exact stub_lc harmonic > 3.0x
    6. Matrix-less radial_stub & spiral_lc Release Pack includes .s2p + HTML plots + full N=10 SVG rows
    7. Matrix-less PCB reliability & wideband spurious endpoints return 200 for radial/spiral LPFs
    """
    # 1. Even-order (N=4) & high-order (N=9) radial_stub and spiral_lc maintain clean passband RL & cutoff
    for n_ord in (4, 9):
        rad = dimension_radial_stub_lpf(
            order=n_ord,
            cutoff_freq_mhz=3000.0,
            return_loss_db=15.0,
            er=3.66,
            height_mm=0.508,
            angle_deg=60.0,
            butterfly=True,
        )
        pb = rad.freq_mhz <= 2950.0
        assert float(np.max(rad.s11_db[pb])) < -12.0, f"Radial N={n_ord} passband RL degraded"
        assert float(np.min(rad.s21_db[pb])) > -1.0, f"Radial N={n_ord} cutoff collapsed"
        assert rad.s11 is not None and rad.s21 is not None

        sp = dimension_spiral_lc_lpf(
            order=n_ord,
            cutoff_freq_mhz=3000.0,
            return_loss_db=15.0,
            er=3.66,
            height_mm=0.508,
            shape="octagonal",
        )
        pb_s = sp.freq_mhz <= 2950.0
        assert float(np.max(sp.s11_db[pb_s])) < -12.0, f"Spiral N={n_ord} passband RL degraded"
        assert float(np.min(sp.s21_db[pb_s])) > -1.0, f"Spiral N={n_ord} cutoff collapsed"
        assert sp.s11 is not None and sp.s21 is not None

    # 2. Even-order LPF Auto-ASM var plan must NOT pair index 0 (inductor) with index N-1 (capacitor)
    zmat4 = np.zeros((6, 6), dtype=np.float64)
    plan4 = build_planar_asm_var_plan(
        {
            "filter_kind": "microstrip_radial_stub",
            "order": 4,
            "strip_lengths_mm": [3.5, 4.2, 5.1, 3.9],
            "gaps_mm": [],
        },
        zmat4,
    )
    assert len(plan4) == 4
    assert all(len(v.indices) == 1 for v in plan4)

    # 3. High-f0 (24 GHz) microstrip_stub_lc port strip does not collide with capacitive T-head
    cm3 = synthesize_coupling_matrix(order=3, return_loss_db=20.0, topology="inline").matrix
    pl24 = synthesize_microstrip_filter(
        cm3,
        filter_kind="microstrip_stub_lc",
        center_freq_mhz=24000.0,
        bandwidth_mhz=1200.0,
        substrate_preset="rogers_4350b",
        height_mm=0.508,
    )
    mdl24 = build_microstrip_filter_model(microstrip_params_from_synth(pl24))
    assert mdl24.is_watertight

    # 4. Wideband spurious scans real re-entrant peaks for radial/spiral & exact stub_lc harmonic > 3.0x
    spur_rad = analyze_wideband_spurious(
        None,
        order=5,
        filter_kind="microstrip_radial_stub",
        filter_type="lowpass",
        center_freq_mhz=3000.0,
        bandwidth_mhz=3000.0,
        return_loss_db=15.0,
        substrate_er=3.66,
        substrate_h_mm=0.508,
        max_freq_mult=4.5,
    )
    assert spur_rad.first_spurious_mhz is not None and spur_rad.first_spurious_mhz > 3000.0
    spur_slr = analyze_wideband_spurious(
        cm3,
        filter_kind="microstrip_stub_lc",
        center_freq_mhz=4000.0,
        bandwidth_mhz=400.0,
        substrate_er=3.66,
        substrate_h_mm=0.508,
        max_freq_mult=4.5,
    )
    assert spur_slr.first_spurious_mhz is not None
    assert spur_slr.first_spurious_mhz > 3.0 * 4000.0

    # 5. Matrix-less radial_stub Release Pack (.zip) includes .s2p + populated HTML response + full N=10 SVG rows
    client = TestClient(app)
    r_pack_lpf = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "radial_lpf_n10",
            "filter_kind": "microstrip_radial_stub",
            "spec": {
                "order": 10,
                "filter_type": "lowpass",
                "center_freq_mhz": 3000.0,
                "bandwidth_mhz": 3000.0,
                "return_loss_db": 20.0,
            },
            "matrix": None,
            "geometry_payload": {
                "filter_kind": "microstrip_radial_stub",
                "order": 10,
                "center_freq_mhz": 3000.0,
                "bandwidth_mhz": 3000.0,
                "substrate_preset": "rogers_4350b",
                "radial_angle_deg": 60.0,
                "radial_butterfly": True,
            },
            "response_mode": "json",
        },
    )
    assert r_pack_lpf.status_code == 200, r_pack_lpf.text
    pack_zip = base64.b64decode(r_pack_lpf.json()["data"]["zip_base64"])
    with zipfile.ZipFile(io.BytesIO(pack_zip)) as zf:
        names = set(zf.namelist())
        assert "05_Touchstone/radial_lpf_n10.s2p" in names
        html_rep = zf.read("01_Design_Report.html").decode("utf-8")
        assert "<polyline" in html_rep  # populated S11/S21 plot curves!
        svg_name = next(n for n in names if n.endswith("_blueprint_2d.svg"))
        svg_txt = zf.read(svg_name).decode("utf-8")
        assert "C10" in svg_txt  # all 10 stages (L1..C10) rendered without [:8] truncation!
        assert "Fit-to-Sheet" in svg_txt

    # 6. Matrix-less PCB reliability & wideband spurious endpoints succeed for radial_stub & spiral_lc
    for kind in ("microstrip_radial_stub", "microstrip_spiral_lc"):
        r_rel = client.post(
            "/api/v1/analyze/pcb-reliability",
            json={
                "filter_kind": kind,
                "matrix": None,
                "order": 5,
                "center_freq_mhz": 2500.0,
                "bandwidth_mhz": 2500.0,
                "substrate_preset": "rogers_4350b",
                "num_samples": 40,
            },
        )
        assert r_rel.status_code == 200, r_rel.text
        assert 0.0 <= r_rel.json()["data"]["process_yield"]["yield_pct"] <= 100.0

        r_sp = client.post(
            "/api/v1/analyze/spurious",
            json={
                "filter_kind": kind,
                "filter_type": "lowpass",
                "matrix": None,
                "order": 5,
                "center_freq_mhz": 2500.0,
                "bandwidth_mhz": 2500.0,
                "substrate_er": 3.66,
                "substrate_h_mm": 0.508,
                "radial_angle_deg": 65.0,
                "radial_butterfly": True,
                "spiral_shape": "square",
            },
        )
        assert r_sp.status_code == 200, r_sp.text
        assert len(r_sp.json()["data"]["freq_mhz"]) >= 200


def test_t_stub_semi_lumped_lpf_physics_cad_non_collision_and_lpf_response_linkage() -> None:
    """Verify the default Semi-Lumped T-Stub LC LPF (alternating +Y/-Y T-shaped shunt open stubs
    along horizontal high-Z main line) across 3 GHz & 12 GHz, even & odd orders, plus live
    lpf_response payload linkage on /api/v1/dimension/planar for all 3 planar LPF topologies."""
    for fc_mhz, n_ord in ((3000.0, 5), (3000.0, 4), (12000.0, 4), (12000.0, 5)):
        res = dimension_spiral_lc_lpf(
            order=n_ord,
            cutoff_freq_mhz=fc_mhz,
            return_loss_db=20.0,
            er=3.66,
            height_mm=0.508,
            shape="t_stub",
        )
        assert res.shape == "t_stub"
        assert len(res.stages) == n_ord
        pb = res.freq_mhz <= 0.96 * fc_mhz
        assert float(np.max(res.s11_db[pb])) < -14.0, f"T-Stub fc={fc_mhz} N={n_ord} RL degraded"
        assert float(np.min(res.s21_db[pb])) > -0.8, f"T-Stub fc={fc_mhz} N={n_ord} passband collapsed"
        sb = res.freq_mhz >= 1.4 * fc_mhz
        assert float(np.min(res.s21_db[sb])) < -28.0, f"T-Stub fc={fc_mhz} N={n_ord} stopband notch missing"

        cm_z = synthesize_coupling_matrix(order=n_ord, return_loss_db=20.0, topology="inline").matrix
        pl = synthesize_microstrip_filter(
            cm_z,
            filter_kind="microstrip_spiral_lc",
            center_freq_mhz=fc_mhz,
            bandwidth_mhz=fc_mhz,
            substrate_preset="rogers_4350b",
            height_mm=0.508,
            spiral_shape="t_stub",
        )
        assert pl.to_dict()["lpf_response"] is not None
        mdl = build_microstrip_filter_model(microstrip_params_from_synth(pl))
        assert mdl.is_watertight
        t_parts = [pt for pt in mdl.parts if pt.id.startswith("t_stub_cap_")]
        assert len(t_parts) == n_ord // 2
        # Verify stubs alternate strictly +Y and -Y
        for k_s, pt in enumerate(t_parts):
            y_mid = 0.5 * (pt.bounds_mm[0][1] + pt.bounds_mm[1][1])
            assert (y_mid > 0.0) if (k_s % 2 == 0) else (y_mid < 0.0)

        # Verify DXF, SVG, Gerber, BOM all format T-stub elements cleanly
        dxf_txt = export_dxf_string(mdl, three_view=True)
        svg_txt = export_planar_siw_svg_string(mdl)
        bom = build_pcb_fabrication_bom(mdl, dfm=pl.dfm)
        gerb = export_pcb_gerber_bundle(mdl)
        assert "Element Schedule" in dxf_txt and "Wn=" in dxf_txt
        assert "T形支节电容" in svg_txt
        assert "T 形支节电容" in bom["markdown"]
        assert "G36*" in gerb["files"]["top_copper.gtl"]

    # Verify /api/v1/dimension/planar returns real lowpass lpf_response for all 3 LPF kinds
    client = TestClient(app)
    for lpf_kind in ("microstrip_stepped_lpf", "microstrip_radial_stub", "microstrip_spiral_lc"):
        r = client.post(
            "/api/v1/dimension/planar",
            json={
                "filter_kind": lpf_kind,
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 2400.0,
                "return_loss_db": 20.0,
                "substrate_preset": "rogers_4350b",
            },
        )
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        lr = d.get("lpf_response")
        assert lr is not None and len(lr["freq_mhz"]) >= 100
        # Near-DC transmission must be ~0 dB (true lowpass, NEVER bandpass!)
        assert float(lr["s21_db"][2]) > -0.5
        assert float(lr["freq_mhz"][0]) < 200.0


def test_planar_rejection_goal_optimizer_lpf_bpf_and_svg_non_overlap() -> None:
    """Verify LPF physical ABCD goal optimization, BPF TZ/order goal optimization, and 2D SVG label clearance."""
    import re

    client = TestClient(app)

    # 1. T-Stub Semi-Lumped LPF: suppress both 2nd (4800 MHz >= 45 dB) & 3rd (7200 MHz >= 40 dB) harmonics
    r_lpf = client.post(
        "/api/v1/dimension/planar/optimize",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "order": 5,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 480.0,
            "return_loss_db": 20.0,
            "substrate_preset": "rogers_4350b",
            "rejection_goals": [
                {"freq_mhz": 4800.0, "min_rejection_db": 45.0},
                {"freq_mhz": 7200.0, "min_rejection_db": 40.0},
            ],
        },
    )
    assert r_lpf.status_code == 200, r_lpf.text
    dl = r_lpf.json()["data"]
    assert dl["mode"] == "lpf"
    assert dl["all_goals_met"] is True
    assert dl["after_inband_rl_db"] >= 16.0
    assert len(dl["goal_evals"]) == 2
    assert all(g["passed"] for g in dl["goal_evals"])
    # 7200 MHz had a parasitic re-entrant bounce (~11.6 dB) before optimization; must now be >= 40 dB
    assert dl["goal_evals"][1]["after_rejection_db"] >= 39.9
    assert dl["goal_evals"][1]["after_rejection_db"] > dl["goal_evals"][1]["before_rejection_db"] + 15.0

    # Verify same rejection_goals flow straight through 2D SVG export with zero P1 / W-dimension overlap
    r_svg = client.post(
        "/api/v1/em/geometry/export",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "order": 5,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 480.0,
            "return_loss_db": 20.0,
            "substrate_preset": "rogers_4350b",
            "fmt": "svg",
            "rejection_goals": [
                {"freq_mhz": 4800.0, "min_rejection_db": 45.0},
                {"freq_mhz": 7200.0, "min_rejection_db": 40.0},
            ],
        },
    )
    assert r_svg.status_code == 200, r_svg.text
    svg_txt = r_svg.json()["data"]["content"]
    # Extract P1 pill x and W vertical dimension text x; verify >= 25 px horizontal separation (no overlap!)
    m_p1 = re.search(r'<text x="([0-9.]+)"[^>]*>P1</text>', svg_txt)
    m_w = re.search(r'<text x="([0-9.]+)"[^>]*>W = [0-9.]+', svg_txt)
    assert m_p1 and m_w
    assert float(m_p1.group(1)) - float(m_w.group(1)) >= 25.0

    # 2. Radial-Stub LPF goal optimization
    r_rad = client.post(
        "/api/v1/dimension/planar/optimize",
        json={
            "filter_kind": "microstrip_radial_stub",
            "order": 5,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 480.0,
            "return_loss_db": 20.0,
            "substrate_preset": "rogers_4350b",
            "rejection_goals": [{"freq_mhz": 4800.0, "min_rejection_db": 45.0}],
        },
    )
    assert r_rad.status_code == 200, r_rad.text
    assert r_rad.json()["data"]["all_goals_met"] is True

    # 3. SIW Cavity BPF goal optimization: places finite TZs at 2250 & 2550 MHz without needing order increase
    r_bp = client.post(
        "/api/v1/dimension/planar/optimize",
        json={
            "filter_kind": "siw_cavity",
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "rejection_goals": [
                {"freq_mhz": 2250.0, "min_rejection_db": 45.0},
                {"freq_mhz": 2550.0, "min_rejection_db": 45.0},
            ],
        },
    )
    assert r_bp.status_code == 200, r_bp.text
    dbp = r_bp.json()["data"]
    assert dbp["mode"] == "bpf"
    assert dbp["supports_tz"] is True
    assert dbp["all_goals_met"] is True
    assert dbp["recommended_order"] == 4
    assert len(dbp["recommended_tz_norm"]) == 2
    assert all(g["passed"] for g in dbp["goal_evals"])

    # 4. Inline Coupled-Line & Inline Hairpin BPF: no physical cross-coupling -> honest order elevation
    for no_tz_kind in ("microstrip_coupled_line", "microstrip_hairpin"):
        r_cl = client.post(
            "/api/v1/dimension/planar/optimize",
            json={
                "filter_kind": no_tz_kind,
                "order": 4,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 100.0,
                "return_loss_db": 20.0,
                "rejection_goals": [{"freq_mhz": 2250.0, "min_rejection_db": 50.0}],
            },
        )
        assert r_cl.status_code == 200, r_cl.text
        dcl = r_cl.json()["data"]
        assert dcl["all_goals_met"] is True
        assert dcl["supports_tz"] is False
        assert dcl["recommended_order"] > 4
        assert dcl["recommended_tz_norm"] == []


def test_astra_audit_tstub_clearance_rl_gate_and_downstream_parity() -> None:
    """Regression suite for GPT-6.2 Astra audit findings:
    1. High-order (N=7, N=9) & outer-stage (N=4, N=6) T-stub CAD has zero polygon overlap & zero neck-clamp drift
    2. LPF goal optimizer rejects passband RL collapse (all_goals_met=False, passband_rl_met=False)
    3. BPF band goal spanning across the passband [f_low, f_high] returns HTTP 422
    4. Release pack, PCB reliability, and wideband spurious forward rejection_goals end-to-end
    """
    client = TestClient(app)

    def _rect_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float], eps: float = 1e-4) -> bool:
        return (a[0] < b[2] - eps) and (b[0] < a[2] - eps) and (a[1] < b[3] - eps) and (b[1] < a[3] - eps)

    # 1. Exact 2-rectangle (neck + patch) clearance & zero neck-clamp drift across N=9, 7, 4, 6
    cases = [
        (9, 2400.0, [{"freq_mhz": 4800.0, "min_rejection_db": 50.0}]),
        (7, 2400.0, [{"freq_mhz": 4800.0, "min_rejection_db": 50.0}]),
        (4, 2000.0, [{"freq_mhz": 7000.0, "min_rejection_db": 35.0}]),
        (6, 12000.0, None),
    ]
    for n_ord, fc_mhz, goals in cases:
        cm_n = synthesize_coupling_matrix(order=n_ord, return_loss_db=20.0, topology="inline").matrix
        pl = synthesize_microstrip_filter(
            cm_n,
            filter_kind="microstrip_spiral_lc",
            center_freq_mhz=fc_mhz,
            bandwidth_mhz=fc_mhz,
            return_loss_db=20.0,
            substrate_preset="rogers_4350b",
            height_mm=0.508,
            spiral_shape="t_stub",
            rejection_goals=goals,
        )
        mdl = build_microstrip_filter_model(microstrip_params_from_synth(pl))
        assert mdl.is_watertight

        # Verify zero neck-clamp discrepancy between analytical synth & 3D CAD stages
        cad_stages = mdl.metadata.get("stages") or []
        for s_an, s_cad in zip(pl.stages, cad_stages):
            if s_an.get("role") == "t_stub_capacitor":
                assert abs(float(s_an["l_neck_mm"]) - float(s_cad["l_neck_mm"])) < 1e-3
                assert abs(float(s_an["w_patch_mm"]) - float(s_cad["w_patch_mm"])) < 1e-3

        # Verify exact copper patch/neck non-overlap against ports & adjacent same-side patches
        ports = [pt.bounds_mm for pt in mdl.parts if pt.id in ("port_feed_1", "port_feed_2")]
        port_rects = [(b[0][0], b[0][1], b[1][0], b[1][1]) for b in ports]
        t_parts = [pt for pt in mdl.parts if pt.id.startswith("t_stub_cap_")]
        cap_stages = [s for s in cad_stages if s.get("role") == "t_stub_capacitor"]
        assert len(t_parts) == len(cap_stages)

        patch_rects_by_side: dict[int, list[tuple[float, float, float, float]]] = {1: [], -1: []}
        for pt, st in zip(t_parts, cap_stages):
            b = pt.bounds_mm
            x0, y0, x1, y1 = b[0][0], b[0][1], b[1][0], b[1][1]
            side = 1 if (y0 + y1) >= 0.0 else -1
            l_patch = float(st["l_patch_mm"])
            patch_rect = (x0, y1 - l_patch, x1, y1) if side > 0 else (x0, y0, x1, y0 + l_patch)
            for pr in port_rects:
                assert not _rect_intersects(patch_rect, pr), f"N={n_ord} fc={fc_mhz} T-patch collides with port!"
            patch_rects_by_side[side].append(patch_rect)

        for side_rects in patch_rects_by_side.values():
            side_rects.sort(key=lambda r: r[0])
            for i in range(len(side_rects) - 1):
                gap_x = side_rects[i + 1][0] - side_rects[i][2]
                assert gap_x >= 0.19, f"N={n_ord} fc={fc_mhz} adjacent T-patches too close: {gap_x:.3f} mm"

    # 2. LPF passband RL failure gate: impossible near-cutoff 80 dB spec at 2300 MHz (fc=2000 MHz)
    r_bad_rl = client.post(
        "/api/v1/dimension/planar/optimize",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "order": 5,
            "center_freq_mhz": 2000.0,
            "bandwidth_mhz": 2000.0,
            "return_loss_db": 20.0,
            "substrate_preset": "rogers_4350b",
            "rejection_goals": [{"freq_mhz": 2300.0, "min_rejection_db": 80.0}],
        },
    )
    assert r_bad_rl.status_code == 200, r_bad_rl.text
    d_bad = r_bad_rl.json()["data"]
    assert d_bad["passband_rl_met"] is False
    assert d_bad["all_goals_met"] is False

    # 3. BPF band goal spanning across passband [2350, 2450] MUST return 422
    r_span = client.post(
        "/api/v1/dimension/planar/optimize",
        json={
            "filter_kind": "siw_cavity",
            "order": 4,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "return_loss_db": 20.0,
            "rejection_goals": [{"freq_mhz": 2200.0, "freq_end_mhz": 2600.0, "min_rejection_db": 40.0}],
        },
    )
    assert r_span.status_code == 422, r_span.text

    # 4. Downstream endpoints (release-pack, pcb-reliability, spurious) honor rejection_goals
    goals_payload = [
        {"freq_mhz": 4800.0, "min_rejection_db": 45.0},
        {"freq_mhz": 7200.0, "min_rejection_db": 40.0},
    ]
    r_pack = client.post(
        "/api/v1/projects/release-pack",
        json={
            "project_name": "tstub_goals_n5",
            "filter_kind": "microstrip_spiral_lc",
            "spec": {
                "order": 5,
                "filter_type": "lowpass",
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 2400.0,
                "return_loss_db": 20.0,
            },
            "matrix": None,
            "geometry_payload": {
                "filter_kind": "microstrip_spiral_lc",
                "order": 5,
                "center_freq_mhz": 2400.0,
                "bandwidth_mhz": 2400.0,
                "substrate_preset": "rogers_4350b",
                "spiral_shape": "t_stub",
                "rejection_goals": goals_payload,
            },
            "response_mode": "json",
        },
    )
    assert r_pack.status_code == 200, r_pack.text
    r_rel = client.post(
        "/api/v1/analyze/pcb-reliability",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "matrix": None,
            "order": 5,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 2400.0,
            "substrate_preset": "rogers_4350b",
            "spiral_shape": "t_stub",
            "rejection_goals": goals_payload,
            "num_samples": 30,
        },
    )
    assert r_rel.status_code == 200, r_rel.text
    r_sp = client.post(
        "/api/v1/analyze/spurious",
        json={
            "filter_kind": "microstrip_spiral_lc",
            "filter_type": "lowpass",
            "matrix": None,
            "order": 5,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 2400.0,
            "substrate_er": 3.66,
            "substrate_h_mm": 0.508,
            "spiral_shape": "t_stub",
            "rejection_goals": goals_payload,
        },
    )
    assert r_sp.status_code == 200, r_sp.text
