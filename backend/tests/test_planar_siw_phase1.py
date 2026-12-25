"""Phase 1 verification tests: Commercial RF Substrate Catalog, PCB/SIW DFM, SIW (Rect/Circ/Hex) & 5 Microstrip Topologies."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.planar_synth import (  # noqa: E402
    douville_james_miter_cut_mm,
    synthesize_microstrip_filter,
)
from app.core.siw_synth import recommend_siw_via_params, synthesize_siw_filter  # noqa: E402
from app.core.substrate_catalog import (  # noqa: E402
    SUBSTRATE_CATALOG,
    effective_surface_resistance_ohm,
    groisse_roughness_factor,
    list_substrate_presets,
    resolve_substrate,
)
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.dfm_pcb import evaluate_microstrip_dfm_rules, evaluate_siw_dfm_rules  # noqa: E402


def test_substrate_catalog_and_roughness_physics() -> None:
    """Verify commercial RF laminate catalog presets, overrides, and Groisse roughness monotonicity."""
    cat = list_substrate_presets()
    assert len(cat["substrates"]) >= 10
    assert 50.0 in cat["standard_impedances_ohm"] and 75.0 in cat["standard_impedances_ohm"]

    for sid in ("rogers_5880", "rogers_3003", "rogers_4003c", "rogers_4350b", "rogers_6010lm", "alumina_996", "fused_quartz"):
        assert sid in SUBSTRATE_CATALOG
        res = resolve_substrate(sid)
        assert res["er"] >= 2.0 and res["tan_d"] > 0.0 and res["height_mm"] > 0.0

    # Override thickness while keeping catalog er/tan_d
    r5880 = resolve_substrate("rogers_5880", height_mm=0.508)
    assert r5880["er"] == pytest.approx(2.20, abs=1e-6)
    assert r5880["height_mm"] == pytest.approx(0.508, abs=1e-6)

    # Groisse roughness factor increases strictly with Rq at 28 GHz
    ks = [groisse_roughness_factor(28000.0, 5.8e7, rq) for rq in (0.0, 0.05, 0.35, 0.60, 1.10, 1.80)]
    assert ks[0] == pytest.approx(1.0, abs=1e-9)
    assert all(ks[i] < ks[i + 1] for i in range(len(ks) - 1))
    assert ks[-1] <= 2.0
    assert effective_surface_resistance_ohm(28000.0, 5.8e7, 1.10) > effective_surface_resistance_ohm(28000.0, 5.8e7, 0.05)


def test_pcb_and_siw_dfm_redlines() -> None:
    """Verify PCB and SIW DFM rules cleanly flag prohibited etch/drill/leakage/box-mode violations."""
    ok_ms = evaluate_microstrip_dfm_rules(
        strip_widths_mm=[1.10, 0.85],
        gaps_mm=[0.22, 0.35],
        substrate_height_mm=0.508,
        er=3.66,
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        process_tier="rf_precision_pcb",
    )
    assert ok_ms["status"] == "pass" and ok_ms["prohibited_count"] == 0

    bad_ms = evaluate_microstrip_dfm_rules(
        strip_widths_mm=[0.04],
        gaps_mm=[0.05],
        substrate_height_mm=0.508,
        er=3.66,
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        enclosure_width_mm=18.0,  # fc_box = 8.33 GHz < 10.3 GHz -> prohibited box mode!
        enclosure_height_mm=6.0,
        process_tier="standard_pcb",
    )
    assert bad_ms["status"] == "prohibited"
    bad_cats = {r["category"] for r in bad_ms["rules"] if r["severity"] == "prohibited"}
    assert {"min_trace_width", "min_coupling_gap", "enclosure_box_mode"}.issubset(bad_cats)

    bad_siw = evaluate_siw_dfm_rules(
        cavity_span_mm=5.2,
        via_diameter_mm=0.30,
        via_pitch_mm=0.80,  # p/d = 2.67 > 2.25 -> leakage prohibited
        substrate_height_mm=3.5,  # h/d = 11.7 > 10 -> aspect ratio prohibited
        er=2.20,
        center_freq_mhz=28000.0,
        process_tier="rf_precision_pcb",
    )
    assert bad_siw["status"] == "prohibited"
    bad_siw_cats = {r["category"] for r in bad_siw["rules"] if r["severity"] == "prohibited"}
    assert {"via_pitch_ratio", "via_drill_aspect"}.issubset(bad_siw_cats)


def test_siw_three_cavity_shapes_and_feed_transitions() -> None:
    """Verify Rectangular, Circular, and Hexagonal SIW synthesis at 28 GHz RO5880 with 3 feed types & CQ cross-coupling."""
    cm_inline = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-1.8, 1.8], topology="cq").matrix

    # Recommended vias pass DFM cleanly at 28 GHz RO5880 h=0.254 mm
    d_rec, p_rec = recommend_siw_via_params(28000.0, 2.20, 0.254)
    assert d_rec >= 0.20 and p_rec - d_rec >= 0.20 and p_rec <= 2.0 * d_rec

    res_rect = synthesize_siw_filter(
        cm_inline,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        feed_type="microstrip_taper",
    )
    res_circ = synthesize_siw_filter(
        cm_inline,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="circular",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        feed_type="gcpw_taper",
    )
    res_hex = synthesize_siw_filter(
        cm_cq,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="hexagonal",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        feed_type="coax_probe",
    )

    for res in (res_rect, res_circ, res_hex):
        assert res.dfm["prohibited_count"] == 0, f"{res.cavity_shape} DFM failed: {res.dfm}"
        assert len(res.cavities) == 4
        assert res.unloaded_q > 150.0
        assert res.spurious_ratio > 1.35

    # Circular TM010 has 1.593x spurious ratio and strictly higher Q_u than equal-height rectangular TE101
    assert res_circ.spurious_ratio == pytest.approx(3.8317 / 2.4048, abs=0.01)
    assert res_circ.unloaded_q > res_rect.unloaded_q
    # Hexagonal CQ has folded_cq layout and cross-coupling aperture/slot!
    assert res_hex.layout == "folded_cq"
    assert any(a.kind in ("cross_slot", "cross_iris") for a in res_hex.apertures)
    # Feed checks: GCPW has cpw_gap > 0, Coax probe has antipad > probe_d > 0
    assert res_circ.feed.cpw_gap_mm > 0.0
    assert res_hex.feed.antipad_diameter_mm > res_hex.feed.probe_diameter_mm > 0.0

    # Impedance check: 75 Ohm feed trace is strictly narrower than 50 Ohm feed trace
    res_rect_75 = synthesize_siw_filter(
        cm_inline,
        center_freq_mhz=28000.0,
        bandwidth_mhz=1400.0,
        cavity_shape="rectangular",
        substrate_preset="rogers_5880",
        height_mm=0.254,
        z0_ohm=75.0,
    )
    assert res_rect_75.feed.feed_width_mm < res_rect.feed.feed_width_mm


def test_five_microstrip_topologies_substrates_and_z0() -> None:
    """Verify all 5 microstrip topologies on 10 GHz RO4350B with arbitrary Z0, bend mitering, CQ TZs & shield box."""
    cm_inline = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    cm_cq = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[-1.8, 1.8], topology="cq").matrix

    # Douville-James miter check
    m_cut = douville_james_miter_cut_mm(1.10, 0.508)
    assert 0.50 * 1.10 <= m_cut <= 0.85 * 1.10

    r_cl = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_coupled_line", center_freq_mhz=10000.0, bandwidth_mhz=800.0, substrate_preset="rogers_4350b"
    )
    r_hp = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_hairpin", center_freq_mhz=10000.0, bandwidth_mhz=600.0, substrate_preset="rogers_4350b", shield_enabled=True
    )
    r_ol = synthesize_microstrip_filter(
        cm_cq, filter_kind="microstrip_open_loop", center_freq_mhz=10000.0, bandwidth_mhz=600.0, substrate_preset="rogers_4350b"
    )
    r_id = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_interdigital", center_freq_mhz=10000.0, bandwidth_mhz=1500.0, substrate_preset="rogers_4350b"
    )
    r_lpf = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_stepped_lpf", center_freq_mhz=10000.0, bandwidth_mhz=1000.0, substrate_preset="rogers_4350b"
    )

    assert len(r_cl.stages) == 5  # N+1 parallel-coupled stages
    assert r_hp.tap_offset_mm is not None and r_hp.tap_offset_mm > 0.0 and r_hp.miter_cut_mm > 0.0
    assert r_hp.shield_enclosure_mm is not None
    assert r_ol.open_loop_side_mm is not None and len(r_ol.cross_coupling_pairs) >= 1
    assert r_id.ground_via_diameter_mm is not None and r_id.ground_via_diameter_mm >= 0.20
    assert len(r_lpf.stages) == 4

    # 75 Ohm feed line strictly narrower than 50 Ohm on identical RO4350B laminate
    r_hp_75 = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_hairpin", center_freq_mhz=10000.0, bandwidth_mhz=600.0, substrate_preset="rogers_4350b", z0_ohm=75.0
    )
    assert r_hp_75.feed_width_mm < r_hp.feed_width_mm

    # Equal-thickness low-loss RO5880 (HVLP Cu, tan_d=0.0009) achieves much higher Q_u than RO4350B (RTF Cu, tan_d=0.0037)
    r_hp_5880 = synthesize_microstrip_filter(
        cm_inline,
        filter_kind="microstrip_hairpin",
        center_freq_mhz=10000.0,
        bandwidth_mhz=600.0,
        substrate_preset="rogers_5880",
        height_mm=0.508,
    )
    assert r_hp_5880.unloaded_q > r_hp.unloaded_q
    assert math.isfinite(r_hp_5880.estimated_il_db) and r_hp_5880.estimated_il_db < r_hp.estimated_il_db

    # Thin-film Alumina 99.6% (h=0.254 mm, er=9.8) shrinks 50 Ohm strip cleanly and passes thin_film DFM
    r_hp_al = synthesize_microstrip_filter(
        cm_inline, filter_kind="microstrip_hairpin", center_freq_mhz=10000.0, bandwidth_mhz=600.0, substrate_preset="alumina_996", process_tier="thin_film"
    )
    assert r_hp_al.feed_width_mm < 0.35 * r_hp.feed_width_mm
    assert r_hp_al.dfm["prohibited_count"] == 0
