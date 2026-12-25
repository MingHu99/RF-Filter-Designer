"""Wave 1 regression tests: geometry_resolver, release_pack waveguide_iris, and model_factory unification."""

from __future__ import annotations

import ast
from pathlib import Path

from app.core.synth import synthesize_coupling_matrix
from app.schemas import Geometry3DRequest
from app.services.geometry_resolver import resolve_geometry_payload
from app.services.release_pack import _resolve_release_geometry_payload
from bridge_em.model_factory import build_coax_params_from_payload, build_model_from_payload
from bridge_em.server import GeometryBuildRequest, _build_model_from_req, build_coax_params_from_req


def test_waveguide_iris_matrix_none_preserves_dimensions_no_wr90_fallback() -> None:
    """Converged waveguide_iris export (matrix=None) must preserve WR-62 geometry instead of falling back to WR-90."""
    req = Geometry3DRequest(
        filter_kind="waveguide_iris",
        order=4,
        center_freq_mhz=14500.0,
        bandwidth_mhz=500.0,
        matrix=None,
        band_name="WR-62",
        a_mm=15.799,
        b_mm=7.899,
        cavity_lengths_mm=[11.42, 12.18, 12.18, 11.42],
        iris_widths_mm=[8.35, 5.12, 4.65, 5.12, 8.35],
        iris_thickness_mm=1.2,
        wall_thickness_mm=1.8,
        port_stub_length_mm=5.5,
    )
    resolved = resolve_geometry_payload(req)
    assert resolved["band_name"] == "WR-62"
    assert resolved["a_mm"] == 15.799
    assert resolved["b_mm"] == 7.899
    assert resolved["cavity_lengths_mm"] == [11.42, 12.18, 12.18, 11.42]
    assert resolved["iris_widths_mm"] == [8.35, 5.12, 4.65, 5.12, 8.35]
    assert resolved["port_stub_length_mm"] == 5.5

    model = build_model_from_payload(resolved)
    assert abs(model.metadata["a_mm"] - 15.799) < 1e-6
    assert abs(model.metadata["b_mm"] - 7.899) < 1e-6
    assert model.metadata.get("band_name", model.metadata.get("band")) == "WR-62"


def test_release_pack_resolves_waveguide_iris_with_and_without_matrix() -> None:
    """Release pack must route waveguide_iris through canonical geometry_resolver."""
    cm = synthesize_coupling_matrix(
        order=4,
        return_loss_db=20.0,
        transmission_zeros=[],
        topology="inline",
    )
    matrix = cm.matrix.matrix.tolist()

    # Case 1: un-converged waveguide_iris with matrix (must auto-select WR-62, not default WR-90!)
    resolved_auto = _resolve_release_geometry_payload(
        filter_kind="waveguide_iris",
        spec={"order": 4, "center_freq_mhz": 14500.0, "bandwidth_mhz": 500.0},
        matrix=matrix,
        geometry_payload={"order": 4},
    )
    assert resolved_auto["band_name"] == "WR-62"
    assert abs(resolved_auto["a_mm"] - 15.799) < 0.05
    assert len(resolved_auto["cavity_lengths_mm"]) == 4

    # Case 2: converged waveguide_iris with explicit dimensions (band alias -> band_name)
    resolved_conv = _resolve_release_geometry_payload(
        filter_kind="waveguide_iris",
        spec={"order": 4, "center_freq_mhz": 14500.0, "bandwidth_mhz": 500.0},
        matrix=None,
        geometry_payload={
            "order": 4,
            "converged_payload": {
                "band": "WR-62",
                "a_mm": 15.799,
                "b_mm": 7.899,
                "cavity_lengths_mm": [11.5, 12.1, 12.1, 11.5],
                "iris_widths_mm": [8.2, 5.0, 4.7, 5.0, 8.2],
                "port_stub_length_mm": 5.2,
            },
        },
    )
    assert resolved_conv["band_name"] == "WR-62"
    assert resolved_conv["a_mm"] == 15.799
    assert resolved_conv["cavity_lengths_mm"] == [11.5, 12.1, 12.1, 11.5]
    assert resolved_conv["port_stub_length_mm"] == 5.2


def test_release_pack_has_no_circular_import_from_app_main() -> None:
    """Services layer must never import app.main."""
    src = Path(__file__).resolve().parents[1] / "app" / "services" / "release_pack.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "app.main":
            raise AssertionError("release_pack.py still imports from app.main")


def test_bridge_server_and_model_factory_coax_params_identical() -> None:
    """bridge_em.server and bridge_em.model_factory must produce identical params and models."""
    payload = {
        "filter_kind": "coaxial_cavity",
        "order": 4,
        "cavity_width_mm": 22.0,
        "cavity_height_mm": 26.0,
        "rod_diameter_mm": 6.2,
        "rod_lengths_mm": [19.5, 19.8, 19.8, 19.5],
        "iris_widths_mm": [10.2, 8.4, 10.2],
        "tuning_screw_depths_mm": [0.0, 0.0, 0.0, 0.0],
        "housing_material": "silver",
    }
    req = GeometryBuildRequest.model_validate(payload)
    p_srv = build_coax_params_from_req(req)
    p_mf = build_coax_params_from_payload(payload)
    assert p_srv == p_mf

    m_srv = _build_model_from_req(req)
    m_mf = build_model_from_payload(payload)
    assert len(m_srv.parts) == len(m_mf.parts)
    assert [p.id for p in m_srv.parts] == [p.id for p in m_mf.parts]
