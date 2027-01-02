"""Regression tests for staggered 2-row Cascaded Triplet (CT) 3D CAD, HFSS, DFM & DXF parity.

Covers:
1. Single triplet (N=3 positive TZ & negative TZ), N=4 CT, vertex-sharing dual triplet (N=5: (1,3)+(3,5)),
   disjoint dual triplet (N=6 & N=7: (1,3)+(4,6)).
2. Watertight 2-manifold mesh verification across cross-coupling styles and port faces.
3. Zero long diagonal flying rods piercing middle cavities (every cross-coupling sits on a direct shared wall).
4. Native HFSS spec & AEDT script syntax parity (`layout == 'cascaded_triplet'`, `cross_bridges == []`).
5. DFM rules & DXF export compatibility.
"""

from __future__ import annotations

import ast
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services import em_bridge_client

em_bridge_client._ensure_project_root_on_path()

from bridge_em.coax_params import (  # noqa: E402
    CoaxialCavity3DParams,
    is_cascaded_triplet_coax_params,
    resolve_cascaded_triplet_layout,
)
from bridge_em.dfm_rules import evaluate_coax_dfm_rules  # noqa: E402
from bridge_em.dxf_export import export_dxf_string  # noqa: E402
from bridge_em.geometry_3d import build_coaxial_cavity_model  # noqa: E402
from bridge_em.model_factory import build_coax_params_from_payload  # noqa: E402
from bridge_em.solvers import (  # noqa: E402
    build_universal_aedt_script,
    extract_native_coax_hfss_spec,
)

client = TestClient(app)


@pytest.mark.parametrize(
    ("order", "tzs", "expected_base_len", "expected_apexes"),
    [
        (3, [1.8j], 2, [1]),
        (3, [-1.8j], 2, [1]),
        (4, [1.8j], 3, [2]),
        (6, [1.8j, -1.8j], 4, [1, 4]),
        (7, [1.8j, -1.8j], 5, [1, 4]),
    ],
)
@pytest.mark.parametrize("cross_style", ["capacitive_probe", "inductive_iris", "reversed_post"])
def test_ct_synthesized_3d_preview_and_hfss_staggered_layout(
    order: int,
    tzs: list[complex],
    expected_base_len: int,
    expected_apexes: list[int],
    cross_style: str,
) -> None:
    cm = synthesize_coupling_matrix(
        order=order,
        return_loss_db=20.0,
        transmission_zeros=tzs,
        topology="ct",
    )
    matrix = np.asarray(cm.matrix.matrix).tolist()
    resp = client.post(
        "/api/v1/em/geometry/preview",
        json={
            "filter_kind": "coaxial_cavity",
            "order": order,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "topology": "ct",
            "matrix": matrix,
            "cross_coupling_style": cross_style,
            "port_face": "end_wall",
        },
    )
    assert resp.status_code == 200, resp.text
    env = resp.json()
    assert env["ok"] is True
    data = env["data"]
    meta = data["metadata"]
    assert meta["layout"] == "cascaded_triplet"
    assert data["watertight"] is True

    # Build direct model & HFSS spec to verify zero flying bridges & staggered centers
    payload = {
        "filter_kind": "coaxial_cavity",
        "order": order,
        "cavity_width_mm": float(meta["cavity_width_mm"]),
        "cavity_height_mm": float(meta["cavity_height_mm"]),
        "rod_diameter_mm": float(meta["rod_diameter_mm"]),
        "rod_lengths_mm": list(meta["rod_lengths_mm"]),
        "iris_widths_mm": list(meta["iris_widths_mm"]),
        "iris_thickness_mm": float(meta["iris_thickness_mm"]),
        "wall_thickness_mm": float(meta["wall_thickness_mm"]),
        "cross_iris": list(meta["cross_iris"]),
        "negative_cross_pairs": list(meta.get("negative_cross_pairs") or []),
        "cross_coupling_style": cross_style,
    }
    params = build_coax_params_from_payload(payload)
    assert is_cascaded_triplet_coax_params(params) is True
    resolved = resolve_cascaded_triplet_layout(params.order, params.iris_widths_mm, params.cross_iris)
    assert resolved is not None
    base_order, apex_entries = resolved
    assert len(base_order) == expected_base_len
    assert [m for m, _ in apex_entries] == expected_apexes

    with pytest.raises(ValueError, match="CT"):
        extract_native_coax_hfss_spec(params, half_symmetry=True)

    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert spec["layout"] == "cascaded_triplet"
    assert spec["half_symmetry"] is False
    assert spec["cross_bridges"] == [], "CT staggered layout must never emit piercing flyover bridges"

    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=order,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=(-60.0, -30.0, -4.0),
        bbox_max_mm=(60.0, 30.0, 32.0),
        port_planes=[],
        native_coax_spec=spec,
    )
    ast.parse(script)


def test_vertex_sharing_dual_triplet_n5_watertight_dxf_and_dfm() -> None:
    """N=5 vertex-sharing cascaded triplets (1,3)+(3,5): base=[R1,R3,R5], apex=[R2,R4] separated by t_sep."""
    params = CoaxialCavity3DParams(
        order=5,
        cavity_width_mm=24.0,
        cavity_height_mm=28.0,
        rod_diameter_mm=7.0,
        rod_lengths_mm=(21.0, 21.0, 21.0, 21.0, 21.0),
        iris_widths_mm=(9.0, 8.5, 8.5, 9.0),
        iris_thickness_mm=3.0,
        wall_thickness_mm=3.5,
        tap_heights_mm=(6.5, 6.5),
        cross_iris=((0, 2, 5.5), (2, 4, 5.5)),
        negative_cross_pairs=((0, 2),),
        cross_coupling_style="capacitive_probe",
        port_face="side_wall",
    )
    assert is_cascaded_triplet_coax_params(params) is True
    model = build_coaxial_cavity_model(params)
    assert model.metadata["layout"] == "cascaded_triplet"

    dfm = evaluate_coax_dfm_rules(params)
    assert dfm["craft_plan"]["split_plane"] == "XY"

    dxf_text = export_dxf_string(model)
    assert len(dxf_text) > 500

    spec = extract_native_coax_hfss_spec(params, half_symmetry=False)
    assert spec["layout"] == "cascaded_triplet"
    centers = spec["centers"]
    # Centered spine [R1, R3, R5] sits strictly at Y = 0.0; R2 (+Y) and R4 (-Y) form 180-deg S-CT
    assert math.isclose(centers[0][1], 0.0, abs_tol=1e-4)
    assert math.isclose(centers[2][1], 0.0, abs_tol=1e-4)
    assert math.isclose(centers[4][1], 0.0, abs_tol=1e-4)
    dx_apex = abs(centers[3][0] - centers[1][0])
    assert math.isclose(dx_apex, 24.0 + 3.0, abs_tol=1e-4)
    assert math.isclose(centers[1][1], +(24.0 + 3.0), abs_tol=1e-4)
    assert math.isclose(centers[3][1], -(24.0 + 3.0), abs_tol=1e-4)
    assert spec["cross_bridges"] == []
    assert len(spec["cross_probes"]) == 1  # negative (1,3)
    assert len(spec["open_cross_irises"]) == 1  # positive (3,5)
    script = build_universal_aedt_script(
        filter_kind="coaxial_cavity",
        order=5,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        step_path="dummy.step",
        project_path="dummy.aedt",
        s2p_path="dummy.s2p",
        status_path="dummy.json",
        bbox_min_mm=(-60.0, -30.0, -4.0),
        bbox_max_mm=(60.0, 30.0, 32.0),
        port_planes=[],
        native_coax_spec=spec,
    )
    ast.parse(script)


@pytest.mark.parametrize(
    ("order", "tzs"),
    [
        (3, [1.8j]),
        (6, [1.8j, -1.8j]),
        (7, [1.8j, -1.8j]),
    ],
)
def test_ct_space_mapping_converges_without_branch_flip(
    order: int,
    tzs: list[complex],
) -> None:
    """Verify CME physical-branch disambiguation keeps dual-CT ASM locked on the true branch (RL >= 19 dB)."""
    from app.core.opt import run_space_mapping

    cm = synthesize_coupling_matrix(
        order=order,
        return_loss_db=20.0,
        transmission_zeros=tzs,
        topology="ct",
    ).matrix
    res = run_space_mapping(
        cm,
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        filter_kind="coaxial_cavity",
        target_rl_db=18.5,
        max_iterations=6,
    )
    assert res.converged is True
    assert res.final_rl_db >= 19.0
    assert res.iterations_used <= 4

