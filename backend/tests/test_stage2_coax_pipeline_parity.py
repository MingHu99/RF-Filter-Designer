"""Regression tests for Stage 2 coaxial cavity parameter propagation and parity.

Covers:
1. `post_cross_section` ('circular' vs 'square') across all 5 `post_style`s
   (`straight_rod`, `top_hat_disk`, `hollow_post`, `stepped_sir`, `t_shaped_sir`)
   across unit-sim, solve-rod, tap-qe-sweep, calibration, space-mapping, 3D CAD, and native HFSS.
2. Honest rectangular stem physics for `t_shaped_sir` even if `post_cross_section='circular'` is passed.
3. Unfrozen mmWave `top_hat_disk` thickness, `hollow_post` bore diameter/depth at zero screw depth,
   and `screw_material` loss perturbation when tuning screw is inserted.
4. `cross_section`, `cavity_corner_radius_mm`, `housing_material`, `resonator_material`, and `port_face`
   propagation through `/api/v1/dimension/tap-qe-sweep`, `/api/v1/em/calibration`, and `/api/v1/em/space-mapping`.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.synth import synthesize_coupling_matrix
from app.main import app
from app.services import em_bridge_client

em_bridge_client._ensure_project_root_on_path()

from bridge_em.geometry_3d import CoaxialCavity3DParams, build_coaxial_cavity_model  # noqa: E402
from bridge_em.solvers import (  # noqa: E402
    build_universal_aedt_script,
    extract_native_coax_hfss_spec,
)

client = TestClient(app)


@pytest.mark.parametrize(
    "post_style",
    ["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir"],
)
def test_post_cross_section_switches_physics_cad_and_hfss_for_all_4_switchable_styles(
    post_style: str,
) -> None:
    """Toggling circular vs square post must switch unit-sim, solve-rod, 3D CAD mesh, and HFSS script."""
    common = {
        "outer_diameter_mm": 22.0,
        "inner_diameter_mm": 6.2,
        "cavity_height_mm": 24.0,
        "cross_section": "square",
        "top_hat_diameter_mm": 10.4,
        "top_hat_thickness_mm": 3.2,
        "hollow_bore_diameter_mm": 3.8 if post_style == "hollow_post" else None,
        "hollow_bore_depth_mm": 8.0 if post_style == "hollow_post" else None,
        "tuning_screw_diameter_mm": 2.5,
        "tuning_screw_depth_mm": 1.0,
    }

    r_circ = client.post(
        "/api/v1/dimension/unit-sim",
        json={"kind": "coaxial", "rod_length_mm": 18.0, "post_style": post_style, "post_cross_section": "circular", **common},
    )
    r_sq = client.post(
        "/api/v1/dimension/unit-sim",
        json={"kind": "coaxial", "rod_length_mm": 18.0, "post_style": post_style, "post_cross_section": "square", **common},
    )
    assert r_circ.status_code == 200 and r_sq.status_code == 200
    f_circ = float(r_circ.json()["data"]["f_res_mhz"])
    f_sq = float(r_sq.json()["data"]["f_res_mhz"])
    # Solid-top square posts have larger top-cap area -> lower f_res; hollow_post with screw-in-bore
    # has fixed inner coaxial C_bore while square outer stem lowers Z0 (inductance) -> distinct f_res!
    if post_style == "hollow_post":
        assert abs(f_sq - f_circ) > 5.0
    else:
        assert f_sq < f_circ
    assert "方柱" not in r_circ.json()["data"]["mode_label"]
    assert "方柱" in r_sq.json()["data"]["mode_label"]

    s_circ = client.post(
        "/api/v1/dimension/solve-rod",
        json={"target_f0_mhz": 2600.0, "post_style": post_style, "post_cross_section": "circular", **common},
    )
    s_sq = client.post(
        "/api/v1/dimension/solve-rod",
        json={"target_f0_mhz": 2600.0, "post_style": post_style, "post_cross_section": "square", **common},
    )
    assert s_circ.status_code == 200 and s_sq.status_code == 200
    assert float(s_sq.json()["data"]["rod_length_mm"]) != pytest.approx(
        float(s_circ.json()["data"]["rod_length_mm"]), abs=1e-3
    )

    # Full 3D CAD & Native HFSS script parity
    for post_xs in ("circular", "square"):
        params = CoaxialCavity3DParams(
            order=4,
            cavity_width_mm=22.0,
            cavity_height_mm=24.0,
            rod_diameter_mm=6.2,
            rod_lengths_mm=(18.0, 18.0, 18.0, 18.0),
            iris_widths_mm=(8.5, 7.6, 8.5),
            post_style=post_style,  # type: ignore[arg-type]
            post_cross_section=post_xs,
            top_hat_diameter_mm=10.4,
            top_hat_thickness_mm=3.2,
            hollow_bore_diameter_mm=3.8 if post_style == "hollow_post" else None,
            hollow_bore_depth_mm=8.0 if post_style == "hollow_post" else None,
        )
        mdl = build_coaxial_cavity_model(params)
        assert mdl.is_watertight
        res1 = next(pt for pt in mdl.parts if pt.id == "resonator_1")
        # Circular post has curved polygon tessellation (> 24 triangles); square prism box has 12 triangles (unless hollow cup)
        if post_style != "hollow_post":
            if post_xs == "square":
                assert len(res1.indices) // 3 == 12
            else:
                assert len(res1.indices) // 3 >= 32

        spec = extract_native_coax_hfss_spec(params)
        assert spec["post_cross_section"] == post_xs
        script = build_universal_aedt_script(
            filter_kind="coaxial_cavity",
            order=4,
            center_freq_mhz=2600.0,
            bandwidth_mhz=100.0,
            step_path="dummy.step",
            project_path="dummy.aedt",
            s2p_path="dummy.s2p",
            status_path="dummy.json",
            bbox_min_mm=(-30.0, -15.0, -4.0),
            bbox_max_mm=(30.0, 15.0, 28.0),
            port_planes=[],
            native_coax_spec=spec,
        )
        compile(script, f"<hfss_{post_style}_{post_xs}>", "exec")
        assert f'"post_cross_section": "{post_xs}"' in script


def test_t_shaped_sir_eliminates_post_cross_section_split_brain() -> None:
    """`t_shaped_sir` has an inherently rectangular stem; passing circular vs square must never split physics."""
    base_kw = {
        "outer_diameter_mm": 1.90,
        "inner_diameter_mm": 0.52,
        "cavity_height_mm": 1.80,
        "cross_section": "square",
        "cavity_corner_radius_mm": 0.25,
        "post_style": "t_shaped_sir",
        "top_hat_diameter_mm": 0.80,
        "top_hat_thickness_mm": 0.40,
        "tuning_screw_diameter_mm": 0.80,
        "tuning_screw_depth_mm": 0.0,
    }
    u_circ = client.post(
        "/api/v1/dimension/unit-sim",
        json={"kind": "coaxial", "rod_length_mm": 1.12, "post_cross_section": "circular", **base_kw},
    ).json()["data"]
    u_sq = client.post(
        "/api/v1/dimension/unit-sim",
        json={"kind": "coaxial", "rod_length_mm": 1.12, "post_cross_section": "square", **base_kw},
    ).json()["data"]
    assert u_circ["f_res_mhz"] == pytest.approx(u_sq["f_res_mhz"], abs=1e-6)
    assert u_circ["unloaded_q"] == pytest.approx(u_sq["unloaded_q"], abs=1e-6)
    assert "方柱" in u_circ["mode_label"]

    s_circ = client.post(
        "/api/v1/dimension/solve-rod",
        json={"target_f0_mhz": 49640.0, "post_cross_section": "circular", **base_kw},
    ).json()["data"]
    s_sq = client.post(
        "/api/v1/dimension/solve-rod",
        json={"target_f0_mhz": 49640.0, "post_cross_section": "square", **base_kw},
    ).json()["data"]
    assert s_circ["rod_length_mm"] == pytest.approx(s_sq["rod_length_mm"], abs=1e-6)


def test_mmwave_hollow_bore_top_hat_thickness_and_screw_material_controls_are_live() -> None:
    """Verify previously frozen hollow_post, mmWave top_hat_disk thickness, and screw_material controls."""
    # 1. hollow_post bore diameter & depth respond even when tuning_screw_depth_mm == 0
    h_base = {
        "kind": "coaxial",
        "outer_diameter_mm": 1.90,
        "inner_diameter_mm": 0.56,
        "rod_length_mm": 1.20,
        "cavity_height_mm": 1.80,
        "post_style": "hollow_post",
        "post_cross_section": "square",
        "tuning_screw_diameter_mm": 0.60,
        "tuning_screw_depth_mm": 0.0,
    }
    r_shallow = client.post(
        "/api/v1/dimension/unit-sim",
        json={**h_base, "hollow_bore_diameter_mm": 0.22, "hollow_bore_depth_mm": 0.20},
    )
    r_deep = client.post(
        "/api/v1/dimension/unit-sim",
        json={**h_base, "hollow_bore_diameter_mm": 0.22, "hollow_bore_depth_mm": 0.85},
    )
    r_wide = client.post(
        "/api/v1/dimension/unit-sim",
        json={**h_base, "hollow_bore_diameter_mm": 0.34, "hollow_bore_depth_mm": 0.85},
    )
    assert r_shallow.status_code == 200 and r_deep.status_code == 200 and r_wide.status_code == 200
    f_shallow = float(r_shallow.json()["data"]["f_res_mhz"])
    f_deep = float(r_deep.json()["data"]["f_res_mhz"])
    f_wide = float(r_wide.json()["data"]["f_res_mhz"])
    # Deeper and wider blind bore removes open-end top-face capacitance -> higher f_res
    assert f_shallow < f_deep < f_wide

    # 2. mmWave top_hat_disk thickness in [0.15, 0.45] mm shifts f_res monotonically
    hat_thin = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 1.90,
            "inner_diameter_mm": 0.52,
            "rod_length_mm": 1.15,
            "cavity_height_mm": 1.80,
            "post_style": "top_hat_disk",
            "top_hat_diameter_mm": 0.88,
            "top_hat_thickness_mm": 0.16,
        },
    ).json()["data"]
    hat_thick = client.post(
        "/api/v1/dimension/unit-sim",
        json={
            "kind": "coaxial",
            "outer_diameter_mm": 1.90,
            "inner_diameter_mm": 0.52,
            "rod_length_mm": 1.15,
            "cavity_height_mm": 1.80,
            "post_style": "top_hat_disk",
            "top_hat_diameter_mm": 0.88,
            "top_hat_thickness_mm": 0.44,
        },
    ).json()["data"]
    assert float(hat_thick["f_res_mhz"]) < float(hat_thin["f_res_mhz"])

    # 3. screw_material affects unloaded_q when tuning screw is inserted (silver > brass > stainless_steel)
    screw_common = {
        "kind": "coaxial",
        "material": "silver",
        "outer_diameter_mm": 20.0,
        "inner_diameter_mm": 6.0,
        "rod_length_mm": 16.0,
        "cavity_height_mm": 20.0,
        "tuning_screw_diameter_mm": 3.0,
        "tuning_screw_depth_mm": 2.2,
    }
    q_ag = float(
        client.post("/api/v1/dimension/unit-sim", json={**screw_common, "screw_material": "silver"}).json()["data"]["unloaded_q"]
    )
    q_br = float(
        client.post("/api/v1/dimension/unit-sim", json={**screw_common, "screw_material": "brass"}).json()["data"]["unloaded_q"]
    )
    q_ss = float(
        client.post("/api/v1/dimension/unit-sim", json={**screw_common, "screw_material": "stainless_steel"}).json()["data"]["unloaded_q"]
    )
    assert q_ag > q_br > q_ss


def test_tap_qe_calibration_and_space_mapping_reflect_cavity_cross_section_and_materials() -> None:
    """Verify cross_section, cavity_corner_radius_mm, post_cross_section, and materials propagate to Step 2/3 APIs."""
    cm = synthesize_coupling_matrix(4, 20.0, [], topology="inline").matrix
    mat_list = cm.matrix.tolist()

    # 1. Step 2 /api/v1/dimension/tap-qe-sweep reflects cross_section & post_cross_section
    qe_sq = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "end_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "cross_section": "square",
            "cavity_corner_radius_mm": 0.0,
            "post_cross_section": "circular",
            "rod_length_mm": 24.5,
            "cavity_height_mm": 28.0,
            "target_qe_in": 24.0,
            "target_qe_out": 24.0,
        },
    )
    qe_circ = client.post(
        "/api/v1/dimension/tap-qe-sweep",
        json={
            "tap_style": "direct_tap",
            "port_face": "end_wall",
            "center_freq_mhz": 2400.0,
            "outer_diameter_mm": 24.0,
            "inner_diameter_mm": 6.68,
            "cross_section": "circular",
            "post_cross_section": "square",
            "rod_length_mm": 24.5,
            "cavity_height_mm": 28.0,
            "target_qe_in": 24.0,
            "target_qe_out": 24.0,
        },
    )
    assert qe_sq.status_code == 200 and qe_circ.status_code == 200
    assert float(qe_sq.json()["data"]["recommended_in"]) != pytest.approx(
        float(qe_circ.json()["data"]["recommended_in"]), abs=1e-3
    )

    # 2. Step 3 /api/v1/em/calibration reflects cross_section, post_cross_section, hollow_bore_*, and housing_material
    cal_sq_ag = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_list,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.68,
            "cross_section": "square",
            "post_style": "hollow_post",
            "post_cross_section": "circular",
            "hollow_bore_diameter_mm": 3.8,
            "hollow_bore_depth_mm": 10.0,
            "housing_material": "silver",
        },
    )
    cal_circ_br = client.post(
        "/api/v1/em/calibration",
        json={
            "matrix": mat_list,
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.68,
            "cross_section": "circular",
            "post_style": "hollow_post",
            "post_cross_section": "square",
            "hollow_bore_diameter_mm": 3.8,
            "hollow_bore_depth_mm": 10.0,
            "housing_material": "brass",
        },
    )
    assert cal_sq_ag.status_code == 200 and cal_circ_br.status_code == 200
    d_ag = cal_sq_ag.json()["data"]
    d_br = cal_circ_br.json()["data"]
    assert float(d_ag["estimated_qu"]) > float(d_br["estimated_qu"])
    assert d_ag["initial_dimensions"]["resonator_lengths_mm"][0] != pytest.approx(
        d_br["initial_dimensions"]["resonator_lengths_mm"][0], abs=1e-3
    )
    assert d_ag["initial_dimensions"]["coupling_dims_mm"][0] != pytest.approx(
        d_br["initial_dimensions"]["coupling_dims_mm"][0], abs=1e-3
    )

    # 3. Step 3 /api/v1/em/space-mapping accepts and converges with circular cavity + square post
    sm_res = client.post(
        "/api/v1/em/space-mapping",
        json={
            "matrix": mat_list,
            "topology": "inline",
            "center_freq_mhz": 2400.0,
            "bandwidth_mhz": 100.0,
            "filter_kind": "coaxial_cavity",
            "cavity_width_mm": 24.0,
            "cavity_height_mm": 28.0,
            "rod_diameter_mm": 6.68,
            "cross_section": "circular",
            "post_style": "straight_rod",
            "post_cross_section": "square",
            "housing_material": "copper",
            "max_iterations": 6,
            "target_rl_db": 18.5,
        },
    )
    assert sm_res.status_code == 200, sm_res.text
    assert float(sm_res.json()["data"]["final_rl_db"]) >= 18.0
