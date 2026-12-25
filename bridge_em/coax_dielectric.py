"""Shared coaxial top-end ceramic ring geometry, material naming & validation (zero FastAPI).

Single source of truth consumed by:
- ``bridge_em.coax_params`` (CoaxialCavity3DParams validation)
- ``bridge_em.coax_subassemblies_3d`` (3D watertight ceramic ring CAD)
- ``bridge_em.coax_native_hfss_spec`` (HFSS native parametric spec)
- ``bridge_em.aedt_universal_template`` / ``bridge_em.hfss_scripts`` / ``bridge_em.opensource_runner``
- ``bridge_em.dfm_rules`` & ``bridge_em.bom_export``
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

TOP_LOAD_PART_ID_PREFIX: str = "top_load_ceramic_"
TOP_LOAD_MATERIAL_TOKEN: str = "top_load_ceramic"

TOP_DIELECTRIC_PRESETS: dict[str, dict[str, float | str]] = {
    "alumina_996": {
        "label": "99.6% Alumina (Al₂O₃)",
        "er": 9.8,
        "tan_d": 0.0002,
    },
    "ptfe": {
        "label": "PTFE (Teflon)",
        "er": 2.1,
        "tan_d": 0.0002,
    },
    "fused_quartz": {
        "label": "Fused Quartz (SiO₂)",
        "er": 3.78,
        "tan_d": 0.0001,
    },
    "bzt_29": {
        "label": "BZT Ceramic (εr≈29)",
        "er": 29.0,
        "tan_d": 0.00015,
    },
    "zst_36": {
        "label": "ZST Ceramic (εr≈36)",
        "er": 36.0,
        "tan_d": 0.0001,
    },
    "custom": {
        "label": "Custom Dielectric",
        "er": 9.8,
        "tan_d": 0.0002,
    },
}

VALID_TOP_DIEL_PRESETS: tuple[str, ...] = tuple(TOP_DIELECTRIC_PRESETS.keys())


def format_top_load_diel_material_name(er: float, tan_d: float) -> str:
    """Encode BOTH er and tan_d into HFSS/EM material name to prevent stale material cache reuse."""
    return (f"TopLoad_Diel_er{float(er):.2f}_td{float(tan_d):.6f}").replace(".", "p")


def is_top_load_dielectric_name(name: str) -> bool:
    """Return True if a part id, CAD solid name, or material token identifies a top-load ceramic ring."""
    low = str(name or "").lower()
    return (
        "top_load_ceramic" in low
        or "topload_ceramic" in low
        or "topload_diel" in low
        or "top_load_diel" in low
    )


def recommend_top_dielectric_ring_dims(
    *,
    cavity_width_mm: float,
    rod_diameter_mm: float,
    top_gap_mm: float,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    cavity_height_mm: float | None = None,
) -> tuple[float, float, float]:
    """Return default (od_mm, id_mm, thickness_mm) consistent with backend.app.core.coax_loading."""
    is_mmw = (cavity_width_mm is not None and cavity_width_mm < 5.0) or (
        cavity_height_mm is not None and cavity_height_mm < 5.0
    )
    min_wall_clr = 0.25 if is_mmw else 0.60
    min_ring_wall = 0.30 if is_mmw else 0.60
    min_air_gap = 0.12 if is_mmw else 0.35
    screw_clr = 0.20 if is_mmw else 0.60

    max_od = max(rod_diameter_mm * 0.8, cavity_width_mm - 2.0 * min_wall_clr)
    od_mm = min(max_od, max(rod_diameter_mm, min_ring_wall + 0.4))
    has_screw = tuning_screw_depth_mm > 0.005 or tuning_screw_diameter_mm > 0.0
    target_id = (
        max(tuning_screw_diameter_mm + screw_clr, 0.32 * rod_diameter_mm)
        if has_screw
        else 0.32 * rod_diameter_mm
    )
    max_id = max(0.0, od_mm - 2.0 * min_ring_wall)
    id_mm = max(0.0, min(target_id, max_id))

    max_t = max(0.10, top_gap_mm - min_air_gap)
    thickness_mm = min(max_t, max(0.20 if is_mmw else 0.50, 0.60 * top_gap_mm))
    return (round(od_mm, 3), round(id_mm, 3), round(thickness_mm, 3))


@dataclass(frozen=True)
class ResolvedCoaxTopDielectric:
    """Resolved coaxial top-end ceramic loading parameters across all N cavities."""

    enabled: bool
    preset: str
    label: str
    er: float
    tan_d: float
    material_name: str
    od_mm: float
    id_mm: float
    thickness_mm: float
    wall_clearance_mm: float
    min_residual_air_gap_mm: float
    min_screw_radial_clearance_mm: float
    per_cavity_z: tuple[tuple[float, float, float], ...]  # (z_min, z_max, residual_air_gap_mm)


def resolve_coax_top_dielectric(
    params: Any,
    *,
    inverted_posts: set[int] | None = None,
    tuning_screw_diameters_mm: tuple[float, ...] | list[float] | None = None,
) -> ResolvedCoaxTopDielectric:
    """Validate and resolve top-end ceramic ring geometry for a ``CoaxialCavity3DParams`` object."""
    enabled = bool(getattr(params, "top_diel_enabled", False))
    n = int(getattr(params, "order", 4))
    if not enabled:
        return ResolvedCoaxTopDielectric(
            enabled=False,
            preset="alumina_996",
            label="Disabled",
            er=1.0,
            tan_d=0.0,
            material_name="",
            od_mm=0.0,
            id_mm=0.0,
            thickness_mm=0.0,
            wall_clearance_mm=0.0,
            min_residual_air_gap_mm=0.0,
            min_screw_radial_clearance_mm=0.0,
            per_cavity_z=(),
        )

    post_style = str(getattr(params, "post_style", "straight_rod"))
    post_xs = str(getattr(params, "post_cross_section", "circular"))
    if post_style != "straight_rod" or post_xs != "circular":
        raise ValueError(
            "Phase 1 top-end dielectric loading supports circular 'straight_rod' posts only "
            f"(got post_style={post_style!r}, post_cross_section={post_xs!r})."
        )

    preset = str(getattr(params, "top_diel_preset", "alumina_996"))
    if preset not in TOP_DIELECTRIC_PRESETS:
        preset = "custom"
    label = str(TOP_DIELECTRIC_PRESETS[preset]["label"])

    er = float(getattr(params, "top_diel_er", 9.8))
    tan_d = float(getattr(params, "top_diel_tan_d", 0.0002))
    if not (math.isfinite(er) and 1.0 <= er <= 200.0):
        raise ValueError(f"top_diel_er must be finite in [1.0, 200.0], got {er}.")
    if not (math.isfinite(tan_d) and 0.0 <= tan_d <= 0.2):
        raise ValueError(f"top_diel_tan_d must be finite in [0.0, 0.2], got {tan_d}.")

    cav_w = float(params.cavity_width_mm)
    cav_h = float(params.cavity_height_mm)
    rod_d = float(params.rod_diameter_mm)
    rod_lens = [float(v) for v in params.rod_lengths_mm]
    screw_depths = [float(v) for v in params.tuning_screw_depths_mm]
    if tuning_screw_diameters_mm is not None and len(tuning_screw_diameters_mm) == n:
        screw_diams = [float(v) for v in tuning_screw_diameters_mm]
    else:
        screw_diams = [float(params.tuning_screw_diameter_mm)] * n
    inv = inverted_posts or set()

    min_top_gap = min(cav_h - rl for rl in rod_lens) if rod_lens else max(0.5, 0.1 * cav_h)
    max_screw_d = max(screw_diams) if screw_diams else float(params.tuning_screw_diameter_mm)
    max_screw_depth = max(screw_depths) if screw_depths else 0.0

    is_mmw = cav_w < 5.0 or cav_h < 5.0
    min_wall_clr = 0.20 if is_mmw else 0.50
    min_ring_wall = 0.15 if is_mmw else 0.30
    min_air_gap = 0.08 if is_mmw else 0.12
    min_screw_rad_clr = 0.08 if is_mmw else 0.15

    def_od, def_id, _ = recommend_top_dielectric_ring_dims(
        cavity_width_mm=cav_w,
        rod_diameter_mm=rod_d,
        top_gap_mm=max(min_top_gap, min_air_gap + 0.1),
        tuning_screw_diameter_mm=max_screw_d,
        tuning_screw_depth_mm=max_screw_depth,
        cavity_height_mm=cav_h,
    )
    raw_od = getattr(params, "top_diel_od_mm", None)
    raw_id = getattr(params, "top_diel_id_mm", None)
    od_mm = float(raw_od) if raw_od is not None else def_od
    id_mm = float(raw_id) if raw_id is not None else def_id
    t_mm = float(getattr(params, "top_diel_thickness_mm", 1.5))

    if not (math.isfinite(od_mm) and od_mm > 0.2):
        raise ValueError(f"top_diel_od_mm must be finite and > 0.2 mm, got {od_mm}.")
    if not (math.isfinite(id_mm) and id_mm >= 0.0):
        raise ValueError(f"top_diel_id_mm must be finite and >= 0 mm, got {id_mm}.")
    if not (math.isfinite(t_mm) and t_mm > 0.0):
        raise ValueError(f"top_diel_thickness_mm must be finite and > 0 mm, got {t_mm}.")

    wall_clr = 0.5 * (cav_w - od_mm)
    if wall_clr < min_wall_clr - 1e-6:
        raise ValueError(
            f"top_diel_od_mm ({od_mm:.2f} mm) leaves insufficient wall clearance "
            f"({wall_clr:.2f} mm < {min_wall_clr:.2f} mm) in cavity_width_mm={cav_w:.2f} mm."
        )
    radial_wall = 0.5 * (od_mm - id_mm)
    if radial_wall < min_ring_wall - 1e-6:
        raise ValueError(
            f"Top dielectric ceramic ring radial wall ({radial_wall:.2f} mm) < {min_ring_wall:.2f} mm "
            f"(OD={od_mm:.2f}, ID={id_mm:.2f} mm)."
        )

    per_cav: list[tuple[float, float, float]] = []
    min_res_air = float("inf")
    min_sc_rad = float("inf")
    for idx in range(n):
        rl = rod_lens[idx]
        gap = cav_h - rl
        res_air = gap - t_mm
        if res_air < min_air_gap - 1e-6:
            raise ValueError(
                f"Cavity {idx + 1}: top_diel_thickness_mm ({t_mm:.2f} mm) exceeds available gap "
                f"{gap:.2f} mm minus {min_air_gap:.2f} mm clearance."
            )
        sd = screw_depths[idx]
        s_diam = screw_diams[idx]
        sc_rad = 0.5 * (id_mm - s_diam)
        if sd > 0.005 and sd > res_air - 0.05 and sc_rad < min_screw_rad_clr - 1e-6:
            raise ValueError(
                f"Cavity {idx + 1}: tuning screw (D={s_diam:.2f} mm, depth={sd:.2f} mm) interferes "
                f"with ceramic ring bore ID={id_mm:.2f} mm."
            )
        min_res_air = min(min_res_air, res_air)
        min_sc_rad = min(min_sc_rad, sc_rad)
        if idx in inv:
            z0 = cav_h - rl - t_mm
            z1 = cav_h - rl
        else:
            z0 = rl
            z1 = rl + t_mm
        per_cav.append((z0, z1, res_air))

    return ResolvedCoaxTopDielectric(
        enabled=True,
        preset=preset,
        label=label,
        er=er,
        tan_d=tan_d,
        material_name=format_top_load_diel_material_name(er, tan_d),
        od_mm=od_mm,
        id_mm=id_mm,
        thickness_mm=t_mm,
        wall_clearance_mm=wall_clr,
        min_residual_air_gap_mm=min_res_air if math.isfinite(min_res_air) else 0.0,
        min_screw_radial_clearance_mm=min_sc_rad if math.isfinite(min_sc_rad) else 0.0,
        per_cavity_z=tuple(per_cav),
    )
