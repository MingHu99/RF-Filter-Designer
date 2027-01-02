"""Pure-physics coaxial top-end localized dielectric loading model (zero IO).

Phase 1 MVP models a concentric ceramic annular ring seated on top of a circular
``straight_rod`` combline resonator post, with a center through-hole allowing the
top-lid tuning screw to travel freely through air toward the post top.

Design guarantees:
- Strictly zero-IO (no ``os``, ``pathlib``, ``logging``, or ``bridge_em`` imports).
- Exact smooth degeneration to the baseline air-cavity model as ``thickness_mm -> 0``
  or ``top_diel_er -> er`` (background permittivity).
- Separates local ceramic loading parameters (``top_diel_*``) from background TEM
  permittivity (``er``) and planar substrate ``tan_delta`` so existing air-cavity
  calculations remain bit-for-bit unchanged when disabled.
- Computes variational electric-energy participation factor ``p_e`` so dielectric loss
  combines rigorously with conductor ``Q_c`` via ``1/Q_u = 1/Q_c + p_e * tan_d``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

EPS0 = 8.854187817e-12

TopDielectricPreset = Literal[
    "alumina_996",
    "ptfe",
    "fused_quartz",
    "bzt_29",
    "zst_36",
    "custom",
]

TOP_DIELECTRIC_PRESETS: dict[str, dict[str, float | str]] = {
    "alumina_996": {
        "label": "99.6% Alumina (Al₂O₃)",
        "er": 9.8,
        "tan_d": 0.0002,
        "tc_f_ppm_per_c": -55.0,
    },
    "ptfe": {
        "label": "PTFE (Teflon)",
        "er": 2.1,
        "tan_d": 0.0002,
        "tc_f_ppm_per_c": -120.0,
    },
    "fused_quartz": {
        "label": "Fused Quartz (SiO₂)",
        "er": 3.78,
        "tan_d": 0.0001,
        "tc_f_ppm_per_c": -10.0,
    },
    "bzt_29": {
        "label": "BZT Ceramic (εr≈29)",
        "er": 29.0,
        "tan_d": 0.00015,
        "tc_f_ppm_per_c": 2.0,
    },
    "zst_36": {
        "label": "ZST Ceramic (εr≈36)",
        "er": 36.0,
        "tan_d": 0.0001,
        "tc_f_ppm_per_c": 0.0,
    },
    "custom": {
        "label": "Custom Dielectric",
        "er": 9.8,
        "tan_d": 0.0002,
        "tc_f_ppm_per_c": 0.0,
    },
}


@dataclass(frozen=True)
class TopDielectricRingSpec:
    """User-level coaxial top-end ceramic ring specification."""

    enabled: bool = False
    preset: TopDielectricPreset = "alumina_996"
    er: float = 9.8
    tan_d: float = 0.0002
    outer_diameter_mm: float | None = None
    inner_diameter_mm: float | None = None
    thickness_mm: float = 1.5


@dataclass(frozen=True)
class ResolvedTopDielectricGeometry:
    """Validated and resolved top-end ceramic ring dimensions and area partition."""

    enabled: bool
    preset: str
    label: str
    er: float
    tan_d: float
    outer_diameter_mm: float
    inner_diameter_mm: float
    thickness_mm: float
    top_gap_mm: float
    residual_air_gap_mm: float
    effective_gap_mm: float
    covered_area_m2: float
    uncovered_post_area_m2: float
    overhang_area_m2: float
    screw_clearance_mm: float
    wall_clearance_mm: float
    air_gap_dominated: bool
    warnings: tuple[str, ...] = ()


def recommend_top_dielectric_ring_dims(
    *,
    cavity_width_mm: float,
    rod_diameter_mm: float,
    top_gap_mm: float,
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    cavity_height_mm: float | None = None,
) -> tuple[float, float, float]:
    """Return sensible default (od_mm, id_mm, thickness_mm) for a top-end ceramic ring."""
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
    if has_screw:
        target_id = max(tuning_screw_diameter_mm + screw_clr, 0.32 * rod_diameter_mm)
    else:
        target_id = 0.32 * rod_diameter_mm
    max_id = max(0.0, od_mm - 2.0 * min_ring_wall)
    id_mm = max(0.0, min(target_id, max_id))

    max_t = max(0.10, top_gap_mm - min_air_gap)
    thickness_mm = min(max_t, max(0.20 if is_mmw else 0.50, 0.60 * top_gap_mm))
    return (round(od_mm, 3), round(id_mm, 3), round(thickness_mm, 3))


def resolve_top_dielectric_loading(
    spec: TopDielectricRingSpec | None,
    *,
    cavity_width_mm: float,
    rod_diameter_mm: float,
    top_gap_mm: float,
    cavity_height_mm: float | None = None,
    er_bg: float = 1.0,
    post_style: str = "straight_rod",
    post_cross_section: str = "circular",
    tuning_screw_diameter_mm: float = 3.0,
    tuning_screw_depth_mm: float = 0.0,
    strict_gap: bool = True,
) -> ResolvedTopDielectricGeometry:
    """Validate and resolve concentric top-end ceramic ring dimensions and area partitions."""
    r_rod = 0.5 * rod_diameter_mm * 1e-3
    post_area_m2 = math.pi * r_rod * r_rod
    if spec is None or not spec.enabled:
        return ResolvedTopDielectricGeometry(
            enabled=False,
            preset="alumina_996",
            label="Disabled",
            er=1.0,
            tan_d=0.0,
            outer_diameter_mm=0.0,
            inner_diameter_mm=0.0,
            thickness_mm=0.0,
            top_gap_mm=top_gap_mm,
            residual_air_gap_mm=top_gap_mm,
            effective_gap_mm=top_gap_mm / max(er_bg, 1.0),
            covered_area_m2=0.0,
            uncovered_post_area_m2=post_area_m2,
            overhang_area_m2=0.0,
            screw_clearance_mm=0.0,
            wall_clearance_mm=0.5 * max(0.0, cavity_width_mm - rod_diameter_mm),
            air_gap_dominated=False,
            warnings=(),
        )

    if post_style != "straight_rod" or post_cross_section != "circular":
        raise ValueError(
            "Phase 1 top-end dielectric loading supports circular 'straight_rod' posts only "
            f"(got post_style={post_style!r}, post_cross_section={post_cross_section!r})."
        )

    preset_key = spec.preset if spec.preset in TOP_DIELECTRIC_PRESETS else "custom"
    preset_info = TOP_DIELECTRIC_PRESETS[preset_key]
    label = str(preset_info["label"])

    er_d = float(spec.er)
    tan_d = float(spec.tan_d)
    if not (math.isfinite(er_d) and 1.0 <= er_d <= 200.0):
        raise ValueError(f"top_diel_er must be finite in [1.0, 200.0], got {er_d}.")
    if not (math.isfinite(tan_d) and 0.0 <= tan_d <= 0.2):
        raise ValueError(f"top_diel_tan_d must be finite in [0.0, 0.2], got {tan_d}.")

    is_mmw = (cavity_width_mm is not None and cavity_width_mm < 5.0) or (
        cavity_height_mm is not None and cavity_height_mm < 5.0
    )
    min_wall_clr = 0.20 if is_mmw else 0.50
    min_ring_wall = 0.15 if is_mmw else 0.30
    min_air_gap = 0.08 if is_mmw else 0.12
    min_screw_rad_clr = 0.08 if is_mmw else 0.15

    default_od, default_id, _ = recommend_top_dielectric_ring_dims(
        cavity_width_mm=cavity_width_mm,
        rod_diameter_mm=rod_diameter_mm,
        top_gap_mm=max(top_gap_mm, min_air_gap + 0.1),
        tuning_screw_diameter_mm=tuning_screw_diameter_mm,
        tuning_screw_depth_mm=tuning_screw_depth_mm,
        cavity_height_mm=cavity_height_mm,
    )
    od_mm = float(spec.outer_diameter_mm) if spec.outer_diameter_mm is not None else default_od
    id_mm = float(spec.inner_diameter_mm) if spec.inner_diameter_mm is not None else default_id
    t_mm = float(spec.thickness_mm)

    if not (math.isfinite(od_mm) and od_mm > 0.2):
        raise ValueError(f"top_diel_od_mm must be finite and > 0.2 mm, got {od_mm}.")
    if not (math.isfinite(id_mm) and id_mm >= 0.0):
        raise ValueError(f"top_diel_id_mm must be finite and >= 0 mm, got {id_mm}.")
    if not (math.isfinite(t_mm) and t_mm > 0.0):
        raise ValueError(f"top_diel_thickness_mm must be finite and > 0 mm, got {t_mm}.")

    wall_clr_mm = 0.5 * (cavity_width_mm - od_mm)
    if wall_clr_mm < min_wall_clr - 1e-6:
        raise ValueError(
            f"top_diel_od_mm ({od_mm:.2f} mm) leaves insufficient clearance ({wall_clr_mm:.2f} mm < "
            f"{min_wall_clr:.2f} mm) to cavity wall (width={cavity_width_mm:.2f} mm)."
        )

    radial_wall_mm = 0.5 * (od_mm - id_mm)
    if radial_wall_mm < min_ring_wall - 1e-6:
        raise ValueError(
            f"Ceramic ring radial wall ({radial_wall_mm:.2f} mm) is below minimum {min_ring_wall:.2f} mm "
            f"(OD={od_mm:.2f} mm, ID={id_mm:.2f} mm)."
        )

    residual_air_gap_mm = top_gap_mm - t_mm
    if strict_gap and residual_air_gap_mm < min_air_gap - 1e-6:
        raise ValueError(
            f"top_diel_thickness_mm ({t_mm:.2f} mm) exceeds top gap ({top_gap_mm:.2f} mm) "
            f"minus minimum air clearance ({min_air_gap:.2f} mm)."
        )
    eff_res_air_mm = max(min_air_gap, residual_air_gap_mm)

    has_active_screw = tuning_screw_depth_mm > 0.005
    screw_rad_clr_mm = 0.5 * (id_mm - tuning_screw_diameter_mm)
    # Screw enters the ceramic Z-band whenever screw_depth > residual_air_gap
    screw_enters_ring = has_active_screw and (tuning_screw_depth_mm > eff_res_air_mm - 0.05)
    if screw_enters_ring and screw_rad_clr_mm < min_screw_rad_clr - 1e-6:
        raise ValueError(
            f"Tuning screw (D={tuning_screw_diameter_mm:.2f} mm, depth={tuning_screw_depth_mm:.2f} mm) "
            f"interferes with ceramic ring bore (ID={id_mm:.2f} mm; need radial clearance >= {min_screw_rad_clr:.2f} mm)."
        )

    r_od = 0.5 * od_mm * 1e-3
    r_id = 0.5 * id_mm * 1e-3
    r_cov_out = min(r_rod, r_od)
    r_cov_in = min(r_cov_out, r_id)
    covered_area_m2 = math.pi * max(0.0, r_cov_out * r_cov_out - r_cov_in * r_cov_in)
    uncovered_post_area_m2 = max(0.0, post_area_m2 - covered_area_m2)
    r_over_in = max(r_rod, r_id)
    overhang_area_m2 = math.pi * max(0.0, r_od * r_od - r_over_in * r_over_in)

    air_term_mm = eff_res_air_mm / max(er_bg, 1.0)
    diel_term_mm = t_mm / er_d
    effective_gap_mm = air_term_mm + diel_term_mm
    air_gap_dominated = er_d > er_bg * 1.25 and air_term_mm > 3.0 * diel_term_mm

    warnings: list[str] = []
    if has_active_screw and id_mm < tuning_screw_diameter_mm + 2.0 * min_screw_rad_clr - 1e-6:
        warnings.append(
            f"介质环内孔 ID={id_mm:.2f} mm 偏小（螺钉 D={tuning_screw_diameter_mm:.2f} mm），"
            f"螺钉行程被限制在顶部残余空气隙 {eff_res_air_mm:.2f} mm 内。"
        )
    if air_gap_dominated:
        warnings.append(
            f"顶部残余空气隙 {eff_res_air_mm:.2f} mm 远大于等效介质厚度 t/εr={diel_term_mm:.3f} mm，"
            "空气隙电容占主导，小型化收益受限。"
        )
    if od_mm > rod_diameter_mm * 1.35:
        warnings.append(
            f"介质环外径 OD={od_mm:.2f} mm 显著大于杆径 {rod_diameter_mm:.2f} mm，边缘场占比升高，建议以 HFSS 校验。"
        )

    return ResolvedTopDielectricGeometry(
        enabled=True,
        preset=preset_key,
        label=label,
        er=er_d,
        tan_d=tan_d,
        outer_diameter_mm=od_mm,
        inner_diameter_mm=id_mm,
        thickness_mm=t_mm,
        top_gap_mm=top_gap_mm,
        residual_air_gap_mm=eff_res_air_mm,
        effective_gap_mm=effective_gap_mm,
        covered_area_m2=covered_area_m2,
        uncovered_post_area_m2=uncovered_post_area_m2,
        overhang_area_m2=overhang_area_m2,
        screw_clearance_mm=screw_rad_clr_mm,
        wall_clearance_mm=wall_clr_mm,
        air_gap_dominated=air_gap_dominated,
        warnings=tuple(warnings),
    )


def compute_coaxial_open_end_fringe_capacitance_f(
    *,
    perimeter_m: float,
    radial_wall_clearance_m: float,
    gap_m: float,
    er_bg: float = 1.0,
) -> float:
    """Whinnery-Jamieson / Marcuvitz / Somlo coaxial open-end radial & lid fringing capacitance.

    Models the 3D electric-flux discontinuity from the post outer perimeter (``perimeter_m``)
    to both the top ground lid at axial gap ``gap_m`` (Schwarz-Christoffel 90-deg corner factor
    ``2/pi * ln(1 + alpha * s / g)``) and the outer cavity side walls at radial clearance ``s``
    (Somlo open-ended coaxial inner-conductor step baseline ``c_step``). Strictly positive and
    monotonically decreasing in ``gap_m`` across all ``g > 0`` and ``b > d > 0``.
    """
    s_eff_m = max(1e-6, float(radial_wall_clearance_m))
    g_eff_m = max(1e-6, float(gap_m))
    cf_norm = 0.5083 + (2.0 / math.pi) * math.log(1.0 + 0.3825 * (s_eff_m / g_eff_m))
    return EPS0 * max(1.0, float(er_bg)) * max(0.0, float(perimeter_m)) * cf_norm


def compute_coaxial_open_end_capacitance_f(
    *,
    top_area_m2: float,
    perimeter_m: float,
    outer_diameter_mm: float,
    eff_inner_span_mm: float,
    gap_mm: float,
    er_bg: float = 1.0,
) -> float:
    """Total unloaded open-end capacitance ``C_pp + C_fringe(b, d, g)`` for a coaxial post."""
    g_m = max(float(gap_mm), 0.08) * 1e-3
    b_mm = max(0.2, float(outer_diameter_mm))
    s_m = max(1e-6, 0.5 * max(0.02 * b_mm, b_mm - float(eff_inner_span_mm)) * 1e-3)
    er_eff = max(1.0, float(er_bg))
    c_pp = EPS0 * er_eff * max(0.0, float(top_area_m2)) / g_m
    c_fringe = compute_coaxial_open_end_fringe_capacitance_f(
        perimeter_m=perimeter_m,
        radial_wall_clearance_m=s_m,
        gap_m=g_m,
        er_bg=er_eff,
    )
    return c_pp + c_fringe


def compute_straight_rod_top_capacitance_f(
    *,
    rod_diameter_mm: float,
    gap_mm: float,
    er_bg: float,
    resolved_diel: ResolvedTopDielectricGeometry | None,
    outer_diameter_mm: float | None = None,
) -> tuple[float, float, float]:
    """Compute top-end capacitance (excluding tuning screw delta) for circular straight_rod.

    Returns ``(c_top_f, c_diel_branch_f, eta_diel_in_branch)`` where:
    - ``c_top_f`` smoothly reduces to ``compute_coaxial_open_end_capacitance_f`` when disabled,
      ``t_d -> 0``, or ``er_d -> er_bg``.
    - ``eta_diel_in_branch`` is the electric-energy fraction inside the ceramic slice
      within the series two-layer dielectric-air branch.
    """
    r_rod = 0.5 * rod_diameter_mm * 1e-3
    post_area_m2 = math.pi * r_rod * r_rod
    perim_m = 2.0 * math.pi * r_rod
    g_m = max(gap_mm, 0.08) * 1e-3

    if outer_diameter_mm is not None and math.isfinite(outer_diameter_mm) and outer_diameter_mm > rod_diameter_mm:
        b_mm = float(outer_diameter_mm)
    elif resolved_diel is not None and resolved_diel.enabled and resolved_diel.outer_diameter_mm > 0.0:
        b_mm = float(resolved_diel.outer_diameter_mm + 2.0 * max(0.0, resolved_diel.wall_clearance_mm))
    elif resolved_diel is not None and resolved_diel.wall_clearance_mm > 0.0:
        b_mm = float(rod_diameter_mm + 2.0 * resolved_diel.wall_clearance_mm)
    else:
        b_mm = 3.59112 * float(rod_diameter_mm)

    s_m = max(1e-6, 0.5 * max(0.02 * b_mm, b_mm - float(rod_diameter_mm)) * 1e-3)
    c_fringe_air = compute_coaxial_open_end_fringe_capacitance_f(
        perimeter_m=perim_m,
        radial_wall_clearance_m=s_m,
        gap_m=g_m,
        er_bg=er_bg,
    )

    if resolved_diel is None or not resolved_diel.enabled or resolved_diel.thickness_mm <= 0.0:
        return (EPS0 * er_bg * post_area_m2 / g_m + c_fringe_air, 0.0, 0.0)

    t_m = resolved_diel.thickness_mm * 1e-3
    g_air_m = max(0.02e-3, g_m - t_m)
    er_d = max(1.0, resolved_diel.er)
    g_eff_m = (g_air_m / max(er_bg, 1.0)) + (t_m / er_d)
    delta_inv_g = max(0.0, (1.0 / g_eff_m) - (er_bg / g_m))
    fill_ratio = min(1.0, t_m / max(g_m, 1e-6))

    # Area-partitioned two-layer series capacitance over covered annulus + air parallel plate
    c_cov_pp = EPS0 * resolved_diel.covered_area_m2 / g_eff_m
    c_uncov_pp = EPS0 * er_bg * resolved_diel.uncovered_post_area_m2 / g_m
    # Preserve exact Whinnery-Jamieson/Somlo air-fringing baseline and add bounded dielectric-edge & overhang fringing
    c_fringe_diel = 0.12 * EPS0 * resolved_diel.covered_area_m2 * delta_inv_g * fill_ratio
    c_overhang = 0.25 * EPS0 * resolved_diel.overhang_area_m2 * delta_inv_g

    c_top_f = c_cov_pp + c_uncov_pp + c_fringe_air + c_fringe_diel + c_overhang
    eta_diel_in_branch = (t_m / er_d) / max(g_eff_m, 1e-12)
    c_diel_branch_f = c_cov_pp + c_fringe_diel + c_overhang
    return (c_top_f, c_diel_branch_f, eta_diel_in_branch)


def compute_analytic_participation_pe(
    *,
    theta_rad: float,
    c_diel_branch_f: float,
    c_total_load_f: float,
    eta_diel_in_branch: float,
) -> float:
    """Closed-form combline dielectric electric-energy participation factor p_e in [0, 1]."""
    if c_diel_branch_f <= 0.0 or c_total_load_f <= 0.0 or eta_diel_in_branch <= 0.0:
        return 0.0
    denom = theta_rad + 0.5 * math.sin(2.0 * theta_rad)
    if denom <= 1e-12:
        return 0.0
    eta_cap = max(0.0, min(1.0, math.sin(2.0 * theta_rad) / denom))
    branch_share = max(0.0, min(1.0, c_diel_branch_f / c_total_load_f))
    return max(0.0, min(1.0, eta_cap * branch_share * eta_diel_in_branch))


def compute_dielectric_loss_qu(
    *,
    q_conductor: float,
    pe: float,
    tan_d: float,
) -> tuple[float, float | None]:
    """Combine conductor Q_c and dielectric loss Q_d = 1 / (p_e * tan_d).

    Returns ``(q_u, q_dielectric)`` where ``q_dielectric`` is ``None`` when lossless.
    """
    if q_conductor <= 0.0:
        return (0.0, None)
    eff_loss = max(0.0, pe) * max(0.0, tan_d)
    if eff_loss <= 1e-12:
        return (q_conductor, None)
    q_d = 1.0 / eff_loss
    q_u = 1.0 / ((1.0 / q_conductor) + eff_loss)
    return (q_u, q_d)
