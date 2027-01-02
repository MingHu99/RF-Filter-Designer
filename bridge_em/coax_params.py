"""Pure parameter dataclasses, material palettes, and dimension resolvers for 3D CAD models.

Extracted from ``bridge_em/geometry_3d.py`` so callers can inspect/validate CAD parameters
without loading CSG/mesh generation routines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from bridge_em.primitives_3d import AxisName

CavityCrossSection = Literal["square", "circular"]
PostCrossSection = Literal["circular", "square"]
ResonatorPostStyle = Literal[
    "straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"
]
PortTapStyle = Literal["direct_tap", "capacitive_probe", "inductive_loop"]
PortMountFace = Literal["side_wall", "end_wall", "bottom_floor"]
CrossCouplingStyle = Literal[
    "capacitive_probe",
    "reversed_post",
    "coupling_screw_window",
    "inductive_iris",
    "interdigital_inline",
]
HousingMaterial = Literal["silver", "copper", "aluminum", "brass", "gold"]
ScrewMaterial = Literal["silver", "invar_silver", "copper", "brass", "stainless_steel"]
FeedthroughPreset = Literal[
    "bead_038",
    "bead_030",
    "bead_050",
    "bead_0635",
    "sma_ptfe_127",
    "conn_185_ptfe_030",
    "bead_020_mmwave",
    "custom",
]
FeedthroughDielectric = Literal["corning_7070", "sealing_glass_48", "ptfe", "custom"]
TapConnectionStyle = Literal["integral_arm", "bent_pin"]

_VALID_CROSS_SECTIONS: tuple[str, ...] = ("square", "circular")
_VALID_POST_CROSS_SECTIONS: tuple[str, ...] = ("circular", "square")
_VALID_POST_STYLES: tuple[str, ...] = (
    "straight_rod",
    "top_hat_disk",
    "hollow_post",
    "stepped_sir",
    "t_shaped_sir",
)
_VALID_TAP_STYLES: tuple[str, ...] = ("direct_tap", "capacitive_probe", "inductive_loop")
_VALID_PORT_FACES: tuple[str, ...] = ("side_wall", "end_wall", "bottom_floor")
_VALID_CROSS_COUPLING_STYLES: tuple[str, ...] = (
    "capacitive_probe",
    "reversed_post",
    "coupling_screw_window",
    "inductive_iris",
    "interdigital_inline",
)
_VALID_HOUSING_MATERIALS: tuple[str, ...] = ("silver", "copper", "aluminum", "brass", "gold")
_VALID_SCREW_MATERIALS: tuple[str, ...] = (
    "silver",
    "invar_silver",
    "copper",
    "brass",
    "stainless_steel",
)
_VALID_FEEDTHROUGH_PRESETS: tuple[str, ...] = (
    "bead_038",
    "bead_030",
    "bead_050",
    "bead_0635",
    "sma_ptfe_127",
    "conn_185_ptfe_030",
    "bead_020_mmwave",
    "custom",
)
_VALID_FEEDTHROUGH_DIELECTRICS: tuple[str, ...] = (
    "corning_7070",
    "sealing_glass_48",
    "ptfe",
    "custom",
)
_VALID_TAP_CONNECTION_STYLES: tuple[str, ...] = ("integral_arm", "bent_pin")

_FEEDTHROUGH_PRESET_SPECS: dict[str, dict[str, float | str]] = {
    "bead_038": {
        "d_pin": 0.38,
        "d_diel": 2.05,
        "d_sleeve": 2.50,
        "er": 4.1,
        "tand": 0.0006,
        "pin_in": 1.8,
        "bead_len": 2.00,
        "dielectric": "corning_7070",
    },
    "bead_030": {
        "d_pin": 0.30,
        "d_diel": 1.62,
        "d_sleeve": 2.00,
        "er": 4.1,
        "tand": 0.0006,
        "pin_in": 1.5,
        "bead_len": 1.90,
        "dielectric": "corning_7070",
    },
    "bead_050": {
        "d_pin": 0.50,
        "d_diel": 2.50,
        "d_sleeve": 3.00,
        "er": 3.75,
        "tand": 0.0008,
        "pin_in": 2.0,
        "bead_len": 2.50,
        "dielectric": "corning_7070",
    },
    "bead_0635": {
        "d_pin": 0.635,
        "d_diel": 3.44,
        "d_sleeve": 4.00,
        "er": 4.1,
        "tand": 0.0006,
        "pin_in": 2.2,
        "bead_len": 3.00,
        "dielectric": "corning_7070",
    },
    "sma_ptfe_127": {
        "d_pin": 1.27,
        "d_diel": 4.25,
        "d_sleeve": 4.25,
        "er": 2.1,
        "tand": 0.0002,
        "pin_in": 2.2,
        "bead_len": 3.20,
        "dielectric": "ptfe",
    },
    "conn_185_ptfe_030": {
        "d_pin": 0.30,
        "d_diel": 0.99,
        "d_sleeve": 1.35,
        "er": 2.05,
        "tand": 0.0002,
        "pin_in": 0.38,
        "bead_len": 1.60,
        "dielectric": "ptfe",
    },
    "bead_020_mmwave": {
        "d_pin": 0.20,
        "d_diel": 1.06,
        "d_sleeve": 1.35,
        "er": 4.00,
        "tand": 0.0007,
        "pin_in": 0.38,
        "bead_len": 1.50,
        "dielectric": "corning_7070",
    },
}

_UNSET_DEPTHS: Any = object()


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _is_real_number(val: object) -> bool:
    return isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, bool)


def _require_finite_positive(name: str, val: object) -> float:
    if not _is_real_number(val):
        raise ValueError(f"{name} must be a finite positive number, got {val!r}.")
    fval = float(val)  # type: ignore[arg-type]
    if not (math.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {fval}.")
    return fval


def _require_finite_nonneg(name: str, val: object) -> float:
    if not _is_real_number(val):
        raise ValueError(f"{name} must be a finite non-negative number, got {val!r}.")
    fval = float(val)  # type: ignore[arg-type]
    if not (math.isfinite(fval) and fval >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0, got {fval}.")
    return fval


def _is_strict_int(val: object) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _require_order(order: object) -> int:
    if not _is_strict_int(order):
        raise ValueError(f"order must be an integer in [2, 16], got {order!r}.")
    ival = int(order)  # type: ignore[call-overload]
    if not (2 <= ival <= 16):
        raise ValueError(f"order must be in [2, 16], got {ival}.")
    return ival


def _require_literal(name: str, val: object, allowed: tuple[str, ...]) -> str:
    if not isinstance(val, str) or val not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {val!r}.")
    return val


def _clamp(val: float, lo: float, hi: float) -> float:
    if hi < lo:
        return lo
    return max(lo, min(hi, val))


# ---------------------------------------------------------------------------
# Parametric Input Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoaxialCavity3DParams:
    """Parametric 3D specification for an N-pole coaxial combline cavity filter."""

    order: int
    cavity_width_mm: float = 24.0
    cavity_height_mm: float = 28.0
    rod_diameter_mm: float = 6.68
    rod_lengths_mm: tuple[float, ...] = ()
    iris_widths_mm: tuple[float, ...] = ()
    iris_thickness_mm: float = 3.0
    wall_thickness_mm: float = 3.0
    tuning_screw_diameter_mm: float = 3.0
    tuning_screw_diameters_mm: tuple[float, ...] | None = None
    iris_screw_diameter_mm: float | None = None
    iris_screw_diameters_mm: tuple[float, ...] | None = None
    tuning_screw_depths_mm: tuple[float, ...] = field(default=_UNSET_DEPTHS)
    tap_heights_mm: tuple[float, float] = (8.0, 8.0)
    cross_iris: tuple[tuple[int, int, float], ...] = ()
    negative_cross_pairs: tuple[tuple[int, int], ...] = ()
    port_heights_mm: tuple[float, float] | None = None
    cross_section: CavityCrossSection = "square"
    cavity_corner_radius_mm: float = 0.0
    post_style: ResonatorPostStyle = "straight_rod"
    top_hat_diameter_mm: float | None = None
    top_hat_thickness_mm: float = 3.0
    hollow_bore_diameter_mm: float | None = None
    tap_style: PortTapStyle = "direct_tap"
    port_face: PortMountFace = "end_wall"
    probe_gap_mm: float = 1.2
    loop_area_mm2: float = 18.0
    cross_coupling_style: CrossCouplingStyle = "capacitive_probe"
    housing_material: HousingMaterial = "silver"
    resonator_material: HousingMaterial | None = None
    screw_material: ScrewMaterial = "silver"
    waveport_deembed: bool = True
    post_cross_section: Literal["circular", "square"] = "circular"
    hollow_bore_depth_mm: float | None = None
    iris_coupling_screw_depth_mm: float = 0.0
    iris_screw_depths_mm: tuple[float, ...] | None = None
    iris_heights_mm: tuple[float, ...] | None = None
    iris_thicknesses_mm: tuple[float, ...] | None = None
    cross_probe_pens_mm: tuple[tuple[int, int, float], ...] = ()
    feedthrough_preset: FeedthroughPreset = "bead_038"
    feedthrough_dielectric: FeedthroughDielectric = "corning_7070"
    feedthrough_er: float = 4.1
    feedthrough_tand: float = 0.0006
    feedthrough_pin_diameter_mm: float = 0.38
    feedthrough_diel_diameter_mm: float | None = 2.05
    feedthrough_sleeve_diameter_mm: float | None = 2.50
    feedthrough_pin_protrusion_mm: float = 1.8
    tap_connection_style: TapConnectionStyle = "integral_arm"
    tap_arm_width_mm: float = 2.0
    tap_arm_thickness_mm: float = 1.8
    tap_wall_clearance_mm: float = 1.2
    channel_mode: Literal["iris_septum", "open_channel"] = "iris_septum"
    post_spacings_mm: tuple[float, ...] | None = None
    end_wall_clearances_mm: tuple[float, float] | None = None
    # Optional per-face engineering wall thicknesses (None -> uniform wall_thickness_mm fallback):
    # - cover_thickness_mm: removable cover plate (typically 1.0 - 1.5 mm)
    # - side_wall_thickness_mm: non-port fixed lateral wall (compact ~1.5-2.0 mm at high freq in fixture; thicker at low freq)
    # - port_wall_thickness_mm: feedthrough penetration wall (matched to glass-bead / PTFE insulator length)
    cover_thickness_mm: float | None = None
    side_wall_thickness_mm: float | None = None
    port_wall_thickness_mm: float | None = None
    # Phase 1 coaxial top-end localized dielectric loading (concentric ceramic ring seated on post top)
    top_diel_enabled: bool = False
    top_diel_preset: str = "alumina_996"
    top_diel_er: float = 9.8
    top_diel_tan_d: float = 0.0002
    top_diel_od_mm: float | None = None
    top_diel_id_mm: float | None = None
    top_diel_thickness_mm: float = 1.5

    def __post_init__(self) -> None:
        order = _require_order(self.order)
        object.__setattr__(self, "order", order)

        cross_section = _require_literal(
            "cross_section", self.cross_section, _VALID_CROSS_SECTIONS
        )
        post_cross_section = _require_literal(
            "post_cross_section", self.post_cross_section, _VALID_POST_CROSS_SECTIONS
        )
        post_style = _require_literal("post_style", self.post_style, _VALID_POST_STYLES)
        tap_style = _require_literal("tap_style", self.tap_style, _VALID_TAP_STYLES)
        port_face = _require_literal("port_face", self.port_face, _VALID_PORT_FACES)
        cross_coupling_style = _require_literal(
            "cross_coupling_style", self.cross_coupling_style, _VALID_CROSS_COUPLING_STYLES
        )
        housing_material = _require_literal(
            "housing_material", self.housing_material, _VALID_HOUSING_MATERIALS
        )
        resonator_material = (
            _require_literal(
                "resonator_material", self.resonator_material, _VALID_HOUSING_MATERIALS
            )
            if self.resonator_material is not None
            else None
        )
        screw_material = _require_literal(
            "screw_material", self.screw_material, _VALID_SCREW_MATERIALS
        )
        object.__setattr__(self, "cross_section", cross_section)
        object.__setattr__(self, "post_cross_section", post_cross_section)
        object.__setattr__(self, "post_style", post_style)
        object.__setattr__(self, "tap_style", tap_style)
        object.__setattr__(self, "port_face", port_face)
        object.__setattr__(self, "cross_coupling_style", cross_coupling_style)
        object.__setattr__(self, "housing_material", housing_material)
        object.__setattr__(self, "resonator_material", resonator_material)
        object.__setattr__(self, "screw_material", screw_material)
        object.__setattr__(self, "waveport_deembed", bool(self.waveport_deembed))

        cw = _require_finite_positive("cavity_width_mm", self.cavity_width_mm)
        ch = _require_finite_positive("cavity_height_mm", self.cavity_height_mm)
        if cw <= 0.6:
            raise ValueError(f"cavity_width_mm must be > 0.6 mm, got {cw}.")
        if ch <= 0.6:
            raise ValueError(f"cavity_height_mm must be > 0.6 mm, got {ch}.")
        object.__setattr__(self, "cavity_width_mm", cw)
        object.__setattr__(self, "cavity_height_mm", ch)
        rad_clr = 0.20 if cw < 5.0 else 0.5
        h_clr = 0.12 if ch < 4.0 else 0.5
        screw_gap_clr = 0.10 if ch < 4.0 else 0.2

        raw_rc = float(self.cavity_corner_radius_mm)
        if not math.isfinite(raw_rc) or raw_rc < 0.0:
            raise ValueError(
                f"cavity_corner_radius_mm must be finite and >= 0, got {self.cavity_corner_radius_mm}."
            )
        if cross_section == "circular":
            eff_rc = 0.0
        else:
            max_rc = 0.44 * cw
            if raw_rc > max_rc:
                raise ValueError(
                    f"cavity_corner_radius_mm ({raw_rc:.3f}) must be <= 0.44 * cavity_width_mm ({max_rc:.3f})."
                )
            eff_rc = raw_rc
        object.__setattr__(self, "cavity_corner_radius_mm", eff_rc)

        rod_d = _require_finite_positive("rod_diameter_mm", self.rod_diameter_mm)
        if rod_d >= cw - rad_clr:
            raise ValueError(
                f"rod_diameter_mm ({rod_d}) must be < cavity_width_mm - {rad_clr} ({cw - rad_clr})."
            )
        if cross_section == "circular" and post_cross_section == "square":
            rod_diag = rod_d * math.sqrt(2.0)
            if rod_diag >= cw - rad_clr:
                raise ValueError(
                    f"Square post diagonal rod_diameter_mm * sqrt(2) ({rod_diag:.4f}) "
                    f"exceeds circular cavity bore cavity_width_mm - {rad_clr} ({cw - rad_clr})."
                )
        elif cross_section == "square" and post_cross_section == "square" and eff_rc > 1e-4:
            # Square post corner at (rod_d/2, rod_d/2) must stay inside rounded cavity corner arc
            max_sq_w = cw - (2.0 - math.sqrt(2.0)) * eff_rc - rad_clr
            if rod_d >= max_sq_w:
                raise ValueError(
                    f"Square post width rod_diameter_mm ({rod_d:.4f}) interferes with cavity corner fillet "
                    f"R={eff_rc:.2f} mm (max allowed {max_sq_w:.4f} mm)."
                )
        object.__setattr__(self, "rod_diameter_mm", rod_d)

        if self.rod_lengths_mm is None or isinstance(self.rod_lengths_mm, (str, bytes)):
            raise ValueError("rod_lengths_mm must be a sequence of length == order.")
        rod_lens = tuple(
            _require_finite_positive(f"rod_lengths_mm[{i}]", v)
            for i, v in enumerate(self.rod_lengths_mm)
        )
        if len(rod_lens) != order:
            raise ValueError(
                f"rod_lengths_mm length ({len(rod_lens)}) must equal order ({order})."
            )
        for i, rl in enumerate(rod_lens):
            if rl >= ch - h_clr:
                raise ValueError(
                    f"rod_lengths_mm[{i}] ({rl}) must be < cavity_height_mm - {h_clr} ({ch - h_clr})."
                )
        object.__setattr__(self, "rod_lengths_mm", rod_lens)

        if self.top_hat_diameter_mm is not None:
            hat_d = _require_finite_positive("top_hat_diameter_mm", self.top_hat_diameter_mm)
            if hat_d >= cw - rad_clr:
                raise ValueError(
                    f"top_hat_diameter_mm ({hat_d}) must be < cavity_width_mm - {rad_clr} ({cw - rad_clr})."
                )
            if (
                post_style in ("top_hat_disk", "stepped_sir")
                and cross_section == "circular"
                and post_cross_section == "square"
            ):
                hat_diag = hat_d * math.sqrt(2.0)
                if hat_diag >= cw - rad_clr:
                    raise ValueError(
                        f"Square top-hat/SIR diagonal top_hat_diameter_mm * sqrt(2) "
                        f"({hat_diag:.4f}) exceeds circular cavity bore "
                        f"cavity_width_mm - {rad_clr} ({cw - rad_clr})."
                    )
            elif post_style == "t_shaped_sir" and cross_section == "circular":
                hat_diag = math.hypot(hat_d, rod_d)
                if hat_diag >= cw - rad_clr:
                    raise ValueError(
                        f"T-shaped SIR diagonal hypot(top_hat_diameter_mm, rod_diameter_mm) "
                        f"({hat_diag:.4f}) exceeds circular cavity bore "
                        f"cavity_width_mm - {rad_clr} ({cw - rad_clr})."
                    )
            elif (
                post_style in ("top_hat_disk", "stepped_sir")
                and cross_section == "square"
                and post_cross_section == "square"
                and eff_rc > 1e-4
            ):
                max_sq_hat = cw - (2.0 - math.sqrt(2.0)) * eff_rc - rad_clr
                if hat_d >= max_sq_hat:
                    raise ValueError(
                        f"Square top-hat/SIR width top_hat_diameter_mm ({hat_d:.4f}) interferes with "
                        f"cavity corner fillet R={eff_rc:.2f} mm (max allowed {max_sq_hat:.4f} mm)."
                    )
            elif (
                post_style == "t_shaped_sir"
                and cross_section == "square"
                and eff_rc > 1e-4
            ):
                inner_half = 0.5 * cw - eff_rc
                dx_c = max(0.0, 0.5 * rod_d - inner_half)
                dy_c = max(0.0, 0.5 * hat_d - inner_half)
                if dx_c > 0.0 and dy_c > 0.0 and math.hypot(dx_c, dy_c) >= eff_rc - 0.5 * rad_clr:
                    raise ValueError(
                        f"T-shaped SIR head ({rod_d:.4f} x {hat_d:.4f} mm) interferes with "
                        f"cavity corner fillet R={eff_rc:.2f} mm."
                    )
            object.__setattr__(self, "top_hat_diameter_mm", hat_d)

        hat_t = _require_finite_positive("top_hat_thickness_mm", self.top_hat_thickness_mm)
        min_rl = min(rod_lens)
        hat_clr = 0.15 if min_rl < 2.5 else 0.5
        if post_style == "top_hat_disk" and hat_t >= min_rl - hat_clr:
            raise ValueError(
                f"top_hat_thickness_mm ({hat_t}) must be < min(rod_lengths_mm) - {hat_clr} ({min_rl - hat_clr})."
            )
        if post_style != "top_hat_disk" and hat_t != 3.0 and hat_t >= min_rl - hat_clr:
            raise ValueError(
                f"top_hat_thickness_mm ({hat_t}) must be < min(rod_lengths_mm) - {hat_clr} ({min_rl - hat_clr})."
            )
        object.__setattr__(self, "top_hat_thickness_mm", hat_t)

        if self.hollow_bore_diameter_mm is not None:
            bore_d = _require_finite_positive(
                "hollow_bore_diameter_mm", self.hollow_bore_diameter_mm
            )
            bore_wall_clr = 0.20 if rod_d < 1.5 else 0.4
            if post_style == "hollow_post" and bore_d >= rod_d - bore_wall_clr:
                raise ValueError(
                    f"hollow_bore_diameter_mm ({bore_d}) must be < rod_diameter_mm - {bore_wall_clr} ({rod_d - bore_wall_clr})."
                )
            object.__setattr__(self, "hollow_bore_diameter_mm", bore_d)

        bore_depth_opt: float | None = None
        if self.hollow_bore_depth_mm is not None:
            bore_depth_opt = _require_finite_positive(
                "hollow_bore_depth_mm", self.hollow_bore_depth_mm
            )
            min_bd = 0.20 if min_rl < 2.5 else 0.5
            base_bd_clr = 0.20 if min_rl < 2.5 else 0.8
            if post_style == "hollow_post" and not (min_bd < bore_depth_opt <= min_rl - base_bd_clr):
                raise ValueError(
                    f"hollow_bore_depth_mm ({bore_depth_opt}) must satisfy "
                    f"{min_bd} < bore_depth <= min(rod_lengths_mm) - {base_bd_clr} ({min_rl - base_bd_clr}) "
                    f"for hollow_post."
                )
            object.__setattr__(self, "hollow_bore_depth_mm", bore_depth_opt)

        probe_gap = _require_finite_positive("probe_gap_mm", self.probe_gap_mm)
        if probe_gap <= 0.05:
            raise ValueError(f"probe_gap_mm ({probe_gap}) must be > 0.05 mm.")
        object.__setattr__(self, "probe_gap_mm", probe_gap)

        loop_area = _require_finite_positive("loop_area_mm2", self.loop_area_mm2)
        if loop_area <= 0.2:
            raise ValueError(f"loop_area_mm2 ({loop_area}) must be > 0.2 mm^2.")
        object.__setattr__(self, "loop_area_mm2", loop_area)

        eff_ch_mode, iris_t = self._validate_channel_and_iris_widths(
            order=order, cw=cw, rod_d=rod_d, post_style=post_style
        )
        self._validate_walls_screws_and_ports(
            order=order,
            cw=cw,
            ch=ch,
            rad_clr=rad_clr,
            screw_gap_clr=screw_gap_clr,
            post_style=post_style,
            rod_lens=rod_lens,
            bore_depth_opt=bore_depth_opt,
            iris_t=iris_t,
        )
        self._validate_cross_couplings_and_iris_extras(
            order=order, cw=cw, ch=ch, eff_ch_mode=eff_ch_mode
        )
        self._validate_feedthrough_and_tap()

    def _validate_channel_and_iris_widths(
        self,
        *,
        order: int,
        cw: float,
        rod_d: float,
        post_style: str,
    ) -> tuple[Literal["iris_septum", "open_channel"], float]:
        raw_ch_mode = self.channel_mode
        if raw_ch_mode not in ("iris_septum", "open_channel"):
            raise ValueError(f"channel_mode must be 'iris_septum' or 'open_channel', got {raw_ch_mode!r}.")
        eff_ch_mode: Literal["iris_septum", "open_channel"] = raw_ch_mode
        if self.post_spacings_mm is not None or (
            self.cross_coupling_style == "interdigital_inline"
            and isinstance(self.iris_thickness_mm, (int, float))
            and float(self.iris_thickness_mm) <= 1e-6
        ):
            eff_ch_mode = "open_channel"
        if eff_ch_mode == "open_channel" and (
            order >= 4
            and any(abs(int(ci) - int(cj)) >= 2 for ci, cj, _ in self.cross_iris)
        ):
            raise ValueError(
                "channel_mode='open_channel' only supports inline (unfolded) layouts without folded "
                "non-adjacent cross-couplings; use channel_mode='iris_septum' for folded filters."
            )
        object.__setattr__(self, "channel_mode", eff_ch_mode)

        max_post_span_x = max(
            rod_d,
            float(self.top_hat_diameter_mm)
            if self.top_hat_diameter_mm is not None
            and post_style in ("top_hat_disk", "stepped_sir")
            else rod_d,
        )
        if eff_ch_mode == "open_channel":
            raw_sp = self.post_spacings_mm
            if raw_sp is None:
                if self.iris_widths_mm and len(self.iris_widths_mm) == order - 1:
                    raw_sp = self.iris_widths_mm
                else:
                    raw_sp = (max(max_post_span_x + 0.35, 0.9 * cw),) * (order - 1)
            if isinstance(raw_sp, (str, bytes)):
                raise ValueError("post_spacings_mm must be a sequence of length == order - 1.")
            spacings = tuple(
                _require_finite_positive(f"post_spacings_mm[{i}]", v)
                for i, v in enumerate(raw_sp)
            )
            if len(spacings) != order - 1:
                raise ValueError(
                    f"post_spacings_mm length ({len(spacings)}) must equal order - 1 ({order - 1})."
                )
            min_sp = max_post_span_x + 0.12
            for i, sp_v in enumerate(spacings):
                if sp_v <= min_sp:
                    raise ValueError(
                        f"post_spacings_mm[{i}] ({sp_v}) must exceed max post span + 0.12 ({min_sp:.3f} mm)."
                    )
            object.__setattr__(self, "post_spacings_mm", spacings)
            if self.end_wall_clearances_mm is not None:
                if len(self.end_wall_clearances_mm) != 2:
                    raise ValueError("end_wall_clearances_mm must be a 2-tuple (s_end_in, s_end_out).")
                s_in = _require_finite_positive("end_wall_clearances_mm[0]", self.end_wall_clearances_mm[0])
                s_out = _require_finite_positive("end_wall_clearances_mm[1]", self.end_wall_clearances_mm[1])
                min_end = 0.5 * max_post_span_x + 0.12
                if s_in <= min_end or s_out <= min_end:
                    raise ValueError(
                        f"end_wall_clearances_mm ({s_in}, {s_out}) must each exceed {min_end:.3f} mm."
                    )
                object.__setattr__(self, "end_wall_clearances_mm", (s_in, s_out))
            else:
                object.__setattr__(self, "end_wall_clearances_mm", (0.5 * cw, 0.5 * cw))
            object.__setattr__(self, "iris_widths_mm", (round(0.85 * cw, 4),) * (order - 1))
            return eff_ch_mode, 0.0

        if self.iris_widths_mm is None or isinstance(self.iris_widths_mm, (str, bytes)):
            raise ValueError("iris_widths_mm must be a sequence of length == order - 1.")
        iris_ws = tuple(
            _require_finite_nonneg(f"iris_widths_mm[{i}]", v)
            for i, v in enumerate(self.iris_widths_mm)
        )
        if len(iris_ws) != order - 1:
            raise ValueError(
                f"iris_widths_mm length ({len(iris_ws)}) must equal order - 1 ({order - 1})."
            )
        for i, iw in enumerate(iris_ws):
            if iw >= cw:
                raise ValueError(f"iris_widths_mm[{i}] ({iw}) must be < cavity_width_mm ({cw}).")
        if not any(iw > 1e-6 for iw in iris_ws) and not self.cross_iris:
            raise ValueError(
                "At least one active coupling aperture in iris_widths_mm or cross_iris must be > 0."
            )
        object.__setattr__(self, "iris_widths_mm", iris_ws)
        iris_t = _require_finite_positive("iris_thickness_mm", self.iris_thickness_mm)
        return eff_ch_mode, iris_t

    def _validate_walls_screws_and_ports(
        self,
        *,
        order: int,
        cw: float,
        ch: float,
        rad_clr: float,
        screw_gap_clr: float,
        post_style: str,
        rod_lens: tuple[float, ...],
        bore_depth_opt: float | None,
        iris_t: float,
    ) -> None:
        wall_t = _require_finite_positive("wall_thickness_mm", self.wall_thickness_mm)
        for _w_attr in ("cover_thickness_mm", "side_wall_thickness_mm", "port_wall_thickness_mm"):
            _w_raw = getattr(self, _w_attr)
            if _w_raw is not None:
                _w_val = _require_finite_positive(_w_attr, _w_raw)
                if not (0.4 <= _w_val <= 30.0):
                    raise ValueError(f"{_w_attr} ({_w_val}) must be in [0.4, 30.0] mm.")
                object.__setattr__(self, _w_attr, _w_val)
        screw_d = _require_finite_positive("tuning_screw_diameter_mm", self.tuning_screw_diameter_mm)
        if screw_d >= cw - rad_clr:
            raise ValueError(
                f"tuning_screw_diameter_mm ({screw_d}) must be < cavity_width_mm - {rad_clr}."
            )
        object.__setattr__(self, "iris_thickness_mm", iris_t)
        object.__setattr__(self, "wall_thickness_mm", wall_t)
        object.__setattr__(self, "tuning_screw_diameter_mm", screw_d)

        if self.tuning_screw_diameters_mm is not None:
            if isinstance(self.tuning_screw_diameters_mm, (str, bytes)):
                raise ValueError("tuning_screw_diameters_mm must be a sequence of length == order.")
            t_ds = tuple(
                _require_finite_positive(f"tuning_screw_diameters_mm[{i}]", v)
                for i, v in enumerate(self.tuning_screw_diameters_mm)
            )
            if len(t_ds) != order:
                raise ValueError(
                    f"tuning_screw_diameters_mm length ({len(t_ds)}) must equal order ({order})."
                )
            for i, td in enumerate(t_ds):
                if td >= cw - rad_clr:
                    raise ValueError(
                        f"tuning_screw_diameters_mm[{i}] ({td}) must be < cavity_width_mm - {rad_clr}."
                    )
            object.__setattr__(self, "tuning_screw_diameters_mm", t_ds)

        if self.iris_screw_diameter_mm is not None:
            i_sd = _require_finite_positive("iris_screw_diameter_mm", self.iris_screw_diameter_mm)
            if i_sd >= cw - rad_clr:
                raise ValueError(
                    f"iris_screw_diameter_mm ({i_sd}) must be < cavity_width_mm - {rad_clr}."
                )
            object.__setattr__(self, "iris_screw_diameter_mm", i_sd)

        if self.iris_screw_diameters_mm is not None:
            if isinstance(self.iris_screw_diameters_mm, (str, bytes)):
                raise ValueError("iris_screw_diameters_mm must be a sequence of length == order - 1.")
            i_ds = tuple(
                _require_finite_positive(f"iris_screw_diameters_mm[{i}]", v)
                for i, v in enumerate(self.iris_screw_diameters_mm)
            )
            if len(i_ds) != order - 1:
                raise ValueError(
                    f"iris_screw_diameters_mm length ({len(i_ds)}) must equal order - 1 ({order - 1})."
                )
            for i, id_mm in enumerate(i_ds):
                if id_mm >= cw - rad_clr:
                    raise ValueError(
                        f"iris_screw_diameters_mm[{i}] ({id_mm}) must be < cavity_width_mm - {rad_clr}."
                    )
            object.__setattr__(self, "iris_screw_diameters_mm", i_ds)

        iris_screw_d = _require_finite_nonneg(
            "iris_coupling_screw_depth_mm", self.iris_coupling_screw_depth_mm
        )
        iris_sd_clr = 0.20 if ch < 4.0 else 1.0
        if iris_screw_d > ch - iris_sd_clr:
            raise ValueError(
                f"iris_coupling_screw_depth_mm ({iris_screw_d}) must be <= "
                f"cavity_height_mm - {iris_sd_clr} ({ch - iris_sd_clr})."
            )
        object.__setattr__(self, "iris_coupling_screw_depth_mm", iris_screw_d)

        raw_depths = self.tuning_screw_depths_mm
        if raw_depths is _UNSET_DEPTHS:
            depths = tuple(
                round(min(2.0, max(0.0, 0.4 * (ch - 0.25 - rl))), 6) for rl in rod_lens
            )
        else:
            if raw_depths is None or isinstance(raw_depths, (str, bytes)):
                raise ValueError("tuning_screw_depths_mm must be a sequence of length == order.")
            depths = tuple(
                _require_finite_nonneg(f"tuning_screw_depths_mm[{i}]", v)
                for i, v in enumerate(raw_depths)
            )
        if len(depths) != order:
            raise ValueError(
                f"tuning_screw_depths_mm length ({len(depths)}) must equal order ({order})."
            )
        if post_style == "hollow_post":
            for i, (rl, sd) in enumerate(zip(rod_lens, depths, strict=True)):
                eff_bore = _effective_hollow_bore_depth(rl, bore_depth_opt)
                max_sd = (ch - rl) + eff_bore - 0.25
                if sd >= max_sd:
                    raise ValueError(
                        f"tuning_screw_depths_mm[{i}] ({sd}) must be < "
                        f"(cavity_height_mm - rod_lengths_mm[{i}]) + eff_bore - 0.25 "
                        f"({max_sd}) for hollow_post."
                    )
        else:
            for i, (rl, sd) in enumerate(zip(rod_lens, depths, strict=True)):
                if rl + sd >= ch - screw_gap_clr:
                    raise ValueError(
                        f"rod_lengths_mm[{i}] + tuning_screw_depths_mm[{i}] ({rl + sd}) "
                        f"must be < cavity_height_mm - {screw_gap_clr} ({ch - screw_gap_clr})."
                    )
        object.__setattr__(self, "tuning_screw_depths_mm", depths)

        if (
            self.tap_heights_mm is None
            or isinstance(self.tap_heights_mm, (str, bytes))
            or len(self.tap_heights_mm) != 2
        ):
            raise ValueError("tap_heights_mm must be a 2-tuple of positive heights.")
        tap_in = _require_finite_positive("tap_heights_mm[0]", self.tap_heights_mm[0])
        tap_out = _require_finite_positive("tap_heights_mm[1]", self.tap_heights_mm[1])
        if tap_in >= ch - screw_gap_clr or tap_out >= ch - screw_gap_clr:
            raise ValueError(
                f"tap_heights_mm ({tap_in}, {tap_out}) must be < cavity_height_mm - {screw_gap_clr}."
            )
        object.__setattr__(self, "tap_heights_mm", (tap_in, tap_out))

        if self.port_heights_mm is not None:
            if (
                isinstance(self.port_heights_mm, (str, bytes))
                or not isinstance(self.port_heights_mm, Sequence)
                or len(self.port_heights_mm) != 2
            ):
                raise ValueError("port_heights_mm must be a 2-tuple of positive heights.")
            port_in = _require_finite_positive("port_heights_mm[0]", self.port_heights_mm[0])
            port_out = _require_finite_positive("port_heights_mm[1]", self.port_heights_mm[1])
            if port_in >= ch - screw_gap_clr or port_out >= ch - screw_gap_clr:
                raise ValueError(
                    f"port_heights_mm ({port_in}, {port_out}) must be < cavity_height_mm - {screw_gap_clr}."
                )
            object.__setattr__(self, "port_heights_mm", (port_in, port_out))

    def _validate_cross_couplings_and_iris_extras(
        self,
        *,
        order: int,
        cw: float,
        ch: float,
        eff_ch_mode: Literal["iris_septum", "open_channel"],
    ) -> None:
        if self.cross_iris is None or isinstance(self.cross_iris, (str, bytes)):
            raise ValueError("cross_iris must be a sequence of (i, j, width_mm) tuples.")
        raw_cross = list(self.cross_iris)
        normalized_cross: list[tuple[int, int, float]] = []
        if raw_cross:
            raw_indices: list[int] = []
            for idx, entry in enumerate(raw_cross):
                if not isinstance(entry, Sequence) or len(entry) != 3:
                    raise ValueError(
                        f"cross_iris[{idx}] must be a (i, j, width_mm) 3-tuple, got {entry!r}."
                    )
                ri, rj, _ = entry
                if not (_is_strict_int(ri) and _is_strict_int(rj)):
                    raise ValueError(f"cross_iris[{idx}] resonator indices must be integers.")
                raw_indices.extend([int(ri), int(rj)])

            use_one_based = (max(raw_indices) == order) and (min(raw_indices) >= 1)
            for idx, (ri, rj, rw) in enumerate(raw_cross):
                ii = int(ri) - (1 if use_one_based else 0)
                jj = int(rj) - (1 if use_one_based else 0)
                if not (0 <= ii < order and 0 <= jj < order) or ii == jj:
                    raise ValueError(
                        f"cross_iris[{idx}] indices ({ri}, {rj}) out of valid range for order={order}."
                    )
                w_val = _require_finite_positive(f"cross_iris[{idx}].width_mm", rw)
                if w_val >= cw:
                    raise ValueError(
                        f"cross_iris[{idx}] width ({w_val}) must be < cavity_width_mm ({cw})."
                    )
                normalized_cross.append((ii, jj, w_val))
        object.__setattr__(self, "cross_iris", tuple(normalized_cross))

        raw_neg_pairs = list(self.negative_cross_pairs or ())
        norm_neg_pairs: list[tuple[int, int]] = []
        seen_neg: set[tuple[int, int]] = set()
        for idx, pair_entry in enumerate(raw_neg_pairs):
            if not isinstance(pair_entry, Sequence) or len(pair_entry) != 2:
                raise ValueError(
                    f"negative_cross_pairs[{idx}] must be a (i, j) 2-tuple, got {pair_entry!r}."
                )
            ni, nj = pair_entry
            if not (_is_strict_int(ni) and _is_strict_int(nj)):
                raise ValueError(f"negative_cross_pairs[{idx}] indices must be integers.")
            ii, jj = int(ni), int(nj)
            if not (0 <= ii < order and 0 <= jj < order) or ii == jj:
                raise ValueError(
                    f"negative_cross_pairs[{idx}] indices ({ii}, {jj}) out of valid range [0, {order - 1}]."
                )
            p_sorted = (ii, jj) if ii < jj else (jj, ii)
            if p_sorted not in seen_neg:
                seen_neg.add(p_sorted)
                norm_neg_pairs.append(p_sorted)
        object.__setattr__(self, "negative_cross_pairs", tuple(norm_neg_pairs))

        if self.iris_screw_depths_mm is not None:
            if isinstance(self.iris_screw_depths_mm, (str, bytes)):
                raise ValueError("iris_screw_depths_mm must be a sequence of length == order - 1.")
            iris_scs = tuple(
                _require_finite_nonneg(f"iris_screw_depths_mm[{i}]", v)
                for i, v in enumerate(self.iris_screw_depths_mm)
            )
            if len(iris_scs) != order - 1:
                raise ValueError(
                    f"iris_screw_depths_mm length ({len(iris_scs)}) must equal order - 1 ({order - 1})."
                )
            for i, d_sc in enumerate(iris_scs):
                if d_sc >= ch - 0.25:
                    raise ValueError(
                        f"iris_screw_depths_mm[{i}] ({d_sc}) must be < cavity_height_mm - 0.25 ({ch - 0.25})."
                    )
            object.__setattr__(self, "iris_screw_depths_mm", iris_scs)

        if self.iris_heights_mm is not None:
            if isinstance(self.iris_heights_mm, (str, bytes)):
                raise ValueError("iris_heights_mm must be a sequence of length == order - 1.")
            iris_hs_raw = tuple(
                _require_finite_positive(f"iris_heights_mm[{i}]", v)
                for i, v in enumerate(self.iris_heights_mm)
            )
            if len(iris_hs_raw) != order - 1:
                raise ValueError(
                    f"iris_heights_mm length ({len(iris_hs_raw)}) must equal order - 1 ({order - 1})."
                )
            for i, ih in enumerate(iris_hs_raw):
                if ih > ch + 1e-6:
                    raise ValueError(
                        f"iris_heights_mm[{i}] ({ih}) exceeds cavity_height_mm ({ch:.4f})."
                    )
                if ih < ch - 1e-3:
                    raise ValueError(
                        f"iris_heights_mm[{i}] ({ih:.4f} < {ch:.4f}): partial-height iris upper lintels "
                        f"are retired in V5.1 for 3-axis CNC manufacturability; use iris_screw_depths_mm instead."
                    )
            object.__setattr__(self, "iris_heights_mm", tuple(ch for _ in iris_hs_raw))

        self._validate_iris_thicknesses_and_probes(
            order=order, cw=cw, eff_ch_mode=eff_ch_mode, normalized_cross=normalized_cross
        )

    def _validate_iris_thicknesses_and_probes(
        self,
        *,
        order: int,
        cw: float,
        eff_ch_mode: Literal["iris_septum", "open_channel"],
        normalized_cross: list[tuple[int, int, float]],
    ) -> None:
        has_non_adj_cross = any(abs(i - j) > 1 for i, j, _ in normalized_cross)
        is_box_grid_check = (
            order >= 4
            and (order % 2 == 0)
            and has_non_adj_cross
            and all(abs(i - j) == 2 for i, j, cw_c in normalized_cross if cw_c > 1e-6)
            and all(
                float(self.iris_widths_mm[2 * c + 1]) <= 1e-6
                for c in range(order // 2 - 1)
            )
            if (eff_ch_mode != "open_channel" and len(self.iris_widths_mm) == order - 1)
            else False
        )
        is_cul_de_sac_check = False
        if (
            not is_box_grid_check
            and eff_ch_mode != "open_channel"
            and order >= 4
            and (order % 2 == 0)
            and has_non_adj_cross
            and len(self.iris_widths_mm) == order - 1
        ):
            m_half = order // 2
            c_l, p_t, p_b, c_r = m_half - 2, m_half - 1, m_half, m_half + 1
            if float(self.iris_widths_mm[m_half - 1]) <= 1e-6:
                cds_allowed: set[tuple[int, int]] = {(c_l, p_t), (c_l, p_b), (c_l, c_r), (p_t, c_r), (p_b, c_r)}
                for k_c in range(c_l):
                    cds_allowed.add((k_c, k_c + 1))
                for k_c in range(c_r, order - 1):
                    cds_allowed.add((k_c, k_c + 1))
                active_cds = {
                    (k_c, k_c + 1)
                    for k_c, iw_c in enumerate(self.iris_widths_mm)
                    if float(iw_c) > 1e-6
                } | {
                    (min(int(a), int(b)), max(int(a), int(b)))
                    for a, b, cw_c in normalized_cross
                    if float(cw_c) > 1e-6
                }
                if active_cds <= cds_allowed and (
                    (c_l, p_b) in active_cds or (p_t, c_r) in active_cds
                ):
                    is_cul_de_sac_check = True
        is_ct_check = (
            (not is_box_grid_check)
            and (not is_cul_de_sac_check)
            and eff_ch_mode != "open_channel"
            and len(self.iris_widths_mm) == order - 1
            and resolve_cascaded_triplet_layout(order, self.iris_widths_mm, normalized_cross)
            is not None
        )
        use_folded_check = (
            (not is_box_grid_check)
            and (not is_cul_de_sac_check)
            and (not is_ct_check)
            and has_non_adj_cross
            and order >= 4
        )
        if eff_ch_mode == "open_channel":
            object.__setattr__(self, "iris_thicknesses_mm", None)
        elif self.iris_thicknesses_mm is not None:
            if isinstance(self.iris_thicknesses_mm, (str, bytes)):
                raise ValueError("iris_thicknesses_mm must be a sequence of length == order - 1.")
            iris_ts = tuple(
                _require_finite_positive(f"iris_thicknesses_mm[{i}]", v)
                for i, v in enumerate(self.iris_thicknesses_mm)
            )
            if len(iris_ts) != order - 1:
                raise ValueError(
                    f"iris_thicknesses_mm length ({len(iris_ts)}) must equal order - 1 ({order - 1})."
                )
            if use_folded_check:
                n_x_walls = (order // 2) if (order % 2 == 1) else (order // 2 - 1)
                for c in range(n_x_walls):
                    m_idx = order - 2 - c
                    if abs(iris_ts[c] - iris_ts[m_idx]) > 1e-3:
                        raise ValueError(
                            f"U-folded layout requires mirrored X-column iris thicknesses: "
                            f"iris_thicknesses_mm[{c}] ({iris_ts[c]}) != "
                            f"iris_thicknesses_mm[{m_idx}] ({iris_ts[m_idx]})."
                        )
            object.__setattr__(self, "iris_thicknesses_mm", iris_ts)

        if self.cross_probe_pens_mm is None:
            object.__setattr__(self, "cross_probe_pens_mm", ())
        elif isinstance(self.cross_probe_pens_mm, (str, bytes)):
            raise ValueError("cross_probe_pens_mm must be a sequence of (i, j, pen_mm) tuples.")
        else:
            raw_pens = list(self.cross_probe_pens_mm)
            normalized_pens: list[tuple[int, int, float]] = []
            if raw_pens:
                pen_indices: list[int] = []
                for idx, entry in enumerate(raw_pens):
                    if not isinstance(entry, Sequence) or len(entry) != 3:
                        raise ValueError(
                            f"cross_probe_pens_mm[{idx}] must be a (i, j, pen_mm) 3-tuple, got {entry!r}."
                        )
                    ri, rj, _ = entry
                    if not (_is_strict_int(ri) and _is_strict_int(rj)):
                        raise ValueError(
                            f"cross_probe_pens_mm[{idx}] resonator indices must be integers."
                        )
                    pen_indices.extend([int(ri), int(rj)])
                pen_one_based = (max(pen_indices) == order) and (min(pen_indices) >= 1)
                max_pen = 0.5 * cw - (0.15 if cw < 5.0 else 0.5)
                for idx, (ri, rj, rpen) in enumerate(raw_pens):
                    ii = int(ri) - (1 if pen_one_based else 0)
                    jj = int(rj) - (1 if pen_one_based else 0)
                    if not (0 <= ii < order and 0 <= jj < order) or ii == jj:
                        raise ValueError(
                            f"cross_probe_pens_mm[{idx}] indices ({ri}, {rj}) out of valid range "
                            f"for order={order}."
                        )
                    pen_val = _require_finite_positive(f"cross_probe_pens_mm[{idx}].pen_mm", rpen)
                    if pen_val >= max_pen:
                        raise ValueError(
                            f"cross_probe_pens_mm[{idx}] penetration ({pen_val}) must be < "
                            f"0.5 * cavity_width_mm - 0.5 ({max_pen})."
                        )
                    normalized_pens.append((ii, jj, pen_val))
            object.__setattr__(self, "cross_probe_pens_mm", tuple(normalized_pens))

    def _validate_feedthrough_and_tap(self) -> None:
        ft_preset = _require_literal(
            "feedthrough_preset", self.feedthrough_preset, _VALID_FEEDTHROUGH_PRESETS
        )
        ft_diel_kind = _require_literal(
            "feedthrough_dielectric", self.feedthrough_dielectric, _VALID_FEEDTHROUGH_DIELECTRICS
        )
        tap_conn_style = _require_literal(
            "tap_connection_style", self.tap_connection_style, _VALID_TAP_CONNECTION_STYLES
        )

        ft_er = _require_finite_positive("feedthrough_er", self.feedthrough_er)
        if ft_er < 1.0:
            raise ValueError(f"feedthrough_er ({ft_er}) must be >= 1.0.")
        ft_tand = _require_finite_nonneg("feedthrough_tand", self.feedthrough_tand)
        ft_d_pin = _require_finite_positive(
            "feedthrough_pin_diameter_mm", self.feedthrough_pin_diameter_mm
        )
        ft_pin_in = _require_finite_positive(
            "feedthrough_pin_protrusion_mm", self.feedthrough_pin_protrusion_mm
        )

        if (
            ft_preset in _FEEDTHROUGH_PRESET_SPECS
            and ft_preset != "bead_038"
            and abs(ft_d_pin - 0.38) < 1e-9
            and self.feedthrough_diel_diameter_mm == 2.05
            and self.feedthrough_sleeve_diameter_mm == 2.50
            and abs(ft_er - 4.1) < 1e-9
        ):
            pspec = _FEEDTHROUGH_PRESET_SPECS[ft_preset]
            ft_d_pin = float(pspec["d_pin"])
            ft_d_diel: float | None = float(pspec["d_diel"])
            ft_d_sleeve: float | None = float(pspec["d_sleeve"])
            ft_er = float(pspec["er"])
            ft_tand = float(pspec["tand"])
            if abs(ft_pin_in - 1.8) < 1e-9:
                ft_pin_in = float(pspec["pin_in"])
            ft_diel_kind = str(pspec["dielectric"])
        else:
            if self.feedthrough_diel_diameter_mm is not None:
                ft_d_diel = _require_finite_positive(
                    "feedthrough_diel_diameter_mm", self.feedthrough_diel_diameter_mm
                )
            else:
                ft_d_diel = round(ft_d_pin * math.exp(0.833910 * math.sqrt(ft_er)), 6)

            if self.feedthrough_sleeve_diameter_mm is not None:
                raw_slv = _require_finite_positive(
                    "feedthrough_sleeve_diameter_mm", self.feedthrough_sleeve_diameter_mm
                )
                if abs(raw_slv - 2.50) < 1e-9 and raw_slv < ft_d_diel:
                    ft_d_sleeve = (
                        ft_d_diel if ft_diel_kind == "ptfe" else round(ft_d_diel + 0.45, 6)
                    )
                elif raw_slv < ft_d_diel - 1e-6:
                    raise ValueError(
                        f"feedthrough_sleeve_diameter_mm ({raw_slv}) must be >= "
                        f"feedthrough_diel_diameter_mm ({ft_d_diel})."
                    )
                else:
                    ft_d_sleeve = max(ft_d_diel, raw_slv)
            else:
                ft_d_sleeve = (
                    ft_d_diel if ft_diel_kind == "ptfe" else round(ft_d_diel + 0.45, 6)
                )

        if ft_d_diel <= ft_d_pin + 0.08:
            raise ValueError(
                f"feedthrough_diel_diameter_mm ({ft_d_diel}) must be > "
                f"feedthrough_pin_diameter_mm + 0.08 ({ft_d_pin + 0.08})."
            )

        arm_w = _require_finite_positive("tap_arm_width_mm", self.tap_arm_width_mm)
        arm_t = _require_finite_positive("tap_arm_thickness_mm", self.tap_arm_thickness_mm)
        wall_gap = _require_finite_positive("tap_wall_clearance_mm", self.tap_wall_clearance_mm)
        if wall_gap < 0.12 or wall_gap > 10.0:
            raise ValueError(
                f"tap_wall_clearance_mm ({wall_gap}) must be within [0.12, 10.0] mm."
            )

        object.__setattr__(self, "feedthrough_preset", ft_preset)
        object.__setattr__(self, "feedthrough_dielectric", ft_diel_kind)
        object.__setattr__(self, "feedthrough_er", ft_er)
        object.__setattr__(self, "feedthrough_tand", ft_tand)
        object.__setattr__(self, "feedthrough_pin_diameter_mm", ft_d_pin)
        object.__setattr__(self, "feedthrough_diel_diameter_mm", ft_d_diel)
        object.__setattr__(self, "feedthrough_sleeve_diameter_mm", ft_d_sleeve)
        object.__setattr__(self, "feedthrough_pin_protrusion_mm", ft_pin_in)
        object.__setattr__(self, "tap_connection_style", tap_conn_style)
        object.__setattr__(self, "tap_arm_width_mm", arm_w)
        object.__setattr__(self, "tap_arm_thickness_mm", arm_t)
        object.__setattr__(self, "tap_wall_clearance_mm", wall_gap)

        # Phase 1 top-end ceramic ring validation via single-source resolver
        top_diel_on = bool(self.top_diel_enabled)
        object.__setattr__(self, "top_diel_enabled", top_diel_on)
        if top_diel_on:
            from bridge_em.coax_dielectric import resolve_coax_top_dielectric

            resolved_td = resolve_coax_top_dielectric(
                self,
                tuning_screw_diameters_mm=resolve_tuning_screw_diameters(self),
            )
            object.__setattr__(self, "top_diel_preset", resolved_td.preset)
            object.__setattr__(self, "top_diel_er", resolved_td.er)
            object.__setattr__(self, "top_diel_tan_d", resolved_td.tan_d)
            object.__setattr__(self, "top_diel_od_mm", resolved_td.od_mm)
            object.__setattr__(self, "top_diel_id_mm", resolved_td.id_mm)
            object.__setattr__(self, "top_diel_thickness_mm", resolved_td.thickness_mm)


@dataclass(frozen=True)
class Microstrip3DParams:
    """Parametric 3D specification for planar microstrip bandpass/lowpass filters (8 topologies)."""

    order: int
    style: Literal[
        "coupled_line",
        "hairpin",
        "open_loop",
        "interdigital",
        "stub_lc",
        "stepped_lpf",
        "radial_stub",
        "spiral_lc",
    ] = "coupled_line"
    substrate_preset: str = "custom"
    substrate_er: float = 10.2
    substrate_tan_d: float = 0.0027
    substrate_height_mm: float = 1.27
    copper_thickness_mm: float = 0.035
    roughness_rq_um: float = 0.60
    z0_ohm: float = 50.0
    strip_widths_mm: tuple[float, ...] = ()
    strip_lengths_mm: tuple[float, ...] = ()
    gaps_mm: tuple[float, ...] = ()
    feed_width_mm: float = 1.18
    feed_length_mm: float = 6.0
    margin_mm: float = 5.0
    miter_cut_mm: float = 0.0
    tap_offset_mm: float | None = None
    tap_offset_in_mm: float | None = None
    tap_offset_out_mm: float | None = None
    feed_mode: Literal["tapped", "coupled"] = "coupled"
    io_coupled_gap_mm: float | None = None
    io_coupled_gap_out_mm: float | None = None
    ground_via_diameter_mm: float = 0.30
    open_loop_side_mm: float | None = None
    open_loop_gap_mm: float = 0.40
    cross_coupling_gap_mm: float | None = None
    cross_coupling_electric: bool = True
    cross_coupling_gaps: tuple[tuple[int, int, float, bool], ...] = ()
    shield_enabled: bool = False
    shield_air_height_mm: float = 3.0
    shield_wall_thickness_mm: float = 1.5
    radial_angle_deg: float = 60.0
    radial_butterfly: bool = True
    spiral_shape: Literal["t_stub", "square", "octagonal"] = "t_stub"
    stages: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        order = _require_order(self.order)
        object.__setattr__(self, "order", order)

        valid_styles = (
            "coupled_line",
            "hairpin",
            "open_loop",
            "interdigital",
            "stub_lc",
            "stepped_lpf",
            "radial_stub",
            "spiral_lc",
        )
        if self.style not in valid_styles:
            raise ValueError(f"style must be one of {valid_styles}, got {self.style!r}.")

        er = _require_finite_positive("substrate_er", self.substrate_er)
        if er < 1.0:
            raise ValueError(f"substrate_er must be >= 1.0, got {er}.")
        sub_h = _require_finite_positive("substrate_height_mm", self.substrate_height_mm)
        cu_t = _require_finite_positive("copper_thickness_mm", self.copper_thickness_mm)
        feed_w = _require_finite_positive("feed_width_mm", self.feed_width_mm)
        feed_l = _require_finite_positive("feed_length_mm", self.feed_length_mm)
        margin = _require_finite_positive("margin_mm", self.margin_mm)

        object.__setattr__(self, "substrate_er", er)
        object.__setattr__(self, "substrate_height_mm", sub_h)
        object.__setattr__(self, "copper_thickness_mm", cu_t)
        object.__setattr__(self, "feed_width_mm", feed_w)
        object.__setattr__(self, "feed_length_mm", feed_l)
        object.__setattr__(self, "margin_mm", margin)

        if self.strip_widths_mm is None or isinstance(self.strip_widths_mm, (str, bytes)):
            raise ValueError("strip_widths_mm must be a sequence of length >= order.")
        if self.strip_lengths_mm is None or isinstance(self.strip_lengths_mm, (str, bytes)):
            raise ValueError("strip_lengths_mm must be a sequence of length >= order.")
        if self.gaps_mm is None or isinstance(self.gaps_mm, (str, bytes)):
            raise ValueError("gaps_mm must be a sequence.")

        widths = tuple(
            _require_finite_positive(f"strip_widths_mm[{i}]", v)
            for i, v in enumerate(self.strip_widths_mm)
        )
        lengths = tuple(
            _require_finite_positive(f"strip_lengths_mm[{i}]", v)
            for i, v in enumerate(self.strip_lengths_mm)
        )
        gaps = tuple(
            _require_finite_positive(f"gaps_mm[{i}]", v)
            for i, v in enumerate(self.gaps_mm)
        )

        min_strips = order - 1 if (self.style == "coupled_line" and self.feed_mode == "tapped") else order
        if len(widths) < min_strips:
            raise ValueError(f"strip_widths_mm length ({len(widths)}) must be >= {min_strips}.")
        if len(lengths) < min_strips:
            raise ValueError(f"strip_lengths_mm length ({len(lengths)}) must be >= {min_strips}.")
        if len(widths) != len(lengths):
            raise ValueError(
                f"strip_widths_mm length ({len(widths)}) must match strip_lengths_mm length ({len(lengths)})."
            )
        if self.style not in ("stepped_lpf", "radial_stub", "spiral_lc") and len(gaps) < order - 1:
            raise ValueError(f"gaps_mm length ({len(gaps)}) must be >= order - 1 ({order - 1}).")

        object.__setattr__(self, "strip_widths_mm", widths)
        object.__setattr__(self, "strip_lengths_mm", lengths)
        object.__setattr__(self, "gaps_mm", gaps)
        if self.io_coupled_gap_mm is not None:
            object.__setattr__(
                self,
                "io_coupled_gap_mm",
                _require_finite_positive("io_coupled_gap_mm", self.io_coupled_gap_mm),
            )
        if self.io_coupled_gap_out_mm is not None:
            object.__setattr__(
                self,
                "io_coupled_gap_out_mm",
                _require_finite_positive("io_coupled_gap_out_mm", self.io_coupled_gap_out_mm),
            )
        if self.stages:
            object.__setattr__(self, "stages", tuple(dict(s) for s in self.stages))


# ---------------------------------------------------------------------------
# Builder 1: Full-Fidelity Coaxial Combline Cavity Filter (Inline & U-Folded)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CoaxialPalette:
    housing_material: str
    housing_color: str
    iris_color: str
    lid_material: str
    lid_color: str
    resonator_material: str
    resonator_color: str
    screw_material: str = "silver_plated_brass"
    screw_color: str = "#e2e8f0"


def _resolve_screw_palette(screw_key: ScrewMaterial) -> tuple[str, str]:
    if screw_key == "brass":
        return ("machined_brass_c360", "#eab308")
    if screw_key == "copper":
        return ("ofhc_copper", "#e2835e")
    if screw_key == "stainless_steel":
        return ("stainless_steel_304", "#94a3b8")
    if screw_key == "invar_silver":
        return ("invar36_silver_plated", "#cbd5e1")
    return ("silver_plated_brass", "#e2e8f0")


def _resolve_coaxial_palette(
    material_key: HousingMaterial,
    resonator_key: HousingMaterial | None = None,
    screw_key: ScrewMaterial = "silver",
) -> _CoaxialPalette:
    def _base(k: HousingMaterial) -> _CoaxialPalette:
        if k == "copper":
            return _CoaxialPalette(
                housing_material="ofhc_copper",
                housing_color="#c96f4b",
                iris_color="#d97757",
                lid_material="ofhc_copper",
                lid_color="#e2835e",
                resonator_material="ofhc_copper",
                resonator_color="#e8956f",
            )
        if k == "aluminum":
            return _CoaxialPalette(
                housing_material="cnc_aluminum_6061",
                housing_color="#94a3b8",
                iris_color="#aeb9c7",
                lid_material="cnc_aluminum_6061",
                lid_color="#cbd5e1",
                resonator_material="cnc_aluminum_6061",
                resonator_color="#cbd5e1",
            )
        if k == "brass":
            return _CoaxialPalette(
                housing_material="machined_brass_c360",
                housing_color="#b8860b",
                iris_color="#ca8a04",
                lid_material="machined_brass_c360",
                lid_color="#eab308",
                resonator_material="machined_brass_c360",
                resonator_color="#eab308",
            )
        if k == "gold":
            return _CoaxialPalette(
                housing_material="gold_plated_brass",
                housing_color="#d4a017",
                iris_color="#eab308",
                lid_material="gold_plated_brass",
                lid_color="#facc15",
                resonator_material="gold_plated_brass",
                resonator_color="#fde047",
            )
        # Default "silver"
        return _CoaxialPalette(
            housing_material="silver_plated_aluminum",
            housing_color="#94a3b8",
            iris_color="#cbd5e1",
            lid_material="silver_plated_aluminum",
            lid_color="#cbd5e1",
            resonator_material="silver_plated_brass",
            resonator_color="#e2e8f0",
        )

    hp = _base(material_key)
    rp = hp if (resonator_key is None or resonator_key == material_key) else _base(resonator_key)
    sc_mat, sc_col = _resolve_screw_palette(screw_key)
    return _CoaxialPalette(
        housing_material=hp.housing_material,
        housing_color=hp.housing_color,
        iris_color=hp.iris_color,
        lid_material=hp.lid_material,
        lid_color=hp.lid_color,
        resonator_material=rp.resonator_material,
        resonator_color=rp.resonator_color,
        screw_material=sc_mat,
        screw_color=sc_col,
    )


def _effective_hollow_bore_depth(rl: float, hollow_bore_depth_mm: float | None) -> float:
    """Compute open top bore depth for a hollow resonator post of length ``rl``."""
    if hollow_bore_depth_mm is not None:
        return float(hollow_bore_depth_mm)
    raw = max(1.0, min(rl - 1.5, 0.6 * rl))
    return min(raw, max(0.3, rl - 0.8))


def _resolve_hollow_bore_depth(params: CoaxialCavity3DParams) -> float | None:
    if params.hollow_bore_depth_mm is not None:
        return round(float(params.hollow_bore_depth_mm), 6)
    if params.post_style == "hollow_post":
        return round(_effective_hollow_bore_depth(min(params.rod_lengths_mm), None), 6)
    return None


def _resolve_top_hat_diameter(params: CoaxialCavity3DParams) -> float | None:
    cw = params.cavity_width_mm
    rod_d = params.rod_diameter_mm
    is_circ_bore_sq_post = (
        params.cross_section == "circular" and params.post_cross_section == "square"
    )
    rad_clr = 0.20 if cw < 5.0 else 0.5
    rad_hi = 0.22 if cw < 5.0 else 0.52
    max_clear = (cw - rad_clr) / math.sqrt(2.0) if is_circ_bore_sq_post else (cw - rad_clr)
    hi_hat = (cw - rad_hi) / math.sqrt(2.0) if is_circ_bore_sq_post else (cw - rad_hi)
    hi_bound = max(0.5 * (rod_d + max_clear), hi_hat)
    lo_bound = min(rod_d + (0.10 if cw < 5.0 else 0.25), hi_bound)
    if params.post_style == "top_hat_disk":
        raw = (
            params.top_hat_diameter_mm
            if params.top_hat_diameter_mm is not None
            else min(cw * 0.72, rod_d * 1.65)
        )
        return round(_clamp(raw, lo_bound, hi_bound), 6)
    if params.post_style == "stepped_sir":
        raw = (
            params.top_hat_diameter_mm
            if params.top_hat_diameter_mm is not None
            else min(cw * 0.70, rod_d * 1.48)
        )
        return round(_clamp(raw, lo_bound, hi_bound), 6)
    if params.post_style == "t_shaped_sir":
        max_clear_t = (
            math.sqrt(max(0.04, (cw - rad_clr) ** 2 - rod_d**2))
            if params.cross_section == "circular"
            else (cw - rad_clr)
        )
        hi_hat_t = (
            math.sqrt(max(0.04, (cw - rad_hi) ** 2 - rod_d**2))
            if params.cross_section == "circular"
            else (cw - rad_hi)
        )
        hi_t = max(0.5 * (rod_d + max_clear_t), hi_hat_t)
        lo_t = min(rod_d + (0.10 if cw < 5.0 else 0.25), hi_t)
        raw = (
            params.top_hat_diameter_mm
            if params.top_hat_diameter_mm is not None
            else min(cw * 0.70, rod_d * 1.48)
        )
        return round(_clamp(raw, lo_t, hi_t), 6)
    return params.top_hat_diameter_mm


def _resolve_hollow_bore_diameter(params: CoaxialCavity3DParams) -> float | None:
    rod_d = params.rod_diameter_mm
    if params.post_style == "hollow_post":
        max_screw_d = max(resolve_tuning_screw_diameters(params))
        raw = (
            params.hollow_bore_diameter_mm
            if params.hollow_bore_diameter_mm is not None
            else min(rod_d - 0.6, max(rod_d * 0.62, max_screw_d + 0.7))
        )
        return round(_clamp(raw, 0.35, rod_d - 0.42), 6)
    if params.hollow_bore_diameter_mm is not None:
        return round(_clamp(params.hollow_bore_diameter_mm, 0.2, max(0.2, rod_d - 0.45)), 6)
    return None


def _resolve_top_hat_thickness(params: CoaxialCavity3DParams, rod_len: float) -> float:
    raw = params.top_hat_thickness_mm if params.top_hat_thickness_mm > 0.0 else 1.5
    min_t = 0.12 if rod_len < 2.5 else 0.5
    return round(_clamp(raw, min_t, max(min_t, rod_len * 0.48)), 6)


def _resolve_sir_upper_height(params: CoaxialCavity3DParams, rod_len: float) -> float:
    raw = params.top_hat_thickness_mm if params.top_hat_thickness_mm > 0.0 else 0.42 * rod_len
    min_h = 0.12 if rod_len < 2.5 else 0.5
    stem_min = 0.15 if rod_len < 2.5 else 0.8
    return round(_clamp(raw, min_h, max(min_h, rod_len - stem_min)), 6)


def _post_radius_at_z(
    params: CoaxialCavity3DParams,
    rod_len: float,
    z: float,
    axis: AxisName = "x",
) -> float:
    r_rod = 0.5 * params.rod_diameter_mm
    if params.post_style == "top_hat_disk":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.65)
        hat_t = _resolve_top_hat_thickness(params, rod_len)
        if z >= rod_len - hat_t - 0.15:
            return 0.5 * d_hat
    elif params.post_style == "stepped_sir":
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        h_open = _resolve_sir_upper_height(params, rod_len)
        if z >= (rod_len - h_open) - 0.15:
            return 0.5 * d_hat
    elif params.post_style == "t_shaped_sir":
        if axis == "x":
            return r_rod
        d_hat = _resolve_top_hat_diameter(params) or (params.rod_diameter_mm * 1.48)
        h_open = _resolve_sir_upper_height(params, rod_len)
        if z >= (rod_len - h_open) - 0.15:
            return 0.5 * d_hat
    return r_rod


def _post_max_radius(params: CoaxialCavity3DParams, axis: AxisName = "x") -> float:
    r_rod = 0.5 * params.rod_diameter_mm
    if params.post_style == "t_shaped_sir" and axis == "x":
        return r_rod
    if params.post_style in ("top_hat_disk", "stepped_sir", "t_shaped_sir"):
        d_hat = _resolve_top_hat_diameter(params)
        if d_hat is not None:
            return max(r_rod, 0.5 * d_hat)
    return r_rod


def resolve_iris_thicknesses(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Return length ``order - 1`` tuple of inter-cavity septum thicknesses in mm."""
    n_irises = max(0, int(params.order) - 1)
    if params.channel_mode == "open_channel":
        return (0.0,) * n_irises
    if params.iris_thicknesses_mm is not None:
        return tuple(float(v) for v in params.iris_thicknesses_mm)
    return (float(params.iris_thickness_mm),) * n_irises


def resolve_iris_heights(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Return full cavity height for all main irises (3-axis CNC full-height slot, no upper lintel)."""
    n_irises = max(0, int(params.order) - 1)
    return (float(params.cavity_height_mm),) * n_irises


def resolve_iris_screw_depths(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Resolve per-iris top-lid coupling screw depths (mm), falling back to global scalar."""
    n_irises = max(0, int(params.order) - 1)
    if params.channel_mode == "open_channel":
        return (0.0,) * n_irises
    if params.iris_screw_depths_mm is not None:
        return tuple(float(v) for v in params.iris_screw_depths_mm)
    return (float(params.iris_coupling_screw_depth_mm),) * n_irises


def resolve_tuning_screw_diameters(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Resolve per-cavity resonator tuning screw diameters (mm), falling back to unified scalar."""
    n = int(params.order)
    if params.tuning_screw_diameters_mm is not None:
        return tuple(float(v) for v in params.tuning_screw_diameters_mm)
    return (float(params.tuning_screw_diameter_mm),) * n


def resolve_iris_screw_diameters(params: CoaxialCavity3DParams) -> tuple[float, ...]:
    """Resolve per-window coupling screw diameters (mm): per-iris -> iris default -> unified tuning default."""
    n_irises = max(0, int(params.order) - 1)
    if params.iris_screw_diameters_mm is not None:
        return tuple(float(v) for v in params.iris_screw_diameters_mm)
    base_d = (
        float(params.iris_screw_diameter_mm)
        if params.iris_screw_diameter_mm is not None
        else float(params.tuning_screw_diameter_mm)
    )
    return (base_d,) * n_irises


def resolve_cross_probe_pen(
    params: CoaxialCavity3DParams,
    ci: int,
    cj: int,
    r_post_max: float | None = None,
) -> float:
    """Resolve capacitive cross-coupling probe single-side penetration depth (mm).

    Strictly reads ``params.cross_probe_pens_mm`` (0-based normalized) and NEVER reinterprets
    ``cross_iris`` window widths as probe penetration, while strictly guaranteeing non-collision
    against Y-flared resonator heads (including ``t_shaped_sir``, ``stepped_sir``, and ``top_hat_disk``),
    even when the wall-to-head air clearance is narrower than the nominal minimum penetration.
    """
    w = float(params.cavity_width_mm)
    is_mmw = w < 5.0 or float(params.cavity_height_mm) < 5.0
    r_eff = (
        float(r_post_max)
        if r_post_max is not None
        else _post_max_radius(params, axis="y")
    )
    avail_clr = max(0.0, 0.5 * w - r_eff)
    min_pen = 0.15 if is_mmw else 0.30
    post_clr = 0.20 if is_mmw else 0.60
    preferred_cap = avail_clr - post_clr
    # Continuous, monotonic, strictly non-colliding cap:
    # - For avail_clr <= 0.02: 0.0 (flush with mid-wall)
    # - For avail_clr > 0.02: guaranteed in [0.01, avail_clr - 0.01], preserving full post_clr when roomy
    max_safe_pen = (
        0.0
        if avail_clr <= 0.02
        else max(preferred_cap, min(min_pen, 0.5 * avail_clr))
    )
    eff_min_pen = min_pen if preferred_cap >= min_pen else min(0.05, max_safe_pen)
    for a, b, pen in reversed(params.cross_probe_pens_mm):
        if (a == ci and b == cj) or (a == cj and b == ci):
            return _clamp(float(pen), eff_min_pen, max_safe_pen)
    raw_default = min(3.5, max(0.0, avail_clr - (0.25 if is_mmw else 0.8)), 0.28 * w)
    return _clamp(max(0.25 if is_mmw else 1.2, raw_default), eff_min_pen, max_safe_pen)


def resolve_feedthrough_dims(params: CoaxialCavity3DParams) -> dict[str, float | str]:
    """Resolve exact 50-ohm coaxial glass-bead / PTFE feedthrough geometry & RF metrics.

    Preserves the exact ``(r_pin, r_diel)`` ratio without ever shrinking ``r_diel`` independently.
    """
    preset = str(params.feedthrough_preset)
    diel_kind = str(params.feedthrough_dielectric)
    er = float(params.feedthrough_er)
    tand = float(params.feedthrough_tand)
    d_pin = float(params.feedthrough_pin_diameter_mm)
    d_diel = (
        float(params.feedthrough_diel_diameter_mm)
        if params.feedthrough_diel_diameter_mm is not None
        else d_pin * math.exp(0.833910 * math.sqrt(er))
    )
    if params.feedthrough_sleeve_diameter_mm is not None:
        d_sleeve = max(d_diel, float(params.feedthrough_sleeve_diameter_mm))
    else:
        d_sleeve = d_diel if diel_kind == "ptfe" else (d_diel + 0.45)
    pin_in_mm = float(params.feedthrough_pin_protrusion_mm)

    r_pin = 0.5 * d_pin
    r_diel = 0.5 * d_diel
    r_sleeve = 0.5 * d_sleeve
    z0_ohm = (59.9584916 / math.sqrt(max(1.0, er))) * math.log(max(1.01, d_diel / d_pin))
    # Coaxial TE11 cutoff: fc = c / (pi * sqrt(er) * (r_pin + r_diel))
    te11_ghz = 299.792458 / (math.pi * math.sqrt(max(1.0, er)) * max(1e-6, r_pin + r_diel))

    preset_spec = _FEEDTHROUGH_PRESET_SPECS.get(preset)
    if preset_spec is not None and "bead_len" in preset_spec:
        rec_wall_mm = float(preset_spec["bead_len"])
    else:
        rec_wall_mm = round(_clamp(max(1.2, 0.85 * d_sleeve), 1.2, 5.0), 2)

    return {
        "r_pin": round(r_pin, 6),
        "r_diel": round(r_diel, 6),
        "r_sleeve": round(r_sleeve, 6),
        "d_pin": round(d_pin, 6),
        "d_diel": round(d_diel, 6),
        "d_sleeve": round(d_sleeve, 6),
        "er": round(er, 6),
        "tand": round(tand, 8),
        "pin_in_mm": round(pin_in_mm, 6),
        "recommended_wall_mm": round(rec_wall_mm, 4),
        "z0_ohm": round(z0_ohm, 4),
        "te11_ghz": round(te11_ghz, 4),
        "dielectric_kind": diel_kind,
        "preset": preset,
    }


def recommend_housing_wall_thicknesses(
    *,
    cavity_width_mm: float,
    feedthrough_preset: str = "bead_038",
    feedthrough_sleeve_diameter_mm: float | None = None,
    split_plane: Literal["ZX", "XY"] = "ZX",
    tuning_screw_diameter_mm: float | None = None,
    has_active_tuning_screws: bool = True,
) -> dict[str, float]:
    """Recommend realistic per-face RF filter wall thicknesses by frequency/cavity scale & feedthrough insulator.

    Engineering rules:
    - Smooth non-screw ZX side cover (or screwless XY lid): 1.0 - 1.5 mm (1.2 mm high/mid-freq, 1.5 mm low-freq).
    - Screw-bearing XY top lid with active tuning screws: at least max(cover_t, 1.5 * screw_d) so DFM-SCREW-04 passes.
    - Resonator-bearing wall (wall_thickness_mm): ~2.0 mm at high freq (fixture-supported), scaling to 3.5-4.0 mm
      at low freq where large cavity volume requires mechanical rigidity.
    - Non-port lateral side wall (side_wall_thickness_mm): compact 1.5 mm at mmWave, scaling with cavity size.
    - Port feedthrough wall (port_wall_thickness_mm): matched to the glass-bead / PTFE insulator length.
    """
    cw = max(0.8, float(cavity_width_mm))
    if cw < 5.0:
        res_wall = 2.0
        cover_t = 1.2
        side_wall = 1.5
    elif cw < 15.0:
        res_wall = 2.5
        cover_t = 1.2
        side_wall = 2.0
    elif cw < 24.0:
        res_wall = 3.5
        cover_t = 1.5
        side_wall = 3.0
    else:
        res_wall = 4.0
        cover_t = 1.5
        side_wall = 4.0

    if (
        split_plane == "XY"
        and has_active_tuning_screws
        and tuning_screw_diameter_mm is not None
        and float(tuning_screw_diameter_mm) > 0.0
    ):
        cover_t = max(cover_t, round(1.5 * float(tuning_screw_diameter_mm), 2))
    if (
        has_active_tuning_screws
        and tuning_screw_diameter_mm is not None
        and float(tuning_screw_diameter_mm) > 0.0
    ):
        res_wall = max(res_wall, round(1.5 * float(tuning_screw_diameter_mm), 2))

    preset_spec = _FEEDTHROUGH_PRESET_SPECS.get(str(feedthrough_preset))
    if preset_spec is not None and "bead_len" in preset_spec:
        port_wall = float(preset_spec["bead_len"])
    else:
        d_sl = float(feedthrough_sleeve_diameter_mm) if feedthrough_sleeve_diameter_mm is not None else 2.5
        port_wall = round(_clamp(max(1.2, 0.85 * d_sl), 1.2, 5.0), 2)

    return {
        "wall_thickness_mm": round(res_wall, 4),
        "cover_thickness_mm": round(cover_t, 4),
        "side_wall_thickness_mm": round(side_wall, 4),
        "port_wall_thickness_mm": round(port_wall, 4),
    }


def is_box_grid_coax_params(params: CoaxialCavity3DParams) -> bool:
    """Return True when coaxial parameters represent a 2x(N/2) planar Box / Extended Box grid.

    Box-grid identification (0-based resonator indices):
      * Even order N >= 4, iris_septum mode.
      * At least one even-to-odd sequential link (1-2, 3-4, ... -> 0-based (1,2), (3,4), ...)
        is closed (iris_widths_mm[2*c + 1] <= 1e-6).
      * Every active coupling in iris_widths_mm and cross_iris belongs to the orthogonal 2x(N/2)
        grid: vertical rungs (2c, 2c+1) and horizontal rails (2c, 2c+2) / (2c+1, 2c+3).
    """
    n = int(params.order)
    if n < 4 or n % 2 != 0 or str(params.channel_mode) == "open_channel":
        return False
    n_cols = n // 2
    has_closed_even_odd = any(
        float(params.iris_widths_mm[2 * c + 1]) <= 1e-6 for c in range(n_cols - 1)
    )
    if not has_closed_even_odd:
        return False
    allowed: set[tuple[int, int]] = set()
    for c in range(n_cols):
        top = 2 * c
        bot = 2 * c + 1
        allowed.add((top, bot))
        if c + 1 < n_cols:
            allowed.add((top, top + 2))
            allowed.add((bot, bot + 2))
    has_rail = False
    for k, iw in enumerate(params.iris_widths_mm):
        if float(iw) > 1e-6 and (k, k + 1) not in allowed:
            return False
    for ci, cj, cw in params.cross_iris:
        if float(cw) <= 1e-6:
            continue
        a, b = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
        if (a, b) not in allowed:
            return False
        if b - a == 2:
            has_rail = True
    return has_rail


def is_cul_de_sac_coax_params(params: CoaxialCavity3DParams) -> bool:
    """Return True when ``params`` describes an even-order >= 4 staggered 3-row Cul-de-Sac cavity cluster.

    Staggered 3-row layout (0-based, m = N // 2, c_L = m - 2, p_T = m - 1, p_B = m, c_R = m + 1):
      * Center row (Y = 0): [0 .. c_L, c_R .. N-1] (N-2 columns; c_L at -0.5*(W+t), c_R at +0.5*(W+t))
      * Top pocket (+Y): p_T centered at X = 0, Y = +(W + t) (shares +Y wall with c_L and c_R)
      * Bot pocket (-Y): p_B centered at X = 0, Y = -(W + t) (shares -Y wall with c_L and c_R)
    Every active coupling in Cul-de-Sac N=4/6 is a clean orthogonal shared wall with zero diagonal crossings.
    """
    n = int(params.order)
    if n < 4 or (n % 2 != 0) or str(params.channel_mode) == "open_channel":
        return False
    if is_box_grid_coax_params(params):
        return False
    if len(params.iris_widths_mm) != n - 1:
        return False
    m = n // 2
    c_l, p_t, p_b, c_r = m - 2, m - 1, m, m + 1
    if float(params.iris_widths_mm[m - 1]) > 1e-6:
        return False
    allowed: set[tuple[int, int]] = {(c_l, p_t), (c_l, p_b), (c_l, c_r), (p_t, c_r), (p_b, c_r)}
    for k in range(c_l):
        allowed.add((k, k + 1))
    for k in range(c_r, n - 1):
        allowed.add((k, k + 1))
    active: set[tuple[int, int]] = set()
    for k, iw in enumerate(params.iris_widths_mm):
        if float(iw) > 1e-6:
            if (k, k + 1) not in allowed:
                return False
            active.add((k, k + 1))
    for ci, cj, cw in params.cross_iris:
        if float(cw) <= 1e-6:
            continue
        a, b = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
        if (a, b) not in allowed:
            return False
        active.add((a, b))
    return (c_l, p_b) in active or (p_t, c_r) in active


def resolve_cascaded_triplet_layout(
    order: int,
    iris_widths_mm: Sequence[float],
    cross_iris: Sequence[tuple[int, int, float]],
) -> tuple[list[int], list[tuple[int, int]]] | None:
    """Resolve centered-spine Cascaded Triplet (A2-Stepped S-CT) layout for skip-2 triplets.

    Returns ``(base_order, apex_entries)`` where:
      * ``base_order`` lists the 0-based resonator indices along the centered main spine (Y = 0.0),
        always starting with Port 1 (0) and ending with Port 2 (order - 1).
      * ``apex_entries`` lists ``(apex_res_idx, left_base_col)`` for every triplet middle resonator.
        The k-th apex (0-based k = 0, 1, ...) is placed at ``Y = (-1)^k * (W + t)`` (+Y for k=0,2,...,
        -Y for k=1,3,...), centered over the shared vertical X-septum between
        ``base_order[left_base_col]`` and ``base_order[left_base_col + 1]``.

    Handles arbitrary orders >= 3 (e.g. N=3/4 single CT, N=5 vertex-sharing 180-deg S-CT,
    N=6/7/8/9 disjoint or vertex-sharing cascaded triplets) with zero overlapping cavities and
    direct shared walls for every main and cross-coupling pair.
    """
    n = int(order)
    if n < 3 or len(iris_widths_mm) != n - 1:
        return None
    cross_pairs: list[tuple[int, int]] = []
    for ci, cj, cw in cross_iris:
        if float(cw) <= 1e-6:
            continue
        a, b = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
        if b - a != 2:
            return None
        cross_pairs.append((a, b))
    if not cross_pairs:
        return None
    apex_list = sorted({a + 1 for a, _ in cross_pairs})
    for m in apex_list:
        if not (1 <= m <= n - 2):
            return None
        if float(iris_widths_mm[m - 1]) <= 1e-6 or float(iris_widths_mm[m]) <= 1e-6:
            return None
    for k in range(len(apex_list) - 1):
        if apex_list[k + 1] - apex_list[k] < 2:
            return None
    apex_set = set(apex_list)
    base_order = [i for i in range(n) if i not in apex_set]
    col_of = {res_i: col for col, res_i in enumerate(base_order)}
    apex_entries: list[tuple[int, int]] = []
    for m in apex_list:
        if (m - 1) not in col_of or (m + 1) not in col_of:
            return None
        c_left = col_of[m - 1]
        if col_of[m + 1] != c_left + 1:
            return None
        apex_entries.append((m, c_left))
    return base_order, apex_entries


def resolve_cascaded_triplet_centers_xy(
    order: int,
    cavity_width_mm: float,
    iris_thickness_mm: float,
    iris_widths_mm: Sequence[float],
    cross_iris: Sequence[tuple[int, int, float]],
) -> tuple[list[int], list[tuple[int, int, int]], list[tuple[float, float]]] | None:
    """Resolve centered-spine (Y = 0) and alternating-apex (+/- (W + t)) XY cavity centers for CT.

    Returns ``(base_order, signed_apex_entries, centers_xy)`` where each entry of
    ``signed_apex_entries`` is ``(apex_res_idx, left_base_col, sign_y)`` with ``sign_y = (-1)**k``.
    """
    res = resolve_cascaded_triplet_layout(order, iris_widths_mm, cross_iris)
    if res is None:
        return None
    base_order, apex_entries = res
    n = int(order)
    n_base = len(base_order)
    w = float(cavity_width_mm)
    t_sep = float(iris_thickness_mm)
    inner_len_x = n_base * w + (n_base - 1) * t_sep
    x_min_in = -0.5 * inner_len_x

    centers_xy: list[tuple[float, float]] = [(0.0, 0.0)] * n
    col_cx: list[float] = []
    for col_idx, res_i in enumerate(base_order):
        cx_c = x_min_in + 0.5 * w + col_idx * (w + t_sep)
        col_cx.append(cx_c)
        centers_xy[res_i] = (cx_c, 0.0)

    signed_apex_entries: list[tuple[int, int, int]] = []
    for k_idx, (apex_res, c_left) in enumerate(apex_entries):
        sign_y = 1 if (k_idx % 2 == 0) else -1
        cx_a = 0.5 * (col_cx[c_left] + col_cx[c_left + 1])
        cy_a = float(sign_y) * (w + t_sep)
        centers_xy[apex_res] = (cx_a, cy_a)
        signed_apex_entries.append((apex_res, c_left, sign_y))

    return base_order, signed_apex_entries, centers_xy


def is_cascaded_triplet_coax_params(params: CoaxialCavity3DParams) -> bool:
    """Return True when ``params`` represents a centered-spine Cascaded Triplet (A2-Stepped S-CT) filter."""
    if str(params.channel_mode) == "open_channel":
        return False
    if is_box_grid_coax_params(params) or is_cul_de_sac_coax_params(params):
        return False
    return (
        resolve_cascaded_triplet_layout(
            int(params.order), params.iris_widths_mm, params.cross_iris
        )
        is not None
    )


def _resolve_inverted_posts(params: CoaxialCavity3DParams) -> set[int]:
    """Resolve 0-based resonator indices hung inverted from top lid.

    - ``interdigital_inline``: alternating even-positioned (1-based R2, R4, R6, ...) posts hang
      inverted from the top lid, while odd-positioned (1-based R1, R3, R5, ...) posts stand upright.
    - ``reversed_post``: selectively invert one resonator per negative cross-coupled pair for sign reversal.
    """
    if params.cross_coupling_style == "interdigital_inline":
        return {i for i in range(params.order) if i % 2 == 1}
    if params.cross_coupling_style != "reversed_post":
        return set()
    port_resonators = {0, params.order - 1}
    neg_set = set(params.negative_cross_pairs)
    use_box = is_box_grid_coax_params(params)
    use_cds = is_cul_de_sac_coax_params(params)
    use_ct = is_cascaded_triplet_coax_params(params)
    inverted: set[int] = set()
    for ii, jj, _ in params.cross_iris:
        ci, cj = (ii, jj) if ii < jj else (jj, ii)
        if (use_box or use_cds or use_ct) and neg_set and (ci, cj) not in neg_set:
            continue
        if cj in port_resonators and ci not in port_resonators:
            inverted.add(ci)
        else:
            inverted.add(cj)
    return inverted


def is_u_folded_coax_params(params: CoaxialCavity3DParams) -> bool:
    """Return True when parameters map to a 2-row U-folded (even or odd centered-apex) coaxial block.

    For odd orders (N=5, 7, ...), a centered-apex U-folded block requires at least one genuine
    facing folded pair ``(a, b)`` with ``a + b == N - 1`` across the central Y=0 septum wall;
    asymmetric non-facing skips (e.g., ``(0, 3)`` alone in N=5) stay inline with a lateral cross-bridge.
    """
    if params.channel_mode == "open_channel":
        return False
    if (
        is_box_grid_coax_params(params)
        or is_cul_de_sac_coax_params(params)
        or is_cascaded_triplet_coax_params(params)
    ):
        return False
    n = int(params.order)
    if n < 4:
        return False
    non_adj = [
        (min(int(i), int(j)), max(int(i), int(j)))
        for i, j, _ in params.cross_iris
        if abs(int(i) - int(j)) > 1
    ]
    if not non_adj:
        return False
    if n % 2 == 0:
        return True
    return any(a + b == n - 1 for a, b in non_adj)


def resolve_coax_use_zx_split(
    params: CoaxialCavity3DParams,
    inverted_posts: set[int] | None = None,
) -> bool:
    """Return True only when an inline coaxial filter has opposite-side (interdigital) posts/screws.

    Engineering rule:
    - Folded/CQ/Box/Cul-de-Sac/CT filters always use an XY top cover lid (+Z).
    - Inline filters with all resonators upright on the floor and all tuning screws on the same +Z side
      (combline, ``len(inverted_posts) == 0``) MUST place the removable cover lid on the +Z tuning-screw
      face (``split_plane = 'XY'``), even for ``open_channel`` or ``t_shaped_sir``.
    - Inline interdigital filters with alternating inverted posts (``len(inverted_posts) > 0``) carry
      resonators on both +Z and -Z walls, so they split along ZX with a smooth flat side cover plate.
    """
    if (
        is_box_grid_coax_params(params)
        or is_cul_de_sac_coax_params(params)
        or is_cascaded_triplet_coax_params(params)
        or is_u_folded_coax_params(params)
    ):
        return False
    inv = _resolve_inverted_posts(params) if inverted_posts is None else inverted_posts
    return len(inv) > 0


def resolve_housing_wall_thicknesses(params: CoaxialCavity3DParams) -> dict[str, float]:
    """Resolve exact per-face housing thicknesses for CAD, HFSS, DFM, BOM, and 3-View DXF.

    When all optional per-face overrides are None, all 6 faces equal ``params.wall_thickness_mm``
    for 100% backward compatibility.
    """
    t_res = float(params.wall_thickness_mm)
    t_cover = float(params.cover_thickness_mm) if params.cover_thickness_mm is not None else t_res
    t_side = float(params.side_wall_thickness_mm) if params.side_wall_thickness_mm is not None else t_res
    t_port = float(params.port_wall_thickness_mm) if params.port_wall_thickness_mm is not None else t_res

    use_box_grid = is_box_grid_coax_params(params)
    use_cul_de_sac = is_cul_de_sac_coax_params(params)
    use_ct = is_cascaded_triplet_coax_params(params)
    use_folded = is_u_folded_coax_params(params)
    use_zx_split = resolve_coax_use_zx_split(params)
    port_face = str(params.port_face)

    if use_ct:
        ct_lay = resolve_cascaded_triplet_layout(
            int(params.order), params.iris_widths_mm, params.cross_iris
        )
        n_base_w = len(ct_lay[0]) if ct_lay is not None else int(params.order)
        p2_on_pos_y = bool(
            ct_lay is not None
            and any(
                c_l == n_base_w - 2 and (k_a % 2 == 1)
                for k_a, (_m_a, c_l) in enumerate(ct_lay[1])
            )
        )
        t_z_top = t_cover
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        t_x_in = t_port if port_face == "end_wall" else t_side
        t_x_out = t_port if port_face == "end_wall" else t_side
        t_y_neg = t_port if port_face == "side_wall" else t_side
        t_y_pos = t_port if (port_face == "side_wall" and p2_on_pos_y) else t_side
    elif use_cul_de_sac:
        t_z_top = t_cover
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        t_x_in = t_port if port_face == "end_wall" else t_side
        t_x_out = t_port if port_face == "end_wall" else t_side
        t_y_neg = t_port if port_face == "side_wall" else t_side
        t_y_pos = t_side
    elif use_box_grid:
        t_z_top = t_cover
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        if port_face == "end_wall":
            t_x_in = t_port
            t_x_out = t_port
            t_y_neg = t_side
            t_y_pos = t_side
        elif port_face == "side_wall":
            t_x_in = t_side
            t_x_out = t_side
            t_y_neg = t_port
            t_y_pos = t_port
        else:
            t_x_in = t_side
            t_x_out = t_side
            t_y_neg = t_side
            t_y_pos = t_side
    elif use_folded:
        t_z_top = t_cover
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        if port_face == "end_wall":
            t_x_in = t_port
            t_x_out = t_side
            t_y_neg = t_side
            t_y_pos = t_side
        elif port_face == "side_wall":
            t_x_in = t_side
            t_x_out = t_side
            t_y_neg = t_port
            t_y_pos = t_port
        else:
            t_x_in = t_side
            t_x_out = t_side
            t_y_neg = t_side
            t_y_pos = t_side
    elif use_zx_split:
        zx_cover_side = "+y" if port_face == "side_wall" else "-y"
        t_z_top = t_res
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        t_x_in = t_port if port_face == "end_wall" else t_side
        t_x_out = t_port if port_face == "end_wall" else t_side
        if zx_cover_side == "-y":
            t_y_neg = t_cover
            t_y_pos = t_side
        else:
            t_y_neg = t_port
            t_y_pos = t_cover
    else:
        t_z_top = t_cover
        t_z_bot = t_port if port_face == "bottom_floor" else t_res
        t_x_in = t_port if port_face == "end_wall" else t_side
        t_x_out = t_port if port_face == "end_wall" else t_side
        t_y_neg = t_port if port_face == "side_wall" else t_side
        t_y_pos = t_side

    return {
        "t_res": round(t_res, 6),
        "t_cover": round(t_cover, 6),
        "t_side": round(t_side, 6),
        "t_port": round(t_port, 6),
        "t_x_in": round(t_x_in, 6),
        "t_x_out": round(t_x_out, 6),
        "t_y_neg": round(t_y_neg, 6),
        "t_y_pos": round(t_y_pos, 6),
        "t_z_bot": round(t_z_bot, 6),
        "t_z_top": round(t_z_top, 6),
    }

