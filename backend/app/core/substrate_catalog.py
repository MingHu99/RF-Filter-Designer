"""Commercial RF & mmWave Substrate, Copper Foil & Surface Roughness Catalog.

Provides verified datasheet parameters for widely used PTFE, hydrocarbon ceramic,
alumina thin-film, quartz, and LTCC substrates alongside copper foil weights and
Groisse/Hammerstad-Bekkadal surface-roughness conductor-loss corrections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MU0 = 4.0 * math.pi * 1e-7
SIGMA_COPPER = 5.8e7  # S/m
SIGMA_GOLD = 4.1e7  # S/m
SIGMA_SILVER = 6.17e7  # S/m


@dataclass(frozen=True)
class SubstratePreset:
    """Single commercial RF/mmWave substrate material specification."""

    id: str
    name: str
    vendor: str
    family: str  # ptfe_glass, ptfe_ceramic, hydrocarbon_ceramic, ceramic_thin_film, quartz, ltcc
    er: float  # Design dielectric constant (typical 10 GHz)
    tan_d: float  # Loss tangent (typical 10 GHz)
    standard_thicknesses_mm: tuple[float, ...]
    default_thickness_mm: float
    max_recommended_ghz: float
    cte_z_ppm_per_c: float
    tcdk_ppm_per_c: float = 0.0  # Thermal coefficient of dielectric constant (tau_er, ppm/degC)
    cte_xy_ppm_per_c: float = 17.0  # In-plane X/Y CTE (ppm/degC)
    er_tol: float = 0.04  # Typical commercial laminate +/- er tolerance
    breakdown_kv_per_mm: float = 20.0  # Dielectric breakdown strength (kV/mm)
    default_copper_oz: float = 0.5
    default_roughness_id: str = "vlp"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "vendor": self.vendor,
            "family": self.family,
            "er": self.er,
            "tan_d": self.tan_d,
            "standard_thicknesses_mm": list(self.standard_thicknesses_mm),
            "default_thickness_mm": self.default_thickness_mm,
            "max_recommended_ghz": self.max_recommended_ghz,
            "cte_z_ppm_per_c": self.cte_z_ppm_per_c,
            "tcdk_ppm_per_c": self.tcdk_ppm_per_c,
            "cte_xy_ppm_per_c": self.cte_xy_ppm_per_c,
            "er_tol": self.er_tol,
            "breakdown_kv_per_mm": self.breakdown_kv_per_mm,
            "default_copper_oz": self.default_copper_oz,
            "default_roughness_id": self.default_roughness_id,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class CopperRoughnessPreset:
    """Copper foil surface roughness profile (Groisse RMS Rq in micrometres)."""

    id: str
    label: str
    rq_um: float
    notes: str


SUBSTRATE_CATALOG: dict[str, SubstratePreset] = {
    "rogers_5880": SubstratePreset(
        id="rogers_5880",
        name="Rogers RT/duroid 5880",
        vendor="Rogers",
        family="ptfe_glass",
        er=2.20,
        tan_d=0.0009,
        standard_thicknesses_mm=(0.127, 0.254, 0.381, 0.508, 0.787, 1.575),
        default_thickness_mm=0.254,
        max_recommended_ghz=110.0,
        cte_z_ppm_per_c=237.0,
        tcdk_ppm_per_c=-125.0,
        cte_xy_ppm_per_c=31.0,
        er_tol=0.02,
        breakdown_kv_per_mm=60.0,
        default_copper_oz=0.5,
        default_roughness_id="hvlp",
        notes="Ultra-low loss PTFE microfiber laminate; flagship choice for Ka/V/W-band SIW & microstrip.",
    ),
    "rogers_3003": SubstratePreset(
        id="rogers_3003",
        name="Rogers RO3003",
        vendor="Rogers",
        family="ptfe_ceramic",
        er=3.00,
        tan_d=0.0010,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.762, 1.524),
        default_thickness_mm=0.254,
        max_recommended_ghz=77.0,
        cte_z_ppm_per_c=25.0,
        tcdk_ppm_per_c=-3.0,
        cte_xy_ppm_per_c=17.0,
        er_tol=0.04,
        breakdown_kv_per_mm=30.0,
        default_copper_oz=0.5,
        default_roughness_id="vlp",
        notes="Ceramic-filled PTFE with tight er thermal stability; standard for 24/77 GHz radar SIW.",
    ),
    "rogers_4003c": SubstratePreset(
        id="rogers_4003c",
        name="Rogers RO4003C",
        vendor="Rogers",
        family="hydrocarbon_ceramic",
        er=3.55,
        tan_d=0.0027,
        standard_thicknesses_mm=(0.203, 0.305, 0.508, 0.813, 1.524),
        default_thickness_mm=0.508,
        max_recommended_ghz=35.0,
        cte_z_ppm_per_c=46.0,
        tcdk_ppm_per_c=40.0,
        cte_xy_ppm_per_c=11.0,
        er_tol=0.05,
        breakdown_kv_per_mm=31.0,
        default_copper_oz=0.5,
        default_roughness_id="rtf",
        notes="FR-4-compatible hydrocarbon ceramic laminate; cost-effective C/X/Ku/K-band microstrip & SIW.",
    ),
    "rogers_4350b": SubstratePreset(
        id="rogers_4350b",
        name="Rogers RO4350B",
        vendor="Rogers",
        family="hydrocarbon_ceramic",
        er=3.66,
        tan_d=0.0037,
        standard_thicknesses_mm=(0.101, 0.168, 0.254, 0.508, 0.762, 1.524),
        default_thickness_mm=0.508,
        max_recommended_ghz=25.0,
        cte_z_ppm_per_c=32.0,
        tcdk_ppm_per_c=50.0,
        cte_xy_ppm_per_c=10.0,
        er_tol=0.05,
        breakdown_kv_per_mm=31.0,
        default_copper_oz=1.0,
        default_roughness_id="rtf",
        notes="UL 94V-0 flame-retardant RF laminate; standard for 1-20 GHz commercial PCB filters.",
    ),
    "rogers_6002": SubstratePreset(
        id="rogers_6002",
        name="Rogers RT/duroid 6002",
        vendor="Rogers",
        family="ptfe_ceramic",
        er=2.94,
        tan_d=0.0012,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.762, 1.524),
        default_thickness_mm=0.508,
        max_recommended_ghz=40.0,
        cte_z_ppm_per_c=24.0,
        tcdk_ppm_per_c=12.0,
        cte_xy_ppm_per_c=16.0,
        er_tol=0.04,
        breakdown_kv_per_mm=35.0,
        default_copper_oz=0.5,
        default_roughness_id="vlp",
        notes="Space-grade ultra-low Z-CTE PTFE ceramic laminate for reliable plated through-hole SIW.",
    ),
    "rogers_6010lm": SubstratePreset(
        id="rogers_6010lm",
        name="Rogers RT/duroid 6010.2LM",
        vendor="Rogers",
        family="ptfe_ceramic",
        er=10.70,
        tan_d=0.0023,
        standard_thicknesses_mm=(0.254, 0.635, 1.270, 1.905),
        default_thickness_mm=0.635,
        max_recommended_ghz=15.0,
        cte_z_ppm_per_c=47.0,
        tcdk_ppm_per_c=-425.0,
        cte_xy_ppm_per_c=24.0,
        er_tol=0.25,
        breakdown_kv_per_mm=24.0,
        default_copper_oz=0.5,
        default_roughness_id="vlp",
        notes="High-permittivity laminate for compact L/S/C/X-band hairpin and open-loop CQ filters.",
    ),
    "taconic_tly5": SubstratePreset(
        id="taconic_tly5",
        name="Taconic TLY-5",
        vendor="Taconic",
        family="ptfe_glass",
        er=2.20,
        tan_d=0.0009,
        standard_thicknesses_mm=(0.127, 0.254, 0.508, 0.787),
        default_thickness_mm=0.254,
        max_recommended_ghz=90.0,
        cte_z_ppm_per_c=217.0,
        tcdk_ppm_per_c=-115.0,
        cte_xy_ppm_per_c=20.0,
        er_tol=0.02,
        breakdown_kv_per_mm=45.0,
        default_copper_oz=0.5,
        default_roughness_id="hvlp",
        notes="Woven-glass reinforced low-loss PTFE alternative to RT/duroid 5880.",
    ),
    "alumina_996": SubstratePreset(
        id="alumina_996",
        name="Alumina 99.6% (Thin-Film)",
        vendor="CoorsTek / Kyocera",
        family="ceramic_thin_film",
        er=9.80,
        tan_d=0.0002,
        standard_thicknesses_mm=(0.127, 0.254, 0.381, 0.635),
        default_thickness_mm=0.254,
        max_recommended_ghz=60.0,
        cte_z_ppm_per_c=7.2,
        tcdk_ppm_per_c=120.0,
        cte_xy_ppm_per_c=7.2,
        er_tol=0.08,
        breakdown_kv_per_mm=15.0,
        default_copper_oz=0.12,  # ~4 um thin-film gold
        default_roughness_id="smooth",
        notes="Thin-film photolithography ceramic (Au 3-5 um); high Q_u & 25 um feature resolution.",
    ),
    "fused_quartz": SubstratePreset(
        id="fused_quartz",
        name="Fused Quartz (Thin-Film)",
        vendor="Heraeus / Corning",
        family="quartz",
        er=3.78,
        tan_d=0.0001,
        standard_thicknesses_mm=(0.127, 0.254, 0.381, 0.508),
        default_thickness_mm=0.127,
        max_recommended_ghz=170.0,
        cte_z_ppm_per_c=0.55,
        tcdk_ppm_per_c=18.0,
        cte_xy_ppm_per_c=0.55,
        er_tol=0.02,
        breakdown_kv_per_mm=30.0,
        default_copper_oz=0.12,
        default_roughness_id="smooth",
        notes="Ultra-low loss thin-film quartz substrate for W/D-band mmWave microstrip & SIW.",
    ),
    "ltcc_9k7": SubstratePreset(
        id="ltcc_9k7",
        name="DuPont GreenTape 9K7 (LTCC)",
        vendor="DuPont",
        family="ltcc",
        er=7.10,
        tan_d=0.0010,
        standard_thicknesses_mm=(0.112, 0.224, 0.336, 0.448, 0.560),
        default_thickness_mm=0.336,
        max_recommended_ghz=60.0,
        cte_z_ppm_per_c=4.4,
        tcdk_ppm_per_c=20.0,
        cte_xy_ppm_per_c=4.4,
        er_tol=0.06,
        breakdown_kv_per_mm=18.0,
        default_copper_oz=0.25,  # ~9 um co-fired silver
        default_roughness_id="vlp",
        notes="Low-loss co-fired ceramic tape (112 um fired layer); ideal for multilayer packaged SIW.",
    ),
}

COPPER_WEIGHT_MM: dict[str, float] = {
    "thin_film_4um": 0.004,
    "0.25oz": 0.009,
    "0.5oz": 0.0175,
    "1oz": 0.035,
    "2oz": 0.070,
}

COPPER_ROUGHNESS_CATALOG: dict[str, CopperRoughnessPreset] = {
    "smooth": CopperRoughnessPreset(
        id="smooth", label="Smooth / Thin-Film (Rq=0.05 um)", rq_um=0.05, notes="Sputtered/evaporated thin film."
    ),
    "hvlp": CopperRoughnessPreset(
        id="hvlp", label="HVLP Foil (Rq=0.35 um)", rq_um=0.35, notes="Hyper Very Low Profile mmWave copper foil."
    ),
    "vlp": CopperRoughnessPreset(
        id="vlp", label="VLP / Rolled Foil (Rq=0.60 um)", rq_um=0.60, notes="Very Low Profile / rolled annealed copper."
    ),
    "rtf": CopperRoughnessPreset(
        id="rtf", label="RTF Foil (Rq=1.10 um)", rq_um=1.10, notes="Reverse-Treated Foil (RO4350B/RO4003C standard)."
    ),
    "ed": CopperRoughnessPreset(
        id="ed", label="Standard ED Foil (Rq=1.80 um)", rq_um=1.80, notes="Standard electrodeposited copper foil."
    ),
}

METAL_CONDUCTIVITY_S_PER_M: dict[str, float] = {
    "copper": SIGMA_COPPER,
    "silver": SIGMA_SILVER,
    "gold": SIGMA_GOLD,
}


def resolve_substrate(
    preset_id: str | None = None,
    *,
    er: float | None = None,
    tan_d: float | None = None,
    height_mm: float | None = None,
    copper_thickness_mm: float | None = None,
    roughness_id: str | None = None,
    roughness_rq_um: float | None = None,
    metal: str = "copper",
) -> dict[str, Any]:
    """Resolve effective substrate & metal properties from a catalog preset plus optional overrides."""
    preset = SUBSTRATE_CATALOG.get((preset_id or "").lower())
    eff_er = float(er) if er is not None else (preset.er if preset else 3.55)
    eff_tand = float(tan_d) if tan_d is not None else (preset.tan_d if preset else 0.0027)
    eff_h = float(height_mm) if height_mm is not None else (preset.default_thickness_mm if preset else 0.508)
    if copper_thickness_mm is not None:
        eff_cu = float(copper_thickness_mm)
    elif preset is not None:
        eff_cu = round(preset.default_copper_oz * 0.035, 5)
    else:
        eff_cu = 0.0175

    r_id = (roughness_id or (preset.default_roughness_id if preset else "vlp")).lower()
    r_preset = COPPER_ROUGHNESS_CATALOG.get(r_id, COPPER_ROUGHNESS_CATALOG["vlp"])
    eff_rq = float(roughness_rq_um) if roughness_rq_um is not None else r_preset.rq_um

    if eff_er < 1.0:
        raise ValueError(f"Substrate permittivity er must be >= 1.0, got {eff_er}.")
    if eff_tand < 0.0 or eff_tand >= 0.5:
        raise ValueError(f"Substrate loss tangent tan_d must be in [0, 0.5), got {eff_tand}.")
    if eff_h <= 0.0:
        raise ValueError(f"Substrate thickness height_mm must be > 0, got {eff_h}.")
    if eff_cu <= 0.0:
        raise ValueError(f"Copper thickness copper_thickness_mm must be > 0, got {eff_cu}.")

    metal_l = metal.lower()
    if preset is not None and metal_l == "copper" and preset.family == "ceramic_thin_film":
        metal_l = "gold"
    elif preset is not None and metal_l == "copper" and preset.family == "ltcc":
        metal_l = "silver"
    sigma = METAL_CONDUCTIVITY_S_PER_M.get(metal_l, SIGMA_COPPER)

    return {
        "preset_id": preset.id if preset else "custom",
        "name": preset.name if preset else f"Custom (er={eff_er:.2f}, h={eff_h:.3f} mm)",
        "family": preset.family if preset else "custom",
        "er": eff_er,
        "tan_d": eff_tand,
        "height_mm": eff_h,
        "copper_thickness_mm": eff_cu,
        "roughness_id": r_preset.id,
        "roughness_rq_um": eff_rq,
        "metal": metal_l,
        "sigma_s_per_m": sigma,
        "tcdk_ppm_per_c": preset.tcdk_ppm_per_c if preset else 0.0,
        "cte_xy_ppm_per_c": preset.cte_xy_ppm_per_c if preset else 17.0,
        "er_tol": preset.er_tol if preset else 0.04,
        "breakdown_kv_per_mm": preset.breakdown_kv_per_mm if preset else 25.0,
    }


def groisse_roughness_factor(freq_mhz: float, sigma_s_per_m: float, rq_um: float) -> float:
    """Hammerstad-Bekkadal / Groisse surface-roughness resistance multiplier K_sr in [1.0, 2.0].

    K_sr = 1 + (2/pi) * atan(1.4 * (Rq / delta_s)^2)
    """
    if rq_um <= 0.0 or freq_mhz <= 0.0 or sigma_s_per_m <= 0.0:
        return 1.0
    f_hz = freq_mhz * 1e6
    skin_depth_m = 1.0 / math.sqrt(math.pi * f_hz * MU0 * sigma_s_per_m)
    rq_m = rq_um * 1e-6
    ratio = rq_m / max(skin_depth_m, 1e-12)
    return 1.0 + (2.0 / math.pi) * math.atan(1.4 * (ratio * ratio))


def effective_surface_resistance_ohm(
    freq_mhz: float,
    sigma_s_per_m: float = SIGMA_COPPER,
    rq_um: float = 0.60,
) -> float:
    """Roughness-corrected conductor surface resistance R_s_eff (Ohm/sq)."""
    f_hz = max(freq_mhz, 1.0) * 1e6
    rs_smooth = math.sqrt(math.pi * f_hz * MU0 / max(sigma_s_per_m, 1.0))
    return rs_smooth * groisse_roughness_factor(freq_mhz, sigma_s_per_m, rq_um)


def list_substrate_presets() -> dict[str, Any]:
    """Return JSON-serializable catalog payload for frontend substrate & copper selectors."""
    return {
        "substrates": [p.to_dict() for p in SUBSTRATE_CATALOG.values()],
        "copper_weights_mm": dict(COPPER_WEIGHT_MM),
        "roughness_profiles": [
            {"id": r.id, "label": r.label, "rq_um": r.rq_um, "notes": r.notes}
            for r in COPPER_ROUGHNESS_CATALOG.values()
        ],
        "standard_impedances_ohm": [50.0, 75.0],
    }
