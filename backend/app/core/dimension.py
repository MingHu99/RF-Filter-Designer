"""Compatibility facade for the Phase 3 analytical physical dimensioning engine.

All implementations live in cohesive sibling modules:
- ``app.core.dimension_planar``: microstrip lines, coupled-line BPF, stepped-impedance LPF.
- ``app.core.dimension_waveguide``: rectangular/circular waveguide and SIW dimensioning.
- ``app.core.dimension_coax_solver``: coaxial combline cavity and resonance solvers.
- ``app.core.dimension_unit_sim``: single-resonator simulation and tap-Qe calibration.

This module re-exports every symbol previously defined, imported, or re-exported by
``app.core.dimension`` for 100% backward compatibility (including lazy SciPy wrappers,
constants, and private helpers).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.core.coax_loading import (
    TopDielectricRingSpec,
    compute_dielectric_loss_qu,
    compute_straight_rod_top_capacitance_f,
    resolve_top_dielectric_loading,
)
from app.core.dimension_coax_solver import (
    C0,
    CONDUCTIVITY_S_PER_M,
    ETA0,
    MU0,
    SCREW_CONDUCTIVITY_S_PER_M,
    CoaxialCavityResult,
    CoaxialMiniaturizeSolveResult,
    _METRIC_SCREW_SERIES,
    _METRIC_THREAD_PITCHES,
    _P01_BESSEL,
    _P01_PRIME_BESSEL,
    _P11_PRIME_BESSEL,
    _P21_PRIME_BESSEL,
    _effective_coaxial_inner_mm,
    _resolve_hollow_bore_depth_mm,
    _solve_combline_resonance_mhz,
    _validate_coaxial_cross_section_clearance,
    brentq,
    dimension_coaxial_cavity,
    effective_square_cavity_bore_mm,
    metric_screw_pitch_mm,
    select_iris_screw_diameter_mm,
    select_metric_screw_diameter_mm,
    solve_coaxial_miniaturized_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.dimension_planar import (  # noqa: F401
    CoupledMicrostripFilterResult,
    CoupledSectionDimension,
    MicrostripLineResult,
    SteppedImpedanceLpfResult,
    SteppedImpedanceSection,
    _chebyshev_g_values,
    _coupled_microstrip_z_even_odd,
    _synthesize_coupled_microstrip_wh_sh,
    dimension_microstrip_coupled_line,
    dimension_stepped_impedance_lpf,
    microstrip_analyze,
    microstrip_synthesize_width,
)
from app.core.dimension_unit_sim import (
    CoaxialScrewRecommendation,
    SingleResonatorSimResult,
    TapQeSweepResult,
    _evaluate_port_clearance,
    _lorentzian_two_port_sweep,
    calibrate_coaxial_tap_qe,
    recommend_coaxial_screw_adjustment,
    simulate_single_resonator_unit,
)
from app.core.dimension_waveguide import (  # noqa: F401
    SiwResult,
    WaveguideCircularResult,
    WaveguideIrisDimension,
    WaveguideRectResult,
    dimension_siw,
    dimension_waveguide_circular,
    dimension_waveguide_rect,
)
from app.core.matrix import CouplingMatrix

__all__ = [
    "C0",
    "CONDUCTIVITY_S_PER_M",
    "CoaxialCavityResult",
    "CoaxialMiniaturizeSolveResult",
    "CoaxialScrewRecommendation",
    "CoupledMicrostripFilterResult",
    "CoupledSectionDimension",
    "CouplingMatrix",
    "ETA0",
    "Literal",
    "MU0",
    "MicrostripLineResult",
    "SCREW_CONDUCTIVITY_S_PER_M",
    "SingleResonatorSimResult",
    "SiwResult",
    "SteppedImpedanceLpfResult",
    "SteppedImpedanceSection",
    "TapQeSweepResult",
    "TopDielectricRingSpec",
    "WaveguideCircularResult",
    "WaveguideIrisDimension",
    "WaveguideRectResult",
    "_METRIC_SCREW_SERIES",
    "_METRIC_THREAD_PITCHES",
    "_P01_BESSEL",
    "_P01_PRIME_BESSEL",
    "_P11_PRIME_BESSEL",
    "_P21_PRIME_BESSEL",
    "_chebyshev_g_values",
    "_coupled_microstrip_z_even_odd",
    "_effective_coaxial_inner_mm",
    "_evaluate_port_clearance",
    "_lorentzian_two_port_sweep",
    "_resolve_hollow_bore_depth_mm",
    "_solve_combline_resonance_mhz",
    "_synthesize_coupled_microstrip_wh_sh",
    "_validate_coaxial_cross_section_clearance",
    "brentq",
    "calibrate_coaxial_tap_qe",
    "compute_dielectric_loss_qu",
    "compute_straight_rod_top_capacitance_f",
    "dataclass",
    "dimension_coaxial_cavity",
    "dimension_microstrip_coupled_line",
    "dimension_siw",
    "dimension_stepped_impedance_lpf",
    "dimension_waveguide_circular",
    "dimension_waveguide_rect",
    "effective_square_cavity_bore_mm",
    "math",
    "metric_screw_pitch_mm",
    "microstrip_analyze",
    "microstrip_synthesize_width",
    "np",
    "recommend_coaxial_screw_adjustment",
    "resolve_top_dielectric_loading",
    "select_iris_screw_diameter_mm",
    "select_metric_screw_diameter_mm",
    "simulate_single_resonator_unit",
    "solve_coaxial_miniaturized_unit",
    "solve_coaxial_rod_length_mm",
]


def _install_facade_sync(submodules: tuple[object, ...]) -> None:
    """Forward facade attribute patches to the submodule globals they came from.

    Keeps legacy monkeypatching of ``app.core.dimension.<symbol>`` effective for code
    that now lives in flattened sibling modules, without adding import cycles.
    """
    import sys
    import types

    class _FacadeModule(types.ModuleType):
        def __setattr__(self, name: str, value: object) -> None:
            if not name.startswith("__"):
                for mod in submodules:
                    if name in mod.__dict__:
                        setattr(mod, name, value)
            super().__setattr__(name, value)

    sys.modules[__name__].__class__ = _FacadeModule


from app.core import dimension_coax_solver as _dimension_coax_solver
from app.core import dimension_unit_sim as _dimension_unit_sim

_install_facade_sync((_dimension_coax_solver, _dimension_unit_sim))
del _install_facade_sync, _dimension_coax_solver, _dimension_unit_sim
