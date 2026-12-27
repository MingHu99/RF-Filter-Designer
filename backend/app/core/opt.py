"""Compatibility facade for the Phase 5 optimization, calibration & space-mapping engine.

All implementations live in cohesive sibling modules:
- ``app.core.opt_minimax``: generic bounded Minimax / Levenberg-Marquardt optimizer.
- ``app.core.opt_calibration``: monotonic calibration curves, fine-EM surrogate, wizard.
- ``app.core.opt_space_mapping``: aggressive / output space mapping (ASM/OSM).

This module re-exports every symbol previously defined or imported by ``app.core.opt``
for 100% backward compatibility (including lazy SciPy wrappers and private helpers).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.core.asm_math import (
    TrustRegionState,
    build_coax_interaction_mask,
    compute_default_safety_margins,
    compute_osm_target_shift,
    compute_yield_centering_shift,
    evaluate_tolerance_margin_report,
    extract_asm_coupling_matrix_adaptive,
    solve_margin_barrier_lm_step,
    solve_trust_region_lm_step,
    update_sparse_scaled_broyden,
    update_trust_region_state,
)
from app.core.coax_loading import TopDielectricRingSpec
from app.core.dimension import (
    CONDUCTIVITY_S_PER_M,
    _effective_coaxial_inner_mm,
    dimension_coaxial_cavity,
    dimension_microstrip_coupled_line,
    effective_square_cavity_bore_mm,
    simulate_single_resonator_unit,
    solve_coaxial_rod_length_mm,
)
from app.core.matrix import CouplingMatrix
from app.core.opt_calibration import (
    CalibrationCurve,
    CalibrationWizardResult,
    FineEmDesignVector,
    FineEmEvaluation,
    FineEmModelKind,
    PchipInterpolator,
    _validate_em_realizable_matrix,
    build_initial_physical_design,
    compute_open_channel_interdigital_k,
    evaluate_calibration,
    evaluate_fine_em_surrogate,
    fit_monotonic_calibration,
    invert_calibration,
    is_box_grid_matrix,
    is_cul_de_sac_matrix,
    run_em_calibration_wizard,
)
from app.core.opt_minimax import MinimaxLmResult, least_squares, optimize_minimax_lm
from app.core.opt_space_mapping import (
    SpaceMappingIteration,
    SpaceMappingResult,
    _design_to_vec,
    _initial_jacobian_estimate,
    _matrix_to_coarse_vec,
    _vec_to_design,
    run_space_mapping,
)
from app.core.response import simulate_coupling_matrix

__all__ = [
    "Any",
    "CONDUCTIVITY_S_PER_M",
    "CalibrationCurve",
    "CalibrationWizardResult",
    "Callable",
    "CouplingMatrix",
    "FineEmDesignVector",
    "FineEmEvaluation",
    "FineEmModelKind",
    "Literal",
    "MinimaxLmResult",
    "PchipInterpolator",
    "SpaceMappingIteration",
    "SpaceMappingResult",
    "TopDielectricRingSpec",
    "TrustRegionState",
    "_design_to_vec",
    "_effective_coaxial_inner_mm",
    "_initial_jacobian_estimate",
    "_matrix_to_coarse_vec",
    "_validate_em_realizable_matrix",
    "_vec_to_design",
    "build_coax_interaction_mask",
    "build_initial_physical_design",
    "compute_default_safety_margins",
    "compute_open_channel_interdigital_k",
    "compute_osm_target_shift",
    "compute_yield_centering_shift",
    "dataclass",
    "dimension_coaxial_cavity",
    "dimension_microstrip_coupled_line",
    "effective_square_cavity_bore_mm",
    "evaluate_calibration",
    "evaluate_fine_em_surrogate",
    "evaluate_tolerance_margin_report",
    "extract_asm_coupling_matrix_adaptive",
    "fit_monotonic_calibration",
    "invert_calibration",
    "is_box_grid_matrix",
    "is_cul_de_sac_matrix",
    "least_squares",
    "math",
    "np",
    "optimize_minimax_lm",
    "run_em_calibration_wizard",
    "run_space_mapping",
    "simulate_coupling_matrix",
    "simulate_single_resonator_unit",
    "solve_coaxial_rod_length_mm",
    "solve_margin_barrier_lm_step",
    "solve_trust_region_lm_step",
    "update_sparse_scaled_broyden",
    "update_trust_region_state",
]


def _install_facade_sync(submodules: tuple[object, ...]) -> None:
    """Forward facade attribute patches to the submodule globals they came from.

    Keeps legacy monkeypatching of ``app.core.opt.<symbol>`` effective for code that
    now lives in flattened sibling modules, without adding import cycles.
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


from app.core import opt_calibration as _opt_calibration
from app.core import opt_minimax as _opt_minimax
from app.core import opt_space_mapping as _opt_space_mapping

_install_facade_sync((_opt_calibration, _opt_minimax, _opt_space_mapping))
del _install_facade_sync, _opt_calibration, _opt_minimax, _opt_space_mapping
