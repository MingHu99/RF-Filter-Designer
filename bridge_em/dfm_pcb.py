"""Compatibility re-export for PCB & SIW DFM rules (single source of truth in ``backend/app/core/dfm_pcb.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.core.dfm_pcb import (  # noqa: F401
    PROCESS_LIMITS,
    PcbProcessLimits,
    ProcessTier,
    evaluate_microstrip_dfm_rules,
    evaluate_siw_dfm_rules,
)
