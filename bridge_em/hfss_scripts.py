"""HFSS COM variable/S2P scripts, standalone pyAEDT/openEMS/Palace script generators, and async BridgeJobManager.

Extracted from ``bridge_em.solvers`` to keep script templates decoupled from native ACIS geometry & launcher orchestration.
"""

from __future__ import annotations

import json
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from bridge_em.hfss_scripts_com import (
    _safe_json_for_raw_triple_single_quote,
    build_hfss_pull_s2p_script,
    build_hfss_update_variables_script,
    build_pyaedt_hfss_script,
)
from bridge_em.hfss_scripts_jobs import BridgeJob, BridgeJobManager
from bridge_em.hfss_scripts_opensource import _waveguide_grid, build_openems_palace_bundle
from bridge_em.hfss_symmetry import _EMBEDDED_S1P_COMBINER_CODE

__all__ = [
    "BridgeJob",
    "BridgeJobManager",
    "build_hfss_pull_s2p_script",
    "build_hfss_update_variables_script",
    "build_openems_palace_bundle",
    "build_pyaedt_hfss_script",
    "_EMBEDDED_S1P_COMBINER_CODE",
    "_safe_json_for_raw_triple_single_quote",
    "_waveguide_grid",
    "Any",
    "annotations",
    "dataclass",
    "field",
    "json",
    "math",
    "threading",
    "time",
    "uuid",
]
