"""EM solver discovery, script generators, and local HFSS/AEDT job orchestration facade.

All public and internal symbols are re-exported from decoupled submodules:
- ``bridge_em.aedt_discovery``: AEDT & legacy HFSS 11-15 discovery
- ``bridge_em.coax_native_hfss_spec``: Coaxial port planes & native ACIS HFSS spec
- ``bridge_em.aedt_universal_template``: Universal IronPython/CPython AEDT script template
- ``bridge_em.hfss_com_jobs``: Local launch, COM variable sync, S2P pull & status polling
- ``bridge_em.hfss_symmetry``: Half-symmetry even/odd verification & S1P combiner
- ``bridge_em.hfss_scripts``: pyAEDT / openEMS / Palace script builders & BridgeJobManager
"""

from __future__ import annotations

import subprocess  # noqa: F401 (re-exported for monkeypatch compatibility)

from bridge_em.aedt_discovery import (  # noqa: F401
    _detect_default_aedt_version,
    _has_module,
    detect_local_solvers,
    discover_aedt_installations,
    find_aedt_python,
    is_aedt_running,
)
from bridge_em.aedt_universal_template import (  # noqa: F401
    build_universal_aedt_script,
)
from bridge_em.coax_native_hfss_spec import (  # noqa: F401
    extract_coaxial_port_planes,
    extract_native_coax_hfss_spec,
)
from bridge_em.hfss_com_jobs import (  # noqa: F401
    _HFSS_COM_LOCK,
    cancel_local_hfss_job,
    get_latest_hfss_s2p,
    launch_local_hfss_job,
    pull_local_hfss_s2p,
    read_hfss_job_status,
    update_local_hfss_variables,
)
from bridge_em.hfss_scripts import (  # noqa: F401
    BridgeJob,
    BridgeJobManager,
    build_hfss_pull_s2p_script,
    build_hfss_update_variables_script,
    build_openems_palace_bundle,
    build_pyaedt_hfss_script,
)
from bridge_em.hfss_symmetry import (  # noqa: F401
    _EMBEDDED_S1P_COMBINER_CODE,
    check_coax_half_symmetry,
    combine_even_odd_s1p_to_s2p,
    resolve_coax_half_symmetry,
)
