"""Shared coaxial cavity 3D CAD sub-assemblies (resonators, ports, panels, cross-probes)."""

from __future__ import annotations

# Preserve the original module namespace for callers importing helpers directly.
import math as math
from collections.abc import Mapping as Mapping, Sequence as Sequence
from typing import Literal as Literal

from bridge_em.coax_params import (  # noqa: F401
    _clamp,
    CoaxialCavity3DParams,
    _CoaxialPalette,
    _effective_hollow_bore_depth,
    _resolve_top_hat_diameter,
    _resolve_hollow_bore_diameter,
    _resolve_top_hat_thickness,
    _resolve_sir_upper_height,
    _post_radius_at_z,
    _post_max_radius,
    resolve_tuning_screw_diameters,
    resolve_cross_probe_pen,
    resolve_feedthrough_dims,
    resolve_housing_wall_thicknesses,
)
from bridge_em.coax_subassemblies_cross import (  # noqa: F401
    _append_flyover_capacitive_cross_probe,
    _append_inline_cross_coupling_bridges,
    _plan_inline_cross_coupling_bridges,
    _resolve_mmwave_cross_probe_dims,
)
from bridge_em.coax_subassemblies_panels import (  # noqa: F401
    _append_circular_cavity_corner_wedges,
    _append_cutaway_wall_with_port_pads,
    _append_panel_with_circular_holes,
    _append_square_cavity_corner_fillets,
    _dedupe_holes_uvr,
    _hex_polygon_xy,
    _square_hollow_cup_quadrant_prisms,
)
from bridge_em.coax_subassemblies_ports import (  # noqa: F401
    _append_coaxial_port_assembly,
    _clamp_wall_port_z,
    _coaxial_port_teflon_radius,
    _floor_port_offset,
    _resolve_wall_tap_bracket_clearance,
)
from bridge_em.coax_subassemblies_resonators import (  # noqa: F401
    _ScrewOuterShaftCylinder3D,
    _append_resonator_and_screw,
    _append_top_coupling_screw,
    _resolve_cross_coupling_screw_depth,
)
from bridge_em.primitives_3d import (  # noqa: F401
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    AxisName,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    OrientedPrismPrimitive3D,
    PartCategory,
    PartMesh3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    SolidPrimitive3D,
    _axis_basis,
    _make_part,
)
