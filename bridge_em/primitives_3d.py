"""Exact 3D Solid Primitives, Tessellators, Mesh Containers and Watertightness Verifier (Wave B3).

Extracted cleanly from ``bridge_em/geometry_3d.py`` with 100% zero-breakage re-exports so all
existing imports from ``bridge_em.geometry_3d`` continue to reference the exact same classes
and functions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

PartCategory = Literal[
    "housing",
    "lid",
    "fastener",
    "resonator",
    "tuning_screw",
    "iris_wall",
    "port",
    "substrate",
    "ground",
    "copper_trace",
    "via",
]

FilterKind = Literal[
    "coaxial_cavity",
    "microstrip_coupled_line",
    "microstrip_hairpin",
    "microstrip_open_loop",
    "microstrip_interdigital",
    "microstrip_stub_lc",
    "microstrip_stepped_lpf",
    "microstrip_radial_stub",
    "microstrip_spiral_lc",
    "siw_cavity",
    "waveguide_iris",
    "waveguide_circular",
    "bandstop_notch",
    "dielectric_resonator",
    "diplexer_manifold",
]

AxisName = Literal["x", "y", "z"]


def _axis_basis(
    axis: AxisName,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Right-handed orthonormal frame (e1, e2, e3) with e1 x e2 == +e3 along ``axis``."""
    if axis == "z":
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    if axis == "x":
        return ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    return ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


@dataclass(frozen=True)
class BoxPrimitive3D:
    """Axis-aligned solid rectangular box in millimetres."""

    x_min: float
    y_min: float
    z_min: float
    x_max: float
    y_max: float
    z_max: float
    dxf_layer: str = "OUTLINE"
    dxf_emit: bool = True

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return ((self.x_min, self.y_min, self.z_min), (self.x_max, self.y_max, self.z_max))


@dataclass(frozen=True)
class PolygonPrismPrimitive3D:
    """Right polygonal prism extruded along +Z from z_min to z_max in millimetres."""

    points_xy: tuple[tuple[float, float], ...]
    z_min: float
    z_max: float
    dxf_layer: str = "COPPER_TOP"
    dxf_emit: bool = True

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        xs = [p[0] for p in self.points_xy]
        ys = [p[1] for p in self.points_xy]
        return ((min(xs), min(ys), self.z_min), (max(xs), max(ys), self.z_max))


@dataclass(frozen=True)
class OrientedPrismPrimitive3D:
    """Right polygonal prism in local (u, v) frame extruded along ``axis`` from w_min to w_max."""

    origin: tuple[float, float, float]
    axis: AxisName
    points_uv: tuple[tuple[float, float], ...]
    w_min: float
    w_max: float
    dxf_layer: str = "CAVITY_WALLS"
    dxf_emit: bool = True

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        e1, e2, e3 = _axis_basis(self.axis)
        ox, oy, oz = self.origin
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for u, v in self.points_uv:
            for w in (self.w_min, self.w_max):
                xs.append(ox + u * e1[0] + v * e2[0] + w * e3[0])
                ys.append(oy + u * e1[1] + v * e2[1] + w * e3[1])
                zs.append(oz + u * e1[2] + v * e2[2] + w * e3[2])
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


@dataclass(frozen=True)
class CylinderPrimitive3D:
    """Axis-aligned solid circular cylinder along +x, +y, or +z in millimetres."""

    center_start: tuple[float, float, float]
    axis: AxisName
    length: float
    radius: float
    segments: int = 16
    dxf_layer: str = "RESONATORS"
    dxf_emit: bool = True

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        x0, y0, z0 = self.center_start
        r = self.radius
        L = self.length
        if self.axis == "x":
            return ((x0, y0 - r, z0 - r), (x0 + L, y0 + r, z0 + r))
        if self.axis == "y":
            return ((x0 - r, y0, z0 - r), (x0 + r, y0 + L, z0 + r))
        return ((x0 - r, y0 - r, z0), (x0 + r, y0 + r, z0 + L))


@dataclass(frozen=True)
class RevolvedProfilePrimitive3D:
    """Watertight solid of revolution around ``axis`` with axis-connected start/end caps.

    ``profile_rw`` starts at ``(0.0, w_0)``, passes through ``m >= 2`` off-axis rings
    ``(r_k > 0, w_k)``, and ends at ``(0.0, w_{m+1})``.
    """

    origin: tuple[float, float, float]
    axis: AxisName
    profile_rw: tuple[tuple[float, float], ...]
    segments: int = 16
    dxf_layer: str = "RESONATORS"
    dxf_emit: bool = True
    dxf_radii: tuple[float, ...] = ()

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        ox, oy, oz = self.origin
        r_max = max(r for r, _ in self.profile_rw)
        w_min = min(w for _, w in self.profile_rw)
        w_max = max(w for _, w in self.profile_rw)
        if self.axis == "x":
            return ((ox + w_min, oy - r_max, oz - r_max), (ox + w_max, oy + r_max, oz + r_max))
        if self.axis == "y":
            return ((ox - r_max, oy + w_min, oz - r_max), (ox + r_max, oy + w_max, oz + r_max))
        return ((ox - r_max, oy - r_max, oz + w_min), (ox + r_max, oy + r_max, oz + w_max))


@dataclass(frozen=True)
class AnnularCylinderPrimitive3D:
    """Watertight hollow annular cylinder (r_inner < r_outer) along +x, +y, or +z."""

    center_start: tuple[float, float, float]
    axis: AxisName
    length: float
    r_inner: float
    r_outer: float
    segments: int = 16
    dxf_layer: str = "PORTS"
    dxf_emit: bool = True

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        x0, y0, z0 = self.center_start
        r = self.r_outer
        L = self.length
        if self.axis == "x":
            return ((x0, y0 - r, z0 - r), (x0 + L, y0 + r, z0 + r))
        if self.axis == "y":
            return ((x0 - r, y0, z0 - r), (x0 + r, y0 + L, z0 + r))
        return ((x0 - r, y0 - r, z0), (x0 + r, y0 + r, z0 + L))


@dataclass(frozen=True)
class ArcRootArmPrimitive3D:
    """Integral tap arm root with an exact cylindrical inner saddle matching a circular resonator post.

    - In STEP AP214: emits a 6-face analytic MANIFOLD_SOLID_BREP whose inner face is an exact
      CYLINDRICAL_SURFACE(radius=r_post, center=(cx, cy)), sharing a finite cylindrical face with
      zero overlap and zero gap against the circular post.
    - In Preview Mesh: inner polyline traces the exact post_segments-gon boundary (exact chord
      intersections at v = +-half_width + all interior polygon vertices), sharing coincident
      faces with zero overlap and zero gap against the tessellated resonator cylinder.
    """

    cx: float
    cy: float
    r_post: float
    u_outer: float
    half_width: float
    z_min: float
    z_max: float
    outward_dir: Literal["+x", "-x", "+y", "-y"]
    post_segments: int = 20
    dxf_layer: str = "RESONATORS"
    dxf_emit: bool = True

    def mesh_points_xy(self) -> tuple[tuple[float, float], ...]:
        """Return CCW world-XY polygon whose inner boundary matches the resonator N-gon exactly."""
        k = max(8, int(self.post_segments))
        r = float(self.r_post)
        half_w = min(float(self.half_width), 0.96 * r)

        # Front half (u >= 0) of the regular k-gon in local (u, v) frame.
        # Because k=20 is divisible by 4, cardinal axes (+x,-x,+y,-y) align identically with phi_i = 2*pi*i/k.
        ring_uv = [
            (r * math.cos(2.0 * math.pi * i / k), r * math.sin(2.0 * math.pi * i / k))
            for i in range(k)
        ]

        def _intersect_v(v_tgt: float) -> float:
            for idx in range(k):
                u0, v0 = ring_uv[idx]
                u1, v1 = ring_uv[(idx + 1) % k]
                if max(u0, u1) < -1e-9:
                    continue
                if (v0 - 1e-12 <= v_tgt <= v1 + 1e-12) or (v1 - 1e-12 <= v_tgt <= v0 + 1e-12):
                    dv = v1 - v0
                    if abs(dv) < 1e-12:
                        u_hit = max(u0, u1)
                    else:
                        t = (v_tgt - v0) / dv
                        u_hit = u0 + t * (u1 - u0)
                    if u_hit >= -1e-9:
                        return u_hit
            return math.sqrt(max(0.0, r * r - v_tgt * v_tgt))

        u_bot = _intersect_v(-half_w)
        u_top = _intersect_v(half_w)
        interior = sorted(
            (
                (u_v, v_v)
                for u_v, v_v in ring_uv
                if u_v > 0.0 and (-half_w + 2e-5 < v_v < half_w - 2e-5)
            ),
            key=lambda p: p[1],
        )
        inner_uv = [(u_bot, -half_w), *interior, (u_top, half_w)]
        uv_poly = [(float(self.u_outer), -half_w), (float(self.u_outer), half_w), *reversed(inner_uv)]

        def _to_world(u_v: float, v_v: float) -> tuple[float, float]:
            if self.outward_dir == "+x":
                return (self.cx + u_v, self.cy + v_v)
            if self.outward_dir == "-x":
                return (self.cx - u_v, self.cy - v_v)
            if self.outward_dir == "+y":
                return (self.cx - v_v, self.cy + u_v)
            return (self.cx + v_v, self.cy - u_v)

        return tuple(_to_world(u_v, v_v) for u_v, v_v in uv_poly)

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        pts = self.mesh_points_xy()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return ((min(xs), min(ys), self.z_min), (max(xs), max(ys), self.z_max))


SolidPrimitive3D = (
    BoxPrimitive3D
    | PolygonPrismPrimitive3D
    | OrientedPrismPrimitive3D
    | CylinderPrimitive3D
    | RevolvedProfilePrimitive3D
    | AnnularCylinderPrimitive3D
    | ArcRootArmPrimitive3D
)


@dataclass(frozen=True)
class PartMesh3D:
    """Single physical CAD solid with exact primitives and closed triangulated mesh."""

    id: str
    name: str
    category: PartCategory
    material: str
    color: str
    opacity: float
    cutaway_hide: bool
    positions: list[float]
    normals: list[float]
    indices: list[int]
    primitives: tuple[SolidPrimitive3D, ...]
    bounds_mm: tuple[tuple[float, float, float], tuple[float, float, float]]

    @property
    def vertices(self) -> np.ndarray:
        """Return (N, 3) float64 array of mesh vertex coordinates in millimetres."""
        if not self.positions:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(self.positions, dtype=np.float64).reshape((-1, 3))

    @property
    def is_watertight(self) -> bool:
        """Return True when this part's triangulated mesh is a closed 2-manifold."""
        return verify_mesh_watertight(self.positions, self.indices)


@dataclass(frozen=True)
class Filter3DModel:
    """Complete parametric 3D filter assembly ready for Three.js, STEP AP214, and DXF."""

    filter_kind: FilterKind
    order: int
    parts: tuple[PartMesh3D, ...]
    bounding_box_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def bounding_box_min(self) -> tuple[float, float, float]:
        return self.bounding_box_mm[0]

    @property
    def bounding_box_max(self) -> tuple[float, float, float]:
        return self.bounding_box_mm[1]

    @property
    def is_watertight(self) -> bool:
        """Return True when every solid part in the assembly is a closed 2-manifold."""
        return bool(self.parts) and all(
            verify_mesh_watertight(part.positions, part.indices) for part in self.parts
        )


# ---------------------------------------------------------------------------
# 2D Polygon & Closed 2-Manifold Mesh Generation
# ---------------------------------------------------------------------------


def _polygon_signed_area_2d(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    area2 = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return 0.5 * area2


def _ensure_ccw_polygon_2d(pts: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    cleaned: list[tuple[float, float]] = []
    for p in pts:
        pt = (float(p[0]), float(p[1]))
        if not cleaned or math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 2e-5:
            cleaned.append(pt)
    if len(cleaned) >= 2 and math.hypot(
        cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]
    ) <= 2e-5:
        cleaned.pop()
    if len(cleaned) < 3:
        raise ValueError("Polygon prism requires at least 3 distinct 2D vertices.")
    if _polygon_signed_area_2d(cleaned) < 0.0:
        cleaned.reverse()
    return tuple(cleaned)


def _cross_2d(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_in_triangle_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> bool:
    eps = -1e-11
    c1 = _cross_2d(a, b, p)
    c2 = _cross_2d(b, c, p)
    c3 = _cross_2d(c, a, p)
    return c1 >= eps and c2 >= eps and c3 >= eps


def _triangulate_ccw_polygon_2d(
    pts: Sequence[tuple[float, float]],
) -> list[tuple[int, int, int]]:
    """Deterministic ear-clipping triangulation using only boundary vertices (zero T-junctions)."""
    n = len(pts)
    if n < 3:
        raise ValueError("Cannot triangulate fewer than 3 vertices.")
    if n == 3:
        return [(0, 1, 2)]

    avail = list(range(n))
    triangles: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = n * n + 8

    while len(avail) > 3 and guard < max_iters:
        guard += 1
        ear_found = False
        m = len(avail)
        for k in range(m):
            i_prev = avail[(k - 1) % m]
            i_curr = avail[k]
            i_next = avail[(k + 1) % m]
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            if _cross_2d(a, b, c) <= 1e-12:
                continue
            has_intruder = False
            for idx_other in avail:
                if idx_other in (i_prev, i_curr, i_next):
                    continue
                p_other = pts[idx_other]
                if _point_in_triangle_2d(p_other, a, b, c):
                    has_intruder = True
                    break
            if not has_intruder:
                triangles.append((i_prev, i_curr, i_next))
                avail.pop(k)
                ear_found = True
                break

        if not ear_found:
            for k in range(m):
                i_prev = avail[(k - 1) % m]
                i_curr = avail[k]
                i_next = avail[(k + 1) % m]
                if _cross_2d(pts[i_prev], pts[i_curr], pts[i_next]) > 0.0:
                    triangles.append((i_prev, i_curr, i_next))
                    avail.pop(k)
                    ear_found = True
                    break
            if not ear_found:
                raise ValueError("Self-intersecting or degenerate polygon encountered.")

    if len(avail) == 3:
        triangles.append((avail[0], avail[1], avail[2]))
    return triangles


def _mesh_oriented_prism(
    origin: tuple[float, float, float],
    axis: AxisName,
    pts_uv: Sequence[tuple[float, float]],
    w_min: float,
    w_max: float,
) -> tuple[list[float], list[float], list[int]]:
    """Generate closed 2-manifold triangle mesh for a right polygonal prism along ``axis``."""
    ccw = _ensure_ccw_polygon_2d(pts_uv)
    tris_2d = _triangulate_ccw_polygon_2d(ccw)
    m = len(ccw)
    e1, e2, e3 = _axis_basis(axis)
    ox, oy, oz = origin

    def _pt(u: float, v: float, w: float) -> tuple[float, float, float]:
        return (
            ox + u * e1[0] + v * e2[0] + w * e3[0],
            oy + u * e1[1] + v * e2[1] + w * e3[1],
            oz + u * e1[2] + v * e2[2] + w * e3[2],
        )

    def _dir(cu: float, cv: float, cw: float) -> tuple[float, float, float]:
        return (
            cu * e1[0] + cv * e2[0] + cw * e3[0],
            cu * e1[1] + cv * e2[1] + cw * e3[1],
            cu * e1[2] + cv * e2[2] + cw * e3[2],
        )

    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []

    # 1. Top cap (w = w_max, normal = +e3)
    n_top = _dir(0.0, 0.0, 1.0)
    top_offset = 0
    for u, v in ccw:
        positions.extend(_pt(u, v, w_max))
        normals.extend(n_top)
    for i0, i1, i2 in tris_2d:
        indices.extend([top_offset + i0, top_offset + i1, top_offset + i2])

    # 2. Bottom cap (w = w_min, normal = -e3, reversed winding for outward normal)
    n_bot = _dir(0.0, 0.0, -1.0)
    bot_offset = len(positions) // 3
    for u, v in ccw:
        positions.extend(_pt(u, v, w_min))
        normals.extend(n_bot)
    for i0, i1, i2 in tris_2d:
        indices.extend([bot_offset + i0, bot_offset + i2, bot_offset + i1])

    # 3. Side quads (exact shared corner coordinates with top & bottom caps)
    for i in range(m):
        j = (i + 1) % m
        u0, v0 = ccw[i]
        u1, v1 = ccw[j]
        du = u1 - u0
        dv = v1 - v0
        seg_len = math.hypot(du, dv)
        nu = dv / seg_len
        nv = -du / seg_len
        n_side = _dir(nu, nv, 0.0)

        base = len(positions) // 3
        positions.extend(_pt(u0, v0, w_min))
        positions.extend(_pt(u1, v1, w_min))
        positions.extend(_pt(u1, v1, w_max))
        positions.extend(_pt(u0, v0, w_max))
        normals.extend(n_side * 4)
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return positions, normals, indices


def _mesh_polygon_prism(
    pts_xy: Sequence[tuple[float, float]], z_min: float, z_max: float
) -> tuple[list[float], list[float], list[int]]:
    return _mesh_oriented_prism((0.0, 0.0, 0.0), "z", pts_xy, z_min, z_max)


def _mesh_box(box: BoxPrimitive3D) -> tuple[list[float], list[float], list[int]]:
    """Generate minimal 12-triangle / 6-quad closed 2-manifold box mesh."""
    x0, y0, z0 = float(box.x_min), float(box.y_min), float(box.z_min)
    x1, y1, z1 = float(box.x_max), float(box.y_max), float(box.z_max)
    quads: tuple[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ],
        ...,
    ] = (
        # +Z top, -Z bottom, -Y front, +Y back, -X left, +X right
        ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0)),
        ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (0.0, 0.0, -1.0)),
        ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0.0, -1.0, 0.0)),
        ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (0.0, 1.0, 0.0)),
        ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (-1.0, 0.0, 0.0)),
        ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (1.0, 0.0, 0.0)),
    )
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    for p0, p1, p2, p3, nrm in quads:
        base = len(positions) // 3
        positions.extend((*p0, *p1, *p2, *p3))
        normals.extend(nrm * 4)
        indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))
    return positions, normals, indices


def _mesh_cylinder(cyl: CylinderPrimitive3D) -> tuple[list[float], list[float], list[int]]:
    """Generate closed 2-manifold cylinder mesh with smooth radial normals and flat caps."""
    k = max(6, int(cyl.segments))
    e1, e2, e3 = _axis_basis(cyl.axis)
    ox, oy, oz = cyl.center_start
    r = cyl.radius
    L = cyl.length

    def _pt(u: float, v: float, w: float) -> tuple[float, float, float]:
        return (
            ox + u * e1[0] + v * e2[0] + w * e3[0],
            oy + u * e1[1] + v * e2[1] + w * e3[1],
            oz + u * e1[2] + v * e2[2] + w * e3[2],
        )

    def _dir(cu: float, cv: float, cw: float) -> tuple[float, float, float]:
        return (
            cu * e1[0] + cv * e2[0] + cw * e3[0],
            cu * e1[1] + cv * e2[1] + cw * e3[1],
            cu * e1[2] + cv * e2[2] + cw * e3[2],
        )

    unit_ring = [
        (math.cos(2.0 * math.pi * i / k), math.sin(2.0 * math.pi * i / k))
        for i in range(k)
    ]
    bot_ring = [_pt(r * cu, r * cv, 0.0) for cu, cv in unit_ring]
    top_ring = [_pt(r * cu, r * cv, L) for cu, cv in unit_ring]
    radial_normals = [_dir(cu, cv, 0.0) for cu, cv in unit_ring]

    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []

    # 1. Bottom cap fan (w = 0, outward normal = -e3)
    n_bot = _dir(0.0, 0.0, -1.0)
    bot_center_idx = 0
    c_bot = _pt(0.0, 0.0, 0.0)
    positions.extend(c_bot)
    normals.extend(n_bot)
    for p in bot_ring:
        positions.extend(p)
        normals.extend(n_bot)
    for i in range(k):
        j = (i + 1) % k
        indices.extend([bot_center_idx, 1 + j, 1 + i])

    # 2. Top cap fan (w = L, outward normal = +e3)
    n_top = _dir(0.0, 0.0, 1.0)
    top_center_idx = len(positions) // 3
    c_top = _pt(0.0, 0.0, L)
    positions.extend(c_top)
    normals.extend(n_top)
    for p in top_ring:
        positions.extend(p)
        normals.extend(n_top)
    for i in range(k):
        j = (i + 1) % k
        indices.extend([top_center_idx, top_center_idx + 1 + i, top_center_idx + 1 + j])

    # 3. Smooth cylindrical lateral shell (shared exact ring coordinates with caps)
    side_bot_base = len(positions) // 3
    for p, rn in zip(bot_ring, radial_normals, strict=True):
        positions.extend(p)
        normals.extend(rn)
    side_top_base = len(positions) // 3
    for p, rn in zip(top_ring, radial_normals, strict=True):
        positions.extend(p)
        normals.extend(rn)
    for i in range(k):
        j = (i + 1) % k
        bi = side_bot_base + i
        bj = side_bot_base + j
        ti = side_top_base + i
        tj = side_top_base + j
        indices.extend([bi, bj, tj, bi, tj, ti])

    return positions, normals, indices


def _mesh_revolved_profile(
    rev: RevolvedProfilePrimitive3D,
) -> tuple[list[float], list[float], list[int]]:
    """Generate closed 2-manifold mesh for a stepped/hollow solid of revolution."""
    prof = rev.profile_rw
    if len(prof) < 4:
        raise ValueError("RevolvedProfilePrimitive3D requires at least 4 meridian points.")
    if abs(prof[0][0]) > 1e-9 or abs(prof[-1][0]) > 1e-9:
        raise ValueError("RevolvedProfilePrimitive3D must start and end on r = 0.")

    k = max(8, int(rev.segments))
    e1, e2, e3 = _axis_basis(rev.axis)
    ox, oy, oz = rev.origin

    def _pt(u: float, v: float, w: float) -> tuple[float, float, float]:
        return (
            ox + u * e1[0] + v * e2[0] + w * e3[0],
            oy + u * e1[1] + v * e2[1] + w * e3[1],
            oz + u * e1[2] + v * e2[2] + w * e3[2],
        )

    def _dir(cu: float, cv: float, cw: float) -> tuple[float, float, float]:
        return (
            cu * e1[0] + cv * e2[0] + cw * e3[0],
            cu * e1[1] + cv * e2[1] + cw * e3[1],
            cu * e1[2] + cv * e2[2] + cw * e3[2],
        )

    unit_ring = [
        (math.cos(2.0 * math.pi * i / k), math.sin(2.0 * math.pi * i / k))
        for i in range(k)
    ]
    mid_rings = prof[1:-1]
    ring_pts = [
        [_pt(r_val * cu, r_val * cv, w_val) for cu, cv in unit_ring]
        for r_val, w_val in mid_rings
    ]

    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []

    # 1. Start cap fan from prof[0] = (0, w0) to ring_pts[0] (outward normal = -e3)
    n_start = _dir(0.0, 0.0, -1.0)
    c_start_idx = 0
    positions.extend(_pt(0.0, 0.0, prof[0][1]))
    normals.extend(n_start)
    for p in ring_pts[0]:
        positions.extend(p)
        normals.extend(n_start)
    for i in range(k):
        j = (i + 1) % k
        indices.extend([c_start_idx, 1 + j, 1 + i])

    # 2. Meridian strips between consecutive off-axis rings
    for s in range(len(mid_rings) - 1):
        r0, w0 = mid_rings[s]
        r1, w1 = mid_rings[s + 1]
        dr = r1 - r0
        dw = w1 - w0
        seg_len = math.hypot(dr, dw)
        if seg_len <= 1e-12:
            continue
        nr = dw / seg_len
        nw = -dr / seg_len
        ring_nrms = [_dir(nr * cu, nr * cv, nw) for cu, cv in unit_ring]

        base_a = len(positions) // 3
        for p, rn in zip(ring_pts[s], ring_nrms, strict=True):
            positions.extend(p)
            normals.extend(rn)
        base_b = len(positions) // 3
        for p, rn in zip(ring_pts[s + 1], ring_nrms, strict=True):
            positions.extend(p)
            normals.extend(rn)
        for i in range(k):
            j = (i + 1) % k
            ai = base_a + i
            aj = base_a + j
            bi = base_b + i
            bj = base_b + j
            indices.extend([ai, aj, bj, ai, bj, bi])

    # 3. End cap fan from ring_pts[-1] to prof[-1] = (0, w_end) (outward normal = +e3)
    n_end = _dir(0.0, 0.0, 1.0)
    c_end_idx = len(positions) // 3
    positions.extend(_pt(0.0, 0.0, prof[-1][1]))
    normals.extend(n_end)
    for p in ring_pts[-1]:
        positions.extend(p)
        normals.extend(n_end)
    for i in range(k):
        j = (i + 1) % k
        indices.extend([c_end_idx, c_end_idx + 1 + i, c_end_idx + 1 + j])

    return positions, normals, indices


def _mesh_annular_cylinder(
    ann: AnnularCylinderPrimitive3D,
) -> tuple[list[float], list[float], list[int]]:
    """Generate closed genus-1 2-manifold mesh for a hollow annular tube/bushing."""
    k = max(8, int(ann.segments))
    e1, e2, e3 = _axis_basis(ann.axis)
    ox, oy, oz = ann.center_start
    r_in = ann.r_inner
    r_out = ann.r_outer
    L = ann.length

    def _pt(u: float, v: float, w: float) -> tuple[float, float, float]:
        return (
            ox + u * e1[0] + v * e2[0] + w * e3[0],
            oy + u * e1[1] + v * e2[1] + w * e3[1],
            oz + u * e1[2] + v * e2[2] + w * e3[2],
        )

    def _dir(cu: float, cv: float, cw: float) -> tuple[float, float, float]:
        return (
            cu * e1[0] + cv * e2[0] + cw * e3[0],
            cu * e1[1] + cv * e2[1] + cw * e3[1],
            cu * e1[2] + cv * e2[2] + cw * e3[2],
        )

    unit_ring = [
        (math.cos(2.0 * math.pi * i / k), math.sin(2.0 * math.pi * i / k))
        for i in range(k)
    ]
    loop_rw = ((r_in, 0.0), (r_out, 0.0), (r_out, L), (r_in, L))
    rings = [[_pt(rv * cu, rv * cv, wv) for cu, cv in unit_ring] for rv, wv in loop_rw]

    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []

    for s in range(4):
        s_next = (s + 1) % 4
        r0, w0 = loop_rw[s]
        r1, w1 = loop_rw[s_next]
        dr = r1 - r0
        dw = w1 - w0
        seg_len = math.hypot(dr, dw)
        nr = dw / seg_len
        nw = -dr / seg_len
        ring_nrms = [_dir(nr * cu, nr * cv, nw) for cu, cv in unit_ring]

        base_a = len(positions) // 3
        for p, rn in zip(rings[s], ring_nrms, strict=True):
            positions.extend(p)
            normals.extend(rn)
        base_b = len(positions) // 3
        for p, rn in zip(rings[s_next], ring_nrms, strict=True):
            positions.extend(p)
            normals.extend(rn)
        for i in range(k):
            j = (i + 1) % k
            ai = base_a + i
            aj = base_a + j
            bi = base_b + i
            bj = base_b + j
            indices.extend([ai, aj, bj, ai, bj, bi])

    return positions, normals, indices


def _mesh_from_primitives(
    primitives: Sequence[SolidPrimitive3D],
) -> tuple[
    list[float],
    list[float],
    list[int],
    tuple[tuple[float, float, float], tuple[float, float, float]],
]:
    if not primitives:
        raise ValueError("PartMesh3D requires at least one SolidPrimitive3D.")

    all_pos: list[float] = []
    all_nrm: list[float] = []
    all_idx: list[int] = []
    mins: list[tuple[float, float, float]] = []
    maxs: list[tuple[float, float, float]] = []

    for prim in primitives:
        if isinstance(prim, BoxPrimitive3D):
            p, n, idx = _mesh_box(prim)
        elif isinstance(prim, PolygonPrismPrimitive3D):
            p, n, idx = _mesh_polygon_prism(prim.points_xy, prim.z_min, prim.z_max)
        elif isinstance(prim, OrientedPrismPrimitive3D):
            p, n, idx = _mesh_oriented_prism(
                prim.origin, prim.axis, prim.points_uv, prim.w_min, prim.w_max
            )
        elif isinstance(prim, CylinderPrimitive3D):
            p, n, idx = _mesh_cylinder(prim)
        elif isinstance(prim, RevolvedProfilePrimitive3D):
            p, n, idx = _mesh_revolved_profile(prim)
        elif isinstance(prim, AnnularCylinderPrimitive3D):
            p, n, idx = _mesh_annular_cylinder(prim)
        elif isinstance(prim, ArcRootArmPrimitive3D):
            p, n, idx = _mesh_polygon_prism(prim.mesh_points_xy(), prim.z_min, prim.z_max)
        else:
            raise TypeError(f"Unsupported primitive type: {type(prim)!r}")

        v_off = len(all_pos) // 3
        all_pos.extend(p)
        all_nrm.extend(n)
        all_idx.extend(v_off + k for k in idx)
        b_min, b_max = prim.bounds_mm
        mins.append(b_min)
        maxs.append(b_max)

    bbox_min = (
        min(b[0] for b in mins),
        min(b[1] for b in mins),
        min(b[2] for b in mins),
    )
    bbox_max = (
        max(b[0] for b in maxs),
        max(b[1] for b in maxs),
        max(b[2] for b in maxs),
    )
    return all_pos, all_nrm, all_idx, (bbox_min, bbox_max)


def _make_part(
    *,
    part_id: str,
    name: str,
    category: PartCategory,
    material: str,
    color: str,
    opacity: float = 1.0,
    cutaway_hide: bool = False,
    primitives: Sequence[SolidPrimitive3D],
) -> PartMesh3D:
    pos, nrm, idx, bounds = _mesh_from_primitives(primitives)
    return PartMesh3D(
        id=part_id,
        name=name,
        category=category,
        material=material,
        color=color,
        opacity=float(opacity),
        cutaway_hide=bool(cutaway_hide),
        positions=pos,
        normals=nrm,
        indices=idx,
        primitives=tuple(primitives),
        bounds_mm=bounds,
    )


def _compute_model_bbox(
    parts: Sequence[PartMesh3D],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if not parts:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    core_parts = [p for p in parts if p.category != "fastener"] or list(parts)
    return (
        (
            min(p.bounds_mm[0][0] for p in core_parts),
            min(p.bounds_mm[0][1] for p in core_parts),
            min(p.bounds_mm[0][2] for p in core_parts),
        ),
        (
            max(p.bounds_mm[1][0] for p in core_parts),
            max(p.bounds_mm[1][1] for p in core_parts),
            max(p.bounds_mm[1][2] for p in core_parts),
        ),
    )


# ---------------------------------------------------------------------------
# Mathematical Closed 2-Manifold Watertightness Verification
# ---------------------------------------------------------------------------


def verify_mesh_watertight(
    positions: Sequence[float] | np.ndarray,
    indices: Sequence[int] | np.ndarray,
    tol: float = 1e-6,
) -> bool:
    """Verify closed 2-manifold mesh topology after spatial vertex welding.

    Checks:
    1. Valid buffer lengths, finite vertex coordinates, and in-range triangle indices.
    2. Spatial vertex welding within ``tol`` (27-neighbor hash grid — zero cell-boundary splits).
    3. Non-degenerate triangles (3 distinct welded vertices and non-zero 3D area).
    4. Exact half-edge manifoldness: every directed half-edge ``(u, v)`` appears once and
       has an exact opposite twin ``(v, u)`` appearing once.
    5. Single-cycle vertex link around every welded vertex (no pinched non-manifold cones).
    6. Positive outward-oriented enclosed volume on every connected shell component.
    """
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be finite and positive.")

    pos_arr = np.asarray(positions, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int64)

    if pos_arr.ndim != 1 or pos_arr.size < 12 or pos_arr.size % 3 != 0:
        return False
    if idx_arr.ndim != 1 or idx_arr.size < 12 or idx_arr.size % 3 != 0:
        return False
    if not np.all(np.isfinite(pos_arr)):
        return False

    n_verts = pos_arr.size // 3
    if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n_verts:
        return False

    verts = pos_arr.reshape((n_verts, 3))
    inv_tol = 1.0 / tol
    tol_sq = tol * tol

    # Fast exact-coordinate collapse first (lossless, dist == 0), then exact
    # 27-neighbor spatial hash welding on the deduplicated vertex set.
    exact_verts, exact_inv = np.unique(verts, axis=0, return_inverse=True)
    n_exact = exact_verts.shape[0]
    if n_exact < 4:
        return False

    ex_coords = exact_verts.tolist()
    ex_cells = np.floor(exact_verts * inv_tol).astype(np.int64).tolist()
    buckets: dict[tuple[int, int, int], list[int]] = {}
    unique_coords: list[tuple[float, float, float]] = []
    exact_weld = [0] * n_exact

    for ei in range(n_exact):
        vx, vy, vz = ex_coords[ei]
        cx, cy, cz = ex_cells[ei]
        matched_id = -1
        for dx in (-1, 0, 1):
            nx = cx + dx
            for dy in (-1, 0, 1):
                ny = cy + dy
                for dz in (-1, 0, 1):
                    cand_list = buckets.get((nx, ny, cz + dz))
                    if not cand_list:
                        continue
                    for uid in cand_list:
                        ux, uy, uz = unique_coords[uid]
                        ddx = vx - ux
                        ddy = vy - uy
                        ddz = vz - uz
                        if ddx * ddx + ddy * ddy + ddz * ddz <= tol_sq:
                            matched_id = uid
                            break
                    if matched_id >= 0:
                        break
                if matched_id >= 0:
                    break
            if matched_id >= 0:
                break

        if matched_id < 0:
            matched_id = len(unique_coords)
            unique_coords.append((vx, vy, vz))
            key = (cx, cy, cz)
            cell_bucket = buckets.get(key)
            if cell_bucket is None:
                buckets[key] = [matched_id]
            else:
                cell_bucket.append(matched_id)
        exact_weld[ei] = matched_id

    n_u = len(unique_coords)
    if n_u < 4:
        return False

    exact_weld_arr = np.asarray(exact_weld, dtype=np.int64)
    weld_map = exact_weld_arr[exact_inv]
    u_verts = np.asarray(unique_coords, dtype=np.float64)
    tris = weld_map[idx_arr].reshape((-1, 3))
    n_tris = tris.shape[0]

    # Step 3: Vectorized non-degenerate vertex & 3D triangle area check
    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    if np.any((a == b) | (b == c) | (c == a)):
        return False

    p0 = u_verts[a]
    p1 = u_verts[b]
    p2 = u_verts[c]
    cross = np.cross(p1 - p0, p2 - p0)
    if np.any(np.einsum("ij,ij->i", cross, cross) <= 1e-24):
        return False

    # Step 4: Vectorized exact half-edge uniqueness & twin pairing
    he_u = np.concatenate((a, b, c))
    he_v = np.concatenate((b, c, a))
    he_tri = np.tile(np.arange(n_tris, dtype=np.int64), 3)
    keys = he_u * n_u + he_v
    sort_order = np.argsort(keys, kind="quicksort")
    keys_sorted = keys[sort_order]
    if np.any(keys_sorted[1:] == keys_sorted[:-1]):
        return False

    twins = he_v * n_u + he_u
    twin_pos = np.searchsorted(keys_sorted, twins)
    if np.any(twin_pos >= keys_sorted.size) or not np.array_equal(keys_sorted[twin_pos], twins):
        return False

    # Step 5: Single-cycle vertex link around every welded vertex (reject pinched vertices)
    vert_links: list[dict[int, int]] = [{} for _ in range(n_u)]
    a_list = a.tolist()
    b_list = b.tolist()
    c_list = c.tolist()
    for ti in range(n_tris):
        ua = a_list[ti]
        ub = b_list[ti]
        uc = c_list[ti]
        vert_links[ua][ub] = uc
        vert_links[ub][uc] = ua
        vert_links[uc][ua] = ub

    for link in vert_links:
        if not link:
            continue
        start_v = next(iter(link))
        curr = start_v
        steps = 0
        link_len = len(link)
        while True:
            nxt = link.get(curr)
            if nxt is None:
                return False
            curr = nxt
            steps += 1
            if curr == start_v:
                break
            if steps > link_len:
                return False
        if steps != link_len:
            return False

    # Step 6: Positive enclosed volume per connected shell component
    tri_vol6 = np.einsum("ij,ij->i", p0, np.cross(p1, p2)).tolist()
    opp_tris = he_tri[sort_order[twin_pos]].reshape((3, n_tris))
    opp0 = opp_tris[0].tolist()
    opp1 = opp_tris[1].tolist()
    opp2 = opp_tris[2].tolist()

    visited = bytearray(n_tris)
    for start_t in range(n_tris):
        if visited[start_t]:
            continue
        stack = [start_t]
        visited[start_t] = 1
        vol6 = 0.0
        while stack:
            ti = stack.pop()
            vol6 += tri_vol6[ti]
            t0 = opp0[ti]
            if not visited[t0]:
                visited[t0] = 1
                stack.append(t0)
            t1 = opp1[ti]
            if not visited[t1]:
                visited[t1] = 1
                stack.append(t1)
            t2 = opp2[ti]
            if not visited[t2]:
                visited[t2] = 1
                stack.append(t2)
        if vol6 <= 1e-12:
            return False

    return True

