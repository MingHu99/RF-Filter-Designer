"""ISO 10303-21 STEP AP214 Manifold Solid B-Rep and optional CadQuery STEP exporter.

Extracted from ``bridge_em.geometry_3d`` to keep STEP CAD serialization decoupled from 3D solid modeling.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    ArcRootArmPrimitive3D,
    AxisName,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PolygonPrismPrimitive3D,
    RevolvedProfilePrimitive3D,
    _axis_basis,
    _ensure_ccw_polygon_2d,
    _mesh_from_primitives,
)

_CQ_UNSET: Any = object()
_CQ_MODULE: Any = _CQ_UNSET


def _get_cadquery() -> Any | None:
    """Lazily import optional ``cadquery`` only when CadQuery STEP export is actually requested."""
    global _CQ_MODULE
    if _CQ_MODULE is _CQ_UNSET:
        try:
            import cadquery as cq  # type: ignore[import-not-found]
        except ImportError:
            _CQ_MODULE = None
        else:
            _CQ_MODULE = cq
    return _CQ_MODULE

# ---------------------------------------------------------------------------
# Export 1: ISO 10303-21 STEP AP214 Manifold Solid B-Rep Writer
# ---------------------------------------------------------------------------


def _fmt_step_float(val: float) -> str:
    clean = 0.0 if abs(val) < 1e-13 else float(val)
    text = f"{clean:.8f}".rstrip("0")
    if text.endswith("."):
        text += "0"
    return text


def _fmt_step_vec3(v: tuple[float, float, float]) -> str:
    return f"({_fmt_step_float(v[0])},{_fmt_step_float(v[1])},{_fmt_step_float(v[2])})"


def _escape_step_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "''")


def _orthonormal_plane_ref(
    normal: tuple[float, float, float],
    hint: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Return a unit reference vector strictly orthogonal to unit ``normal``."""
    nx, ny, nz = normal
    if hint is not None:
        hx, hy, hz = hint
        dot_nh = nx * hx + ny * hy + nz * hz
        rx = hx - dot_nh * nx
        ry = hy - dot_nh * ny
        rz = hz - dot_nh * nz
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        if rn > 1e-11:
            return (rx / rn, ry / rn, rz / rn)
    cx, cy, cz = (1.0, 0.0, 0.0) if abs(nx) < 0.9 else (0.0, 1.0, 0.0)
    dot_nc = nx * cx + ny * cy + nz * cz
    rx = cx - dot_nc * nx
    ry = cy - dot_nc * ny
    rz = cz - dot_nc * nz
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    return (rx / rn, ry / rn, rz / rn)


def _weld_solid_vertices(
    verts: np.ndarray, tol: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """Weld 3D vertex coordinates within ``tol`` mm using a 27-neighbor spatial hash grid."""
    n_verts = verts.shape[0]
    inv_tol = 1.0 / tol
    tol_sq = tol * tol
    buckets: dict[tuple[int, int, int], list[int]] = {}
    unique_coords: list[tuple[float, float, float]] = []
    weld_map = np.empty(n_verts, dtype=np.int64)

    for vi in range(n_verts):
        vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
        cx = math.floor(vx * inv_tol)
        cy = math.floor(vy * inv_tol)
        cz = math.floor(vz * inv_tol)
        matched_id = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    cand_list = buckets.get((cx + dx, cy + dy, cz + dz))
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
            buckets.setdefault((cx, cy, cz), []).append(matched_id)
        weld_map[vi] = matched_id

    return np.asarray(unique_coords, dtype=np.float64), weld_map


def _merge_coplanar_shell_faces(
    u_verts: np.ndarray,
    shell_tris: np.ndarray,
    *,
    plane_tol: float = 1e-5,
    normal_cos_tol: float = 1e-7,
) -> list[tuple[tuple[int, ...], tuple[float, float, float]]]:
    """Merge edge-adjacent coplanar triangles of a closed shell into polygonal faces.

    Simple planar patches without interior holes or pinched boundary vertices emit a single
    CCW outer boundary polygon loop; any holed or non-simple coplanar patch cleanly falls
    back to its constituent triangles so the resulting B-Rep shell remains 100% watertight.
    """
    m_tris = shell_tris.shape[0]
    normals = np.empty((m_tris, 3), dtype=np.float64)
    he_to_tri: dict[tuple[int, int], int] = {}

    for ti in range(m_tris):
        a, b, c = int(shell_tris[ti, 0]), int(shell_tris[ti, 1]), int(shell_tris[ti, 2])
        ab = u_verts[b] - u_verts[a]
        ac = u_verts[c] - u_verts[a]
        cr = np.cross(ab, ac)
        norm_cr = float(np.linalg.norm(cr))
        normals[ti] = cr / norm_cr if norm_cr > 1e-24 else np.array([0.0, 0.0, 1.0])
        he_to_tri[(a, b)] = ti
        he_to_tri[(b, c)] = ti
        he_to_tri[(c, a)] = ti

    visited = bytearray(m_tris)
    faces_out: list[tuple[tuple[int, ...], tuple[float, float, float]]] = []

    for seed in range(m_tris):
        if visited[seed]:
            continue
        visited[seed] = 1
        n_seed = normals[seed]
        p_seed = u_verts[int(shell_tris[seed, 0])]
        d_seed = float(np.dot(n_seed, p_seed))
        patch: list[int] = [seed]
        stack: list[int] = [seed]

        while stack:
            curr = stack.pop()
            ca, cb, cc = (
                int(shell_tris[curr, 0]),
                int(shell_tris[curr, 1]),
                int(shell_tris[curr, 2]),
            )
            for u, v in ((ca, cb), (cb, cc), (cc, ca)):
                nb = he_to_tri.get((v, u))
                if nb is None or visited[nb]:
                    continue
                if float(np.dot(n_seed, normals[nb])) < 1.0 - normal_cos_tol:
                    continue
                nb_a, nb_b, nb_c = (
                    int(shell_tris[nb, 0]),
                    int(shell_tris[nb, 1]),
                    int(shell_tris[nb, 2]),
                )
                if (
                    abs(float(np.dot(n_seed, u_verts[nb_a])) - d_seed) > plane_tol
                    or abs(float(np.dot(n_seed, u_verts[nb_b])) - d_seed) > plane_tol
                    or abs(float(np.dot(n_seed, u_verts[nb_c])) - d_seed) > plane_tol
                ):
                    continue
                visited[nb] = 1
                patch.append(nb)
                stack.append(nb)

        n_tuple = (float(n_seed[0]), float(n_seed[1]), float(n_seed[2]))
        if len(patch) == 1:
            t0 = patch[0]
            faces_out.append(
                (
                    (int(shell_tris[t0, 0]), int(shell_tris[t0, 1]), int(shell_tris[t0, 2])),
                    n_tuple,
                )
            )
            continue

        patch_hes: set[tuple[int, int]] = set()
        for ti in patch:
            ta, tb, tc = int(shell_tris[ti, 0]), int(shell_tris[ti, 1]), int(shell_tris[ti, 2])
            patch_hes.add((ta, tb))
            patch_hes.add((tb, tc))
            patch_hes.add((tc, ta))

        boundary_hes = [(u, v) for (u, v) in patch_hes if (v, u) not in patch_hes]
        next_v: dict[int, int] = {}
        in_deg: dict[int, int] = {}
        simple_ok = len(boundary_hes) >= 3
        if simple_ok:
            for u, v in boundary_hes:
                if u in next_v or in_deg.get(v, 0) >= 1:
                    simple_ok = False
                    break
                next_v[u] = v
                in_deg[v] = 1

        loop: list[int] = []
        if simple_ok:
            start_v = boundary_hes[0][0]
            curr_v = start_v
            for _ in range(len(boundary_hes) + 1):
                loop.append(curr_v)
                nxt_v = next_v.get(curr_v)
                if nxt_v is None:
                    simple_ok = False
                    break
                curr_v = nxt_v
                if curr_v == start_v:
                    break
            if curr_v != start_v or len(loop) != len(boundary_hes):
                simple_ok = False

        if simple_ok:
            # Verify positive signed projected area along outward normal via Newell's formula
            p0 = u_verts[loop[0]]
            area_vec = np.zeros(3, dtype=np.float64)
            m_loop = len(loop)
            for k in range(1, m_loop - 1):
                d1 = u_verts[loop[k]] - p0
                d2 = u_verts[loop[k + 1]] - p0
                area_vec += np.cross(d1, d2)
            proj_area2 = float(np.dot(area_vec, n_seed))
            if proj_area2 > 1e-14:
                n_len = float(np.linalg.norm(area_vec))
                unit_n = (
                    (float(area_vec[0] / n_len), float(area_vec[1] / n_len), float(area_vec[2] / n_len))
                    if n_len > 1e-14
                    else n_tuple
                )
                faces_out.append((tuple(loop), unit_n))
                continue

        # Fallback for holed or non-simple planar patches: emit constituent triangles cleanly
        for ti in patch:
            nt = normals[ti]
            faces_out.append(
                (
                    (int(shell_tris[ti, 0]), int(shell_tris[ti, 1]), int(shell_tris[ti, 2])),
                    (float(nt[0]), float(nt[1]), float(nt[2])),
                )
            )

    return faces_out


class _StepAP214Builder:
    """Deterministic zero-dependency ISO 10303-21 STEP AP214 B-Rep writer."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._next_id: int = 1
        self._dir_cache: dict[tuple[int, int, int], int] = {}
        self._vec_cache: dict[int, int] = {}

    def add(self, body: str) -> int:
        eid = self._next_id
        self._next_id += 1
        self._lines.append(f"#{eid} = {body};")
        return eid

    def add_point(self, pt: tuple[float, float, float]) -> int:
        return self.add(f"CARTESIAN_POINT('',{_fmt_step_vec3(pt)})")

    def add_direction(self, d: tuple[float, float, float]) -> int:
        norm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        unit = (d[0] / norm, d[1] / norm, d[2] / norm)
        key = (round(unit[0] * 1e9), round(unit[1] * 1e9), round(unit[2] * 1e9))
        cached = self._dir_cache.get(key)
        if cached is not None:
            return cached
        did = self.add(f"DIRECTION('',{_fmt_step_vec3(unit)})")
        self._dir_cache[key] = did
        return did

    def add_unit_vector(self, d: tuple[float, float, float]) -> int:
        d_id = self.add_direction(d)
        cached = self._vec_cache.get(d_id)
        if cached is not None:
            return cached
        vid = self.add(f"VECTOR('',#{d_id},1.0)")
        self._vec_cache[d_id] = vid
        return vid

    def add_axis2_placement(
        self,
        pt_id: int,
        axis_dir: tuple[float, float, float],
        ref_dir: tuple[float, float, float],
    ) -> int:
        n_norm = math.sqrt(
            axis_dir[0] * axis_dir[0] + axis_dir[1] * axis_dir[1] + axis_dir[2] * axis_dir[2]
        )
        unit_n = (axis_dir[0] / n_norm, axis_dir[1] / n_norm, axis_dir[2] / n_norm)
        unit_r = _orthonormal_plane_ref(unit_n, ref_dir)
        n_id = self.add_direction(unit_n)
        r_id = self.add_direction(unit_r)
        return self.add(f"AXIS2_PLACEMENT_3D('',#{pt_id},#{n_id},#{r_id})")

    def add_plane_at_point(
        self,
        pt_id: int,
        normal: tuple[float, float, float],
        ref_dir: tuple[float, float, float],
    ) -> int:
        ax_id = self.add_axis2_placement(pt_id, normal, ref_dir)
        return self.add(f"PLANE('',#{ax_id})")

    def add_line_edge_from_verts(
        self,
        v_start: int,
        pt_start_id: int,
        p_start: tuple[float, float, float],
        v_end: int,
        p_end: tuple[float, float, float],
    ) -> int:
        dx = p_end[0] - p_start[0]
        dy = p_end[1] - p_start[1]
        dz = p_end[2] - p_start[2]
        vec_id = self.add_unit_vector((dx, dy, dz))
        line_id = self.add(f"LINE('',#{pt_start_id},#{vec_id})")
        return self.add(f"EDGE_CURVE('',#{v_start},#{v_end},#{line_id},.T.)")

    def add_mesh_manifold_solids(
        self,
        *,
        name: str,
        positions: Sequence[float],
        indices: Sequence[int],
        tol: float = 1e-5,
    ) -> list[int]:
        """Emit coplanar-merged watertight MANIFOLD_SOLID_BREP(s) from triangulated PartMesh3D."""
        verts_raw = np.asarray(positions, dtype=np.float64).reshape((-1, 3))
        idx_raw = np.asarray(indices, dtype=np.int64).reshape((-1, 3))
        u_verts, weld_map = _weld_solid_vertices(verts_raw, tol=tol)
        welded_tris = weld_map[idx_raw]

        valid_rows: list[tuple[int, int, int]] = []
        he_to_tri: dict[tuple[int, int], int] = {}
        for row in welded_tris:
            a, b, c = int(row[0]), int(row[1]), int(row[2])
            if a == b or b == c or c == a:
                continue
            cr = np.cross(u_verts[b] - u_verts[a], u_verts[c] - u_verts[a])
            if float(np.dot(cr, cr)) <= 1e-24:
                continue
            t_idx = len(valid_rows)
            valid_rows.append((a, b, c))
            he_to_tri[(a, b)] = t_idx
            he_to_tri[(b, c)] = t_idx
            he_to_tri[(c, a)] = t_idx

        n_tris = len(valid_rows)
        tris_arr = np.asarray(valid_rows, dtype=np.int64)
        comp_vis = bytearray(n_tris)
        components: list[np.ndarray] = []
        for s_idx in range(n_tris):
            if comp_vis[s_idx]:
                continue
            comp_vis[s_idx] = 1
            comp_list = [s_idx]
            stack = [s_idx]
            while stack:
                ti = stack.pop()
                ta, tb, tc = valid_rows[ti]
                for u, v in ((ta, tb), (tb, tc), (tc, ta)):
                    opp = he_to_tri.get((v, u))
                    if opp is not None and not comp_vis[opp]:
                        comp_vis[opp] = 1
                        comp_list.append(opp)
                        stack.append(opp)
            components.append(tris_arr[comp_list])

        solid_ids: list[int] = []
        for c_idx, shell_tris in enumerate(components):
            merged_faces = _merge_coplanar_shell_faces(u_verts, shell_tris, plane_tol=tol)

            # Deduplicate CARTESIAN_POINT & VERTEX_POINT per solid within 1e-5 mm
            pt_ids: dict[int, int] = {}
            vert_ids: dict[int, int] = {}
            for loop, _ in merged_faces:
                for vi in loop:
                    if vi not in vert_ids:
                        pt = (float(u_verts[vi, 0]), float(u_verts[vi, 1]), float(u_verts[vi, 2]))
                        pid = self.add_point(pt)
                        pt_ids[vi] = pid
                        vert_ids[vi] = self.add(f"VERTEX_POINT('',#{pid})")

            # Deduplicate shared undirected EDGE_CURVE entities & coplanar PLANE surfaces per solid
            edge_cache: dict[tuple[int, int], int] = {}
            plane_cache: dict[tuple[int, int], int] = {}
            face_ids: list[int] = []

            for loop, normal in merged_faces:
                m_l = len(loop)
                oes: list[int] = []
                for k in range(m_l):
                    u = loop[k]
                    v = loop[(k + 1) % m_l]
                    u_min, u_max = (u, v) if u < v else (v, u)
                    ec_id = edge_cache.get((u_min, u_max))
                    if ec_id is None:
                        p_u = (
                            float(u_verts[u_min, 0]),
                            float(u_verts[u_min, 1]),
                            float(u_verts[u_min, 2]),
                        )
                        p_v = (
                            float(u_verts[u_max, 0]),
                            float(u_verts[u_max, 1]),
                            float(u_verts[u_max, 2]),
                        )
                        ec_id = self.add_line_edge_from_verts(
                            vert_ids[u_min], pt_ids[u_min], p_u, vert_ids[u_max], p_v
                        )
                        edge_cache[(u_min, u_max)] = ec_id
                    sense = ".T." if u < v else ".F."
                    oes.append(self.add(f"ORIENTED_EDGE('',*,*,#{ec_id},{sense})"))
                loop_id = self.add(f"EDGE_LOOP('',({','.join(f'#{oe}' for oe in oes)}))")
                bound_id = self.add(f"FACE_OUTER_BOUND('',#{loop_id},.T.)")

                v0, v1 = loop[0], loop[1]
                p0 = u_verts[v0]
                p1 = u_verts[v1]
                n_id = self.add_direction(normal)
                offset_key = round(
                    (normal[0] * float(p0[0]) + normal[1] * float(p0[1]) + normal[2] * float(p0[2]))
                    * 1e5
                )
                plane_id = plane_cache.get((n_id, offset_key))
                if plane_id is None:
                    hint = (float(p1[0] - p0[0]), float(p1[1] - p0[1]), float(p1[2] - p0[2]))
                    plane_id = self.add_plane_at_point(pt_ids[v0], normal, hint)
                    plane_cache[(n_id, offset_key)] = plane_id

                face_ids.append(self.add(f"ADVANCED_FACE('',(#{bound_id}),#{plane_id},.T.)"))

            shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in face_ids)}))")
            comp_name = name if len(components) == 1 else f"{name}_{c_idx + 1}"
            safe_name = _escape_step_str(comp_name)
            solid_ids.append(self.add(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id})"))

        return solid_ids

    def _add_split_circle_ring(
        self,
        center: tuple[float, float, float],
        e1: tuple[float, float, float],
        e3: tuple[float, float, float],
        radius: float,
    ) -> tuple[int, int, int, tuple[float, float, float], int, int, tuple[float, float, float], int, int]:
        """Create 2-arc 180-degree analytic CIRCLE ring (zero periodic self-loop edges)."""
        c_pt_id = self.add_point(center)
        ax_id = self.add_axis2_placement(c_pt_id, e3, e1)
        circ_id = self.add(f"CIRCLE('',#{ax_id},{_fmt_step_float(radius)})")
        p0 = (
            center[0] + radius * e1[0],
            center[1] + radius * e1[1],
            center[2] + radius * e1[2],
        )
        ppi = (
            center[0] - radius * e1[0],
            center[1] - radius * e1[1],
            center[2] - radius * e1[2],
        )
        pt0_id = self.add_point(p0)
        v0_id = self.add(f"VERTEX_POINT('',#{pt0_id})")
        ptpi_id = self.add_point(ppi)
        vpi_id = self.add(f"VERTEX_POINT('',#{ptpi_id})")
        ec_pos = self.add(f"EDGE_CURVE('',#{v0_id},#{vpi_id},#{circ_id},.T.)")
        ec_neg = self.add(f"EDGE_CURVE('',#{vpi_id},#{v0_id},#{circ_id},.T.)")
        return c_pt_id, pt0_id, v0_id, p0, ptpi_id, vpi_id, ppi, ec_pos, ec_neg

    def _add_cylindrical_band_faces(
        self,
        *,
        c_pt_id: int,
        e1: tuple[float, float, float],
        e3: tuple[float, float, float],
        radius: float,
        ring_bot: tuple[int, int, int, tuple[float, float, float], int, int, tuple[float, float, float], int, int],
        ring_top: tuple[int, int, int, tuple[float, float, float], int, int, tuple[float, float, float], int, int],
        outward: bool = True,
    ) -> list[int]:
        """Emit 2 non-periodic 180-degree CYLINDRICAL_SURFACE faces between two coaxial rings."""
        _, pt_b0, v_b0, p_b0, pt_bpi, v_bpi, p_bpi, ec_b_pos, ec_b_neg = ring_bot
        _, _, v_t0, p_t0, _, v_tpi, p_tpi, ec_t_pos, ec_t_neg = ring_top

        ec_s0 = self.add_line_edge_from_verts(v_b0, pt_b0, p_b0, v_t0, p_t0)
        ec_spi = self.add_line_edge_from_verts(v_bpi, pt_bpi, p_bpi, v_tpi, p_tpi)

        cyl_ax = self.add_axis2_placement(c_pt_id, e3, e1)
        cyl_surf = self.add(f"CYLINDRICAL_SURFACE('',#{cyl_ax},{_fmt_step_float(radius)})")

        if outward:
            oes_1 = (
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_pos},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_spi},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_pos},.F.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_s0},.F.)"),
            )
            oes_2 = (
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_neg},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_s0},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_neg},.F.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_spi},.F.)"),
            )
            sense = ".T."
        else:
            oes_1 = (
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_s0},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_pos},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_spi},.F.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_pos},.F.)"),
            )
            oes_2 = (
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_spi},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_neg},.T.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_s0},.F.)"),
                self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_neg},.F.)"),
            )
            sense = ".F."

        faces: list[int] = []
        for oes in (oes_1, oes_2):
            lp = self.add(f"EDGE_LOOP('',({','.join(f'#{oe}' for oe in oes)}))")
            bd = self.add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
            faces.append(self.add(f"ADVANCED_FACE('',(#{bd}),#{cyl_surf},{sense})"))
        return faces

    def add_analytic_cylinder_solid(
        self,
        *,
        name: str,
        origin: tuple[float, float, float],
        axis: AxisName,
        radius: float,
        length: float,
    ) -> int:
        """Emit an exact analytic CYLINDRICAL_SURFACE + CIRCLE + PLANE MANIFOLD_SOLID_BREP."""
        e1, _e2, e3 = _axis_basis(axis)
        neg_e3 = (-e3[0], -e3[1], -e3[2])
        c0 = origin
        c1 = (
            origin[0] + length * e3[0],
            origin[1] + length * e3[1],
            origin[2] + length * e3[2],
        )
        ring_bot = self._add_split_circle_ring(c0, e1, e3, radius)
        ring_top = self._add_split_circle_ring(c1, e1, e3, radius)

        c0_pt, _, _, _, _, _, _, ec_b_pos, ec_b_neg = ring_bot
        c1_pt, _, _, _, _, _, _, ec_t_pos, ec_t_neg = ring_top

        faces: list[int] = []

        # Bottom planar disk (outward normal = -e3)
        bot_oes = (
            self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_neg},.F.)"),
            self.add(f"ORIENTED_EDGE('',*,*,#{ec_b_pos},.F.)"),
        )
        bot_lp = self.add(f"EDGE_LOOP('',(#{bot_oes[0]},#{bot_oes[1]}))")
        bot_bd = self.add(f"FACE_OUTER_BOUND('',#{bot_lp},.T.)")
        bot_pl = self.add_plane_at_point(c0_pt, neg_e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{bot_bd}),#{bot_pl},.T.)"))

        # Top planar disk (outward normal = +e3)
        top_oes = (
            self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_pos},.T.)"),
            self.add(f"ORIENTED_EDGE('',*,*,#{ec_t_neg},.T.)"),
        )
        top_lp = self.add(f"EDGE_LOOP('',(#{top_oes[0]},#{top_oes[1]}))")
        top_bd = self.add(f"FACE_OUTER_BOUND('',#{top_lp},.T.)")
        top_pl = self.add_plane_at_point(c1_pt, e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{top_bd}),#{top_pl},.T.)"))

        # Lateral cylindrical shell
        faces.extend(
            self._add_cylindrical_band_faces(
                c_pt_id=c0_pt,
                e1=e1,
                e3=e3,
                radius=radius,
                ring_bot=ring_bot,
                ring_top=ring_top,
                outward=True,
            )
        )

        shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        safe_name = _escape_step_str(name)
        return self.add(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id})")

    def add_analytic_box_solid(
        self,
        *,
        name: str,
        x_min: float,
        y_min: float,
        z_min: float,
        x_max: float,
        y_max: float,
        z_max: float,
    ) -> int:
        """Emit an exact 6-face rectangular PLANE MANIFOLD_SOLID_BREP (V=8, E=12, F=6, zero diagonal facets)."""
        coords = (
            (x_min, y_min, z_min),
            (x_max, y_min, z_min),
            (x_max, y_max, z_min),
            (x_min, y_max, z_min),
            (x_min, y_min, z_max),
            (x_max, y_min, z_max),
            (x_max, y_max, z_max),
            (x_min, y_max, z_max),
        )
        pt_ids = [self.add_point(c) for c in coords]
        v_ids = [self.add(f"VERTEX_POINT('',#{pid})") for pid in pt_ids]

        edge_cache: dict[tuple[int, int], int] = {}

        def _get_oe(i: int, j: int) -> int:
            if (i, j) in edge_cache:
                return self.add(f"ORIENTED_EDGE('',*,*,#{edge_cache[(i, j)]},.T.)")
            if (j, i) in edge_cache:
                return self.add(f"ORIENTED_EDGE('',*,*,#{edge_cache[(j, i)]},.F.)")
            ec = self.add_line_edge_from_verts(v_ids[i], pt_ids[i], coords[i], v_ids[j], coords[j])
            edge_cache[(i, j)] = ec
            return self.add(f"ORIENTED_EDGE('',*,*,#{ec},.T.)")

        face_defs: tuple[tuple[tuple[int, int, int, int], tuple[float, float, float], tuple[float, float, float]], ...] = (
            ((0, 3, 2, 1), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),  # Bottom -Z
            ((4, 5, 6, 7), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),   # Top +Z
            ((0, 1, 5, 4), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)),  # Front -Y
            ((2, 3, 7, 6), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),  # Back +Y
            ((3, 0, 4, 7), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)), # Left -X
            ((1, 2, 6, 5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),   # Right +X
        )
        faces: list[int] = []
        for quad, normal, ref_dir in face_defs:
            oes = [
                _get_oe(quad[0], quad[1]),
                _get_oe(quad[1], quad[2]),
                _get_oe(quad[2], quad[3]),
                _get_oe(quad[3], quad[0]),
            ]
            lp = self.add(f"EDGE_LOOP('',({','.join(f'#{oe}' for oe in oes)}))")
            bd = self.add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
            pl = self.add_plane_at_point(pt_ids[quad[0]], normal, ref_dir)
            faces.append(self.add(f"ADVANCED_FACE('',(#{bd}),#{pl},.T.)"))

        shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        return self.add(f"MANIFOLD_SOLID_BREP('{_escape_step_str(name)}',#{shell_id})")

    def add_analytic_annular_solid(
        self,
        *,
        name: str,
        origin: tuple[float, float, float],
        axis: AxisName,
        r_inner: float,
        r_outer: float,
        length: float,
    ) -> int:
        """Emit an exact analytic hollow annular cylinder MANIFOLD_SOLID_BREP."""
        e1, _e2, e3 = _axis_basis(axis)
        neg_e3 = (-e3[0], -e3[1], -e3[2])
        c0 = origin
        c1 = (
            origin[0] + length * e3[0],
            origin[1] + length * e3[1],
            origin[2] + length * e3[2],
        )
        ring_b_out = self._add_split_circle_ring(c0, e1, e3, r_outer)
        ring_t_out = self._add_split_circle_ring(c1, e1, e3, r_outer)
        ring_b_in = self._add_split_circle_ring(c0, e1, e3, r_inner)
        ring_t_in = self._add_split_circle_ring(c1, e1, e3, r_inner)

        c0_pt_out, _, _, _, _, _, _, ec_bo_pos, ec_bo_neg = ring_b_out
        c1_pt_out, _, _, _, _, _, _, ec_to_pos, ec_to_neg = ring_t_out
        c0_pt_in, _, _, _, _, _, _, ec_bi_pos, ec_bi_neg = ring_b_in
        _, _, _, _, _, _, _, ec_ti_pos, ec_ti_neg = ring_t_in

        faces: list[int] = []

        # Bottom annular plane (outward normal = -e3)
        bo_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_bo_neg},.F.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_bo_pos},.F.)')}))"
        )
        bi_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_bi_pos},.T.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_bi_neg},.T.)')}))"
        )
        b_out_bd = self.add(f"FACE_OUTER_BOUND('',#{bo_lp},.T.)")
        b_in_bd = self.add(f"FACE_BOUND('',#{bi_lp},.T.)")
        b_pl = self.add_plane_at_point(c0_pt_out, neg_e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{b_out_bd},#{b_in_bd}),#{b_pl},.T.)"))

        # Top annular plane (outward normal = +e3)
        to_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_to_pos},.T.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_to_neg},.T.)')}))"
        )
        ti_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_ti_neg},.F.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_ti_pos},.F.)')}))"
        )
        t_out_bd = self.add(f"FACE_OUTER_BOUND('',#{to_lp},.T.)")
        t_in_bd = self.add(f"FACE_BOUND('',#{ti_lp},.T.)")
        t_pl = self.add_plane_at_point(c1_pt_out, e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{t_out_bd},#{t_in_bd}),#{t_pl},.T.)"))

        # Outer & inner cylindrical walls
        faces.extend(
            self._add_cylindrical_band_faces(
                c_pt_id=c0_pt_out,
                e1=e1,
                e3=e3,
                radius=r_outer,
                ring_bot=ring_b_out,
                ring_top=ring_t_out,
                outward=True,
            )
        )
        faces.extend(
            self._add_cylindrical_band_faces(
                c_pt_id=c0_pt_in,
                e1=e1,
                e3=e3,
                radius=r_inner,
                ring_bot=ring_b_in,
                ring_top=ring_t_in,
                outward=False,
            )
        )

        shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        safe_name = _escape_step_str(name)
        return self.add(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id})")

    def add_analytic_stepped_revolved_solid(
        self,
        *,
        name: str,
        origin: tuple[float, float, float],
        axis: AxisName,
        profile_rw: Sequence[tuple[float, float]],
    ) -> int | None:
        """Emit exact analytic stepped-cylinder B-Rep when meridian profile is orthogonal."""
        if len(profile_rw) < 4 or abs(profile_rw[0][0]) > 1e-9 or abs(profile_rw[-1][0]) > 1e-9:
            return None

        mid_rw: list[tuple[float, float]] = []
        for r_v, w_v in profile_rw[1:-1]:
            rf, wf = float(r_v), float(w_v)
            if rf <= 1e-7:
                return None
            if mid_rw and math.hypot(rf - mid_rw[-1][0], wf - mid_rw[-1][1]) <= 1e-9:
                continue
            mid_rw.append((rf, wf))

        if len(mid_rw) < 2:
            return None
        if abs(mid_rw[0][1] - float(profile_rw[0][1])) > 1e-9:
            return None
        if abs(mid_rw[-1][1] - float(profile_rw[-1][1])) > 1e-9:
            return None

        for s in range(len(mid_rw) - 1):
            dr = mid_rw[s + 1][0] - mid_rw[s][0]
            dw = mid_rw[s + 1][1] - mid_rw[s][1]
            if dw < -1e-9:
                return None
            if abs(dr) > 1e-9 and abs(dw) > 1e-9:
                return None

        e1, _e2, e3 = _axis_basis(axis)
        neg_e3 = (-e3[0], -e3[1], -e3[2])
        rings = [
            self._add_split_circle_ring(
                (
                    origin[0] + wv * e3[0],
                    origin[1] + wv * e3[1],
                    origin[2] + wv * e3[2],
                ),
                e1,
                e3,
                rv,
            )
            for rv, wv in mid_rw
        ]

        faces: list[int] = []

        # 1. Start planar disk cap (outward normal = -e3)
        c0_pt, _, _, _, _, _, _, ec0_pos, ec0_neg = rings[0]
        s_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec0_neg},.F.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec0_pos},.F.)')}))"
        )
        s_bd = self.add(f"FACE_OUTER_BOUND('',#{s_lp},.T.)")
        s_pl = self.add_plane_at_point(c0_pt, neg_e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{s_bd}),#{s_pl},.T.)"))

        # 2. Orthogonal cylindrical bands & annular step faces
        for s in range(len(mid_rw) - 1):
            r0, _w0 = mid_rw[s]
            r1, _w1 = mid_rw[s + 1]
            if abs(r1 - r0) <= 1e-9:
                faces.extend(
                    self._add_cylindrical_band_faces(
                        c_pt_id=rings[s][0],
                        e1=e1,
                        e3=e3,
                        radius=r0,
                        ring_bot=rings[s],
                        ring_top=rings[s + 1],
                        outward=True,
                    )
                )
            elif r1 > r0:
                # Expanding step at w = w0 -> outward normal = -e3
                cs_pt, _, _, _, _, _, _, ec_in_pos, ec_in_neg = rings[s]
                _, _, _, _, _, _, _, ec_out_pos, ec_out_neg = rings[s + 1]
                out_lp = self.add(
                    f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_out_neg},.F.)')},"
                    f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_out_pos},.F.)')}))"
                )
                in_lp = self.add(
                    f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_in_pos},.T.)')},"
                    f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_in_neg},.T.)')}))"
                )
                out_bd = self.add(f"FACE_OUTER_BOUND('',#{out_lp},.T.)")
                in_bd = self.add(f"FACE_BOUND('',#{in_lp},.T.)")
                pl_id = self.add_plane_at_point(cs_pt, neg_e3, e1)
                faces.append(self.add(f"ADVANCED_FACE('',(#{out_bd},#{in_bd}),#{pl_id},.T.)"))
            else:
                # Contracting step at w = w0 -> outward normal = +e3
                cs_pt, _, _, _, _, _, _, ec_out_pos, ec_out_neg = rings[s]
                _, _, _, _, _, _, _, ec_in_pos, ec_in_neg = rings[s + 1]
                out_lp = self.add(
                    f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_out_pos},.T.)')},"
                    f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_out_neg},.T.)')}))"
                )
                in_lp = self.add(
                    f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_in_neg},.F.)')},"
                    f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ec_in_pos},.F.)')}))"
                )
                out_bd = self.add(f"FACE_OUTER_BOUND('',#{out_lp},.T.)")
                in_bd = self.add(f"FACE_BOUND('',#{in_lp},.T.)")
                pl_id = self.add_plane_at_point(cs_pt, e3, e1)
                faces.append(self.add(f"ADVANCED_FACE('',(#{out_bd},#{in_bd}),#{pl_id},.T.)"))

        # 3. End planar disk cap (outward normal = +e3)
        ce_pt, _, _, _, _, _, _, ece_pos, ece_neg = rings[-1]
        e_lp = self.add(
            f"EDGE_LOOP('',(#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ece_pos},.T.)')},"
            f"#{self.add(f'ORIENTED_EDGE(\'\',*,*,#{ece_neg},.T.)')}))"
        )
        e_bd = self.add(f"FACE_OUTER_BOUND('',#{e_lp},.T.)")
        e_pl = self.add_plane_at_point(ce_pt, e3, e1)
        faces.append(self.add(f"ADVANCED_FACE('',(#{e_bd}),#{e_pl},.T.)"))

        shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        safe_name = _escape_step_str(name)
        return self.add(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id})")

    def add_analytic_arc_root_arm_solid(
        self,
        *,
        name: str,
        prim: ArcRootArmPrimitive3D,
    ) -> int:
        """Emit an exact 6-face analytic MANIFOLD_SOLID_BREP with a CYLINDRICAL_SURFACE inner saddle."""
        r = float(prim.r_post)
        half_w = min(float(prim.half_width), 0.96 * r)
        u_c = math.sqrt(max(0.0, r * r - half_w * half_w))
        u_out = float(prim.u_outer)
        z0 = float(prim.z_min)
        z1 = float(prim.z_max)

        if prim.outward_dir == "+x":
            eu, ev = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        elif prim.outward_dir == "-x":
            eu, ev = (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
        elif prim.outward_dir == "+y":
            eu, ev = (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)
        else:
            eu, ev = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)
        ez = (0.0, 0.0, 1.0)
        neg_ez = (0.0, 0.0, -1.0)
        neg_eu = (-eu[0], -eu[1], -eu[2])
        neg_ev = (-ev[0], -ev[1], -ev[2])

        def _pt3(u_v: float, v_v: float, z_v: float) -> tuple[float, float, float]:
            return (
                prim.cx + u_v * eu[0] + v_v * ev[0],
                prim.cy + u_v * eu[1] + v_v * ev[1],
                z_v,
            )

        b_coords = (
            _pt3(u_out, -half_w, z0),
            _pt3(u_out, half_w, z0),
            _pt3(u_c, half_w, z0),
            _pt3(u_c, -half_w, z0),
        )
        t_coords = (
            _pt3(u_out, -half_w, z1),
            _pt3(u_out, half_w, z1),
            _pt3(u_c, half_w, z1),
            _pt3(u_c, -half_w, z1),
        )
        b_pt_ids = [self.add_point(c) for c in b_coords]
        t_pt_ids = [self.add_point(c) for c in t_coords]
        b_verts = [self.add(f"VERTEX_POINT('',#{pid})") for pid in b_pt_ids]
        t_verts = [self.add(f"VERTEX_POINT('',#{pid})") for pid in t_pt_ids]

        # Analytic circles & cylindrical surface centered on resonator post axis
        c_bot_pt = self.add_point((prim.cx, prim.cy, z0))
        c_top_pt = self.add_point((prim.cx, prim.cy, z1))
        ax_bot = self.add_axis2_placement(c_bot_pt, ez, eu)
        ax_top = self.add_axis2_placement(c_top_pt, ez, eu)
        circ_bot = self.add(f"CIRCLE('',#{ax_bot},{_fmt_step_float(r)})")
        circ_top = self.add(f"CIRCLE('',#{ax_top},{_fmt_step_float(r)})")
        cyl_surf = self.add(f"CYLINDRICAL_SURFACE('',#{ax_bot},{_fmt_step_float(r)})")

        # Bottom edges: 3 straight lines + 1 exact CIRCLE arc (B3 -> B2 in +theta)
        e_b01 = self.add_line_edge_from_verts(b_verts[0], b_pt_ids[0], b_coords[0], b_verts[1], b_coords[1])
        e_b12 = self.add_line_edge_from_verts(b_verts[1], b_pt_ids[1], b_coords[1], b_verts[2], b_coords[2])
        e_b32 = self.add(f"EDGE_CURVE('',#{b_verts[3]},#{b_verts[2]},#{circ_bot},.T.)")
        e_b30 = self.add_line_edge_from_verts(b_verts[3], b_pt_ids[3], b_coords[3], b_verts[0], b_coords[0])

        # Top edges: 3 straight lines + 1 exact CIRCLE arc (T3 -> T2 in +theta)
        e_t01 = self.add_line_edge_from_verts(t_verts[0], t_pt_ids[0], t_coords[0], t_verts[1], t_coords[1])
        e_t12 = self.add_line_edge_from_verts(t_verts[1], t_pt_ids[1], t_coords[1], t_verts[2], t_coords[2])
        e_t32 = self.add(f"EDGE_CURVE('',#{t_verts[3]},#{t_verts[2]},#{circ_top},.T.)")
        e_t30 = self.add_line_edge_from_verts(t_verts[3], t_pt_ids[3], t_coords[3], t_verts[0], t_coords[0])

        # 4 vertical edges (B_i -> T_i)
        e_v = [
            self.add_line_edge_from_verts(b_verts[i], b_pt_ids[i], b_coords[i], t_verts[i], t_coords[i])
            for i in range(4)
        ]

        def _make_face(edges_senses: Sequence[tuple[int, str]], surf_id: int, same_sense: str = ".T.") -> int:
            oes = [self.add(f"ORIENTED_EDGE('',*,*,#{eid},{s})") for eid, s in edges_senses]
            lp = self.add(f"EDGE_LOOP('',({','.join(f'#{oe}' for oe in oes)}))")
            bd = self.add(f"FACE_OUTER_BOUND('',#{lp},.T.)")
            return self.add(f"ADVANCED_FACE('',(#{bd}),#{surf_id},{same_sense})")

        faces = [
            # 1. Bottom planar face (-ez): B0 -> B3 -> B2 -> B1 -> B0
            _make_face(
                ((e_b30, ".F."), (e_b32, ".T."), (e_b12, ".F."), (e_b01, ".F.")),
                self.add_plane_at_point(b_pt_ids[0], neg_ez, eu),
            ),
            # 2. Top planar face (+ez): T0 -> T1 -> T2 -> T3 -> T0
            _make_face(
                ((e_t01, ".T."), (e_t12, ".T."), (e_t32, ".F."), (e_t30, ".T.")),
                self.add_plane_at_point(t_pt_ids[0], ez, eu),
            ),
            # 3. Outer planar face (+eu): B0 -> B1 -> T1 -> T0 -> B0
            _make_face(
                ((e_b01, ".T."), (e_v[1], ".T."), (e_t01, ".F."), (e_v[0], ".F.")),
                self.add_plane_at_point(b_pt_ids[0], eu, ev),
            ),
            # 4. +v side planar face (+ev): B1 -> B2 -> T2 -> T1 -> B1
            _make_face(
                ((e_b12, ".T."), (e_v[2], ".T."), (e_t12, ".F."), (e_v[1], ".F.")),
                self.add_plane_at_point(b_pt_ids[1], ev, neg_eu),
            ),
            # 5. -v side planar face (-ev): B3 -> B0 -> T0 -> T3 -> B3
            _make_face(
                ((e_b30, ".T."), (e_v[0], ".T."), (e_t30, ".F."), (e_v[3], ".F.")),
                self.add_plane_at_point(b_pt_ids[3], neg_ev, eu),
            ),
            # 6. Inner analytic CYLINDRICAL_SURFACE saddle (outward normal = -er -> same_sense=.F.):
            #    B3 -> T3 -> T2 -> B2 -> B3 (exact complement of adjacent faces)
            _make_face(
                ((e_v[3], ".T."), (e_t32, ".T."), (e_v[2], ".F."), (e_b32, ".F.")),
                cyl_surf,
                same_sense=".F.",
            ),
        ]

        shell_id = self.add(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
        safe_name = _escape_step_str(name)
        return self.add(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell_id})")

    def finish(self, model_name: str, solid_ids: Sequence[int], description: str = "") -> str:
        safe_model = _escape_step_str(model_name)
        safe_desc = _escape_step_str(
            description or "Parametric RF Filter 3D Solid Assembly"
        )
        app_ctx = self.add("APPLICATION_CONTEXT('automotive design')")
        self.add(
            f"APPLICATION_PROTOCOL_DEFINITION('international standard',"
            f"'automotive_design',2000,#{app_ctx})"
        )
        prod_ctx = self.add(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
        prod = self.add(
            f"PRODUCT('{safe_model}','{safe_model}','{safe_desc}',(#{prod_ctx}))"
        )
        pdf = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pdc = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{pdf},#{pdc})")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")

        len_unit = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
        ang_unit = self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
        sol_unit = self.add("( NAMED_UNIT(*) SOLID_ANGLE_UNIT() SI_UNIT($,.STERADIAN.) )")
        unc = self.add(
            f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-06),#{len_unit},"
            f"'distance_accuracy_value','confusion accuracy')"
        )
        geom_ctx = self.add(
            f"( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
            f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc})) "
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{len_unit},#{ang_unit},#{sol_unit})) "
            f"REPRESENTATION_CONTEXT('Context3D','3D CAD Context in Millimetres') )"
        )

        w_org = self.add_point((0.0, 0.0, 0.0))
        w_z = self.add_direction((0.0, 0.0, 1.0))
        w_x = self.add_direction((1.0, 0.0, 0.0))
        w_ax = self.add(f"AXIS2_PLACEMENT_3D('',#{w_org},#{w_z},#{w_x})")

        items = ",".join([f"#{w_ax}", *(f"#{sid}" for sid in solid_ids)])
        shape_rep = self.add(
            f"ADVANCED_BREP_SHAPE_REPRESENTATION('{safe_model}',({items}),#{geom_ctx})"
        )
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{shape_rep})")

        header = [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_DESCRIPTION(('RF Filter Designer Parametric 3D Solid Model'),'2;1');",
            (
                f"FILE_NAME('{safe_model}.step','2026-01-01T00:00:00',"
                "('RF Filter Designer'),('RF Filter Designer'),"
                "'bridge_em.geometry_3d','RF Filter Designer CAD Engine','');"
            ),
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;",
            "DATA;",
        ]
        footer = [
            "ENDSEC;",
            "END-ISO-10303-21;",
        ]
        return "\n".join([*header, *self._lines, *footer]) + "\n"


def _cq_workplane_for_axis(
    axis: AxisName, origin: tuple[float, float, float]
) -> Any:
    cq = _get_cadquery()
    assert cq is not None
    ox, oy, oz = origin
    if axis == "z":
        return cq.Workplane("XY").workplane(offset=oz).center(ox, oy)
    if axis == "x":
        return cq.Workplane("YZ").workplane(offset=ox).center(oy, oz)
    # Match _axis_basis("y") = (e1=+Z, e2=+X, e3=+Y) explicitly instead of CadQuery's -Y-normal "XZ" plane
    return cq.Workplane(
        cq.Plane(origin=(ox, oy, oz), xDir=(0.0, 0.0, 1.0), normal=(0.0, 1.0, 0.0))
    )


_SKIP_STEP_MATERIALS: frozenset[str] = frozenset({"air", "vacuum", "annotation"})


def _should_skip_step_part(part: Any) -> bool:
    """Return True for non-solid void/air/annotation marker parts excluded from STEP B-Rep export."""
    mat = str(getattr(part, "material", "") or "").strip().lower()
    return mat in _SKIP_STEP_MATERIALS


def _export_step_via_cadquery(model: Filter3DModel) -> str:
    """Build CadQuery compound when ``cadquery`` is installed and export STEP AP214."""
    cq = _get_cadquery()
    assert cq is not None
    solid_parts = [p for p in model.parts if not _should_skip_step_part(p)]
    if not solid_parts:
        raise ValueError("model contains no exportable solid parts.")
    assy = cq.Assembly(name=f"{model.filter_kind}_N{model.order}")
    for part in solid_parts:
        for p_idx, prim in enumerate(part.primitives):
            sub_name = part.id if p_idx == 0 else f"{part.id}_{p_idx}"
            if isinstance(prim, BoxPrimitive3D):
                dx = prim.x_max - prim.x_min
                dy = prim.y_max - prim.y_min
                dz = prim.z_max - prim.z_min
                cx = 0.5 * (prim.x_min + prim.x_max)
                cy = 0.5 * (prim.y_min + prim.y_max)
                cz = 0.5 * (prim.z_min + prim.z_max)
                wp = cq.Workplane("XY").transformed(offset=(cx, cy, cz)).box(dx, dy, dz)
            elif isinstance(prim, PolygonPrismPrimitive3D):
                pts = list(_ensure_ccw_polygon_2d(prim.points_xy))
                wp = (
                    cq.Workplane("XY")
                    .workplane(offset=prim.z_min)
                    .polyline(pts)
                    .close()
                    .extrude(prim.z_max - prim.z_min)
                )
            elif isinstance(prim, OrientedPrismPrimitive3D):
                pts = list(_ensure_ccw_polygon_2d(prim.points_uv))
                ox, oy, oz = prim.origin
                _e1, _e2, e3 = _axis_basis(prim.axis)
                shifted_origin = (
                    ox + prim.w_min * e3[0],
                    oy + prim.w_min * e3[1],
                    oz + prim.w_min * e3[2],
                )
                wp = (
                    _cq_workplane_for_axis(prim.axis, shifted_origin)
                    .polyline(pts)
                    .close()
                    .extrude(prim.w_max - prim.w_min)
                )
            elif isinstance(prim, CylinderPrimitive3D):
                wp = (
                    _cq_workplane_for_axis(prim.axis, prim.center_start)
                    .circle(prim.radius)
                    .extrude(prim.length)
                )
            elif isinstance(prim, AnnularCylinderPrimitive3D):
                wp = (
                    _cq_workplane_for_axis(prim.axis, prim.center_start)
                    .circle(prim.r_outer)
                    .circle(prim.r_inner)
                    .extrude(prim.length)
                )
            elif isinstance(prim, RevolvedProfilePrimitive3D):
                ox, oy, oz = prim.origin
                pts_rw = list(prim.profile_rw)
                if prim.axis == "z":
                    wp = (
                        cq.Workplane("XZ")
                        .transformed(offset=(ox, oz, -oy))
                        .polyline(pts_rw)
                        .close()
                        .revolve(360, (0, 0, 0), (0, 1, 0))
                    )
                elif prim.axis == "y":
                    wp = (
                        cq.Workplane("XY")
                        .transformed(offset=(ox, oy, oz))
                        .polyline(pts_rw)
                        .close()
                        .revolve(360, (0, 0, 0), (0, 1, 0))
                    )
                else:
                    wp = (
                        cq.Workplane("XY")
                        .transformed(offset=(ox, oy, oz))
                        .polyline([(w_v, r_v) for r_v, w_v in pts_rw])
                        .close()
                        .revolve(360, (0, 0, 0), (1, 0, 0))
                    )
            elif isinstance(prim, ArcRootArmPrimitive3D):
                r = float(prim.r_post)
                half_w = min(float(prim.half_width), 0.96 * r)
                u_c = math.sqrt(max(0.0, r * r - half_w * half_w))
                u_out = float(prim.u_outer)

                def _wxy(
                    u_v: float,
                    v_v: float,
                    *,
                    out_dir: str = prim.outward_dir,
                    p_cx: float = prim.cx,
                    p_cy: float = prim.cy,
                ) -> tuple[float, float]:
                    if out_dir == "+x":
                        return (p_cx + u_v, p_cy + v_v)
                    if out_dir == "-x":
                        return (p_cx - u_v, p_cy - v_v)
                    if out_dir == "+y":
                        return (p_cx - v_v, p_cy + u_v)
                    return (p_cx + v_v, p_cy - u_v)

                wp = (
                    cq.Workplane("XY")
                    .workplane(offset=prim.z_min)
                    .moveTo(*_wxy(u_out, -half_w))
                    .lineTo(*_wxy(u_out, half_w))
                    .lineTo(*_wxy(u_c, half_w))
                    .threePointArc(_wxy(r, 0.0), _wxy(u_c, -half_w))
                    .close()
                    .extrude(prim.z_max - prim.z_min)
                )
            else:
                raise TypeError(f"Unsupported primitive: {type(prim)!r}")
            assy.add(wp, name=sub_name)

    with tempfile.TemporaryDirectory() as tmp_dir:
        step_path = Path(tmp_dir) / "filter.step"
        assy.save(str(step_path), exportType="STEP")
        return step_path.read_text(encoding="utf-8")


def export_step_string(model: Filter3DModel, *, use_cadquery: bool = True) -> str:
    """Export ``Filter3DModel`` as a strictly valid ISO 10303-21 STEP AP214 string."""
    if not isinstance(model, Filter3DModel) or not model.parts:
        raise ValueError("model must be a non-empty Filter3DModel.")

    solid_parts = [p for p in model.parts if not _should_skip_step_part(p)]
    if not solid_parts:
        raise ValueError("model contains no exportable solid parts.")

    if use_cadquery and _get_cadquery() is not None:
        return _export_step_via_cadquery(model)

    builder = _StepAP214Builder()
    solid_ids: list[int] = []

    for part in solid_parts:
        if not part.primitives:
            solid_ids.extend(
                builder.add_mesh_manifold_solids(
                    name=part.id,
                    positions=part.positions,
                    indices=part.indices,
                    tol=1e-5,
                )
            )
            continue

        for p_idx, prim in enumerate(part.primitives):
            solid_name = part.id if len(part.primitives) == 1 else f"{part.id}_{p_idx + 1}"
            if isinstance(prim, BoxPrimitive3D):
                solid_ids.append(
                    builder.add_analytic_box_solid(
                        name=solid_name,
                        x_min=prim.x_min,
                        y_min=prim.y_min,
                        z_min=prim.z_min,
                        x_max=prim.x_max,
                        y_max=prim.y_max,
                        z_max=prim.z_max,
                    )
                )
            elif isinstance(prim, CylinderPrimitive3D) and prim.segments >= 8:
                solid_ids.append(
                    builder.add_analytic_cylinder_solid(
                        name=solid_name,
                        origin=prim.center_start,
                        axis=prim.axis,
                        radius=prim.radius,
                        length=prim.length,
                    )
                )
            elif isinstance(prim, AnnularCylinderPrimitive3D):
                solid_ids.append(
                    builder.add_analytic_annular_solid(
                        name=solid_name,
                        origin=prim.center_start,
                        axis=prim.axis,
                        r_inner=prim.r_inner,
                        r_outer=prim.r_outer,
                        length=prim.length,
                    )
                )
            elif isinstance(prim, ArcRootArmPrimitive3D):
                solid_ids.append(
                    builder.add_analytic_arc_root_arm_solid(
                        name=solid_name,
                        prim=prim,
                    )
                )
            elif isinstance(prim, RevolvedProfilePrimitive3D):
                sid_opt = builder.add_analytic_stepped_revolved_solid(
                    name=solid_name,
                    origin=prim.origin,
                    axis=prim.axis,
                    profile_rw=prim.profile_rw,
                )
                if sid_opt is not None:
                    solid_ids.append(sid_opt)
                else:
                    p_pos, _p_nrm, p_idx_list, _ = _mesh_from_primitives((prim,))
                    solid_ids.extend(
                        builder.add_mesh_manifold_solids(
                            name=solid_name,
                            positions=p_pos,
                            indices=p_idx_list,
                            tol=1e-5,
                        )
                    )
            elif len(part.primitives) == 1:
                solid_ids.extend(
                    builder.add_mesh_manifold_solids(
                        name=solid_name,
                        positions=part.positions,
                        indices=part.indices,
                        tol=1e-5,
                    )
                )
            else:
                p_pos, _p_nrm, p_idx_list, _ = _mesh_from_primitives((prim,))
                solid_ids.extend(
                    builder.add_mesh_manifold_solids(
                        name=solid_name,
                        positions=p_pos,
                        indices=p_idx_list,
                        tol=1e-5,
                    )
                )

    mat_tag = model.metadata.get("housing_material", "standard")
    desc = (
        f"Parametric RF Filter 3D Solid Assembly "
        f"(kind={model.filter_kind}, N={model.order}, material={mat_tag})"
    )
    return builder.finish(f"{model.filter_kind}_order_{model.order}", solid_ids, description=desc)


