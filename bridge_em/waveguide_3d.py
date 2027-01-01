"""Rectangular Waveguide Inductive-Iris Bandpass 3D CAD & Native HFSS Script Generator (P2-1a).

Standalone, decoupled module producing:
  1. Watertight parametric ``Filter3DModel`` (housing base/sidewalls, removable top cover with
     ``cutaway_hide=True``, symmetric inductive-iris septa, and standard input/output flanges)
     directly compatible with Three.js preview, ISO 10303-21 STEP, and AutoCAD R12 DXF export.
  2. Native HFSS Python script (``build_native_waveguide_hfss_script``) building exact air-filled
     inductive-iris cavities with ``WavePort`` TE10 excitation and DrivenModal sweep.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from bridge_em.geometry_3d import (
    AnnularCylinderPrimitive3D,
    BoxPrimitive3D,
    CylinderPrimitive3D,
    Filter3DModel,
    OrientedPrismPrimitive3D,
    PartMesh3D,
    _compute_model_bbox,
    _make_part,
)


def _normalize_sweep_type(sweep_type: str | None) -> str:
    """Validate the DrivenModal frequency sweep type emitted by the waveguide HFSS builder."""
    raw = str(sweep_type or "Interpolating").strip().lower()
    if raw == "interpolating":
        return "Interpolating"
    if raw == "fast":
        return "Fast"
    raise ValueError(f"Unsupported HFSS sweep_type {sweep_type!r}; expected 'Interpolating' or 'Fast'.")


def _adaptive_pass_floor(max_passes: int, max_delta_s: float) -> tuple[int, int]:
    """Return (MinimumPasses, MinimumConvergedPasses) tuned for coarse vs medium/fine HFSS setups."""
    mp = max(1, int(max_passes))
    if mp <= 8:
        return 1, 1
    if float(max_delta_s) >= 0.035:
        return 2, 1
    return 2, 2


@dataclass(frozen=True)
class WaveguideIris3DParams:
    """Parametric geometry for an N-cavity rectangular waveguide inductive-iris filter (inline or H-plane folded)."""

    order: int
    a_mm: float
    b_mm: float
    cavity_lengths_mm: tuple[float, ...]
    iris_widths_mm: tuple[float, ...]
    iris_thickness_mm: float = 1.0
    wall_thickness_mm: float = 1.6
    port_stub_length_mm: float = 6.0
    band_name: str = "WR-90"
    flange_style: str = "UG-39/U"
    housing_material: str = "silver"
    # Optional facing cross-coupling apertures (0-based i, j, aperture_width_mm) for 2-row H-plane U-folded CQ/Folded
    cross_iris: tuple[tuple[int, int, float], ...] = ()
    negative_cross_pairs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.order < 2 or self.order > 16:
            raise ValueError(f"Waveguide order must be in [2, 16], got {self.order}.")
        if len(self.cavity_lengths_mm) != self.order:
            raise ValueError("len(cavity_lengths_mm) must equal order.")
        if len(self.iris_widths_mm) != self.order + 1:
            raise ValueError("len(iris_widths_mm) must equal order + 1 (including I/O irises).")
        if self.a_mm <= 0.5 or self.b_mm <= 0.25 or self.iris_thickness_mm <= 0.05:
            raise ValueError("Waveguide dimensions must be strictly positive.")
        for idx, w in enumerate(self.iris_widths_mm):
            if not (0.05 * self.a_mm <= w < self.a_mm - 0.05):
                raise ValueError(f"iris_widths_mm[{idx}] ({w}) must be strictly inside (0.05*a, a - 0.05).")


def _build_folded_waveguide_iris_model(params: WaveguideIris3DParams) -> Filter3DModel:
    """Build watertight 2-row H-plane U-folded rectangular waveguide filter with central-wall cross-coupling."""
    n = int(params.order)
    n_cols = n // 2
    a = float(params.a_mm)
    b = float(params.b_mm)
    tw = max(0.8, float(params.wall_thickness_mm))
    ti = float(params.iris_thickness_mm)
    l_stub = max(2.5, float(params.port_stub_length_mm))

    # Mirror-aligned column cavity lengths along X so facing cavities (c, n-1-c) share exact central walls
    col_lens = [
        0.5 * (float(params.cavity_lengths_mm[c]) + float(params.cavity_lengths_mm[n - 1 - c]))
        for c in range(n_cols)
    ]
    # Inner X spans from port stub + IO iris -> col 0 .. col n_cols-1 (end wall at right)
    inner_x_len = l_stub + ti + sum(col_lens) + (n_cols - 1) * ti
    x0 = -0.5 * inner_x_len
    x1 = +0.5 * inner_x_len
    y_mid_half = 0.5 * ti
    y_in = y_mid_half + a
    y_out = y_in + tw
    cy_back = y_mid_half + 0.5 * a
    cy_front = -(y_mid_half + 0.5 * a)
    z_bot = -tw
    z_top = b + tw

    metal_color = "#cbd5e1" if params.housing_material == "silver" else "#d97706"
    lid_color = "#94a3b8"
    iris_color = "#e2e8f0"
    flange_color = "#64748b"

    parts: list[PartMesh3D] = [
        _make_part(
            part_id="wg_floor",
            name=f"{params.band_name} Folded Bottom Broad Wall",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x0, -y_out, z_bot, x1 + tw, y_out, 0.0, dxf_layer="OUTLINE")],
        ),
        _make_part(
            part_id="wg_wall_neg_y",
            name=f"{params.band_name} Front Outer Narrow Wall (-Y)",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(x0, -y_out, 0.0, x1 + tw, -y_in, b, dxf_layer="CAVITY_WALLS")],
        ),
        _make_part(
            part_id="wg_wall_pos_y",
            name=f"{params.band_name} Back Outer Narrow Wall (+Y)",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x0, y_in, 0.0, x1 + tw, y_out, b, dxf_layer="CAVITY_WALLS")],
        ),
        _make_part(
            part_id="wg_wall_turnaround_end",
            name=f"{params.band_name} U-Turn Shorting End Wall (+X)",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x1, -y_in, 0.0, x1 + tw, y_in, b, dxf_layer="CAVITY_WALLS")],
        ),
        _make_part(
            part_id="wg_lid_top",
            name=f"{params.band_name} Folded Removable Top Broad Wall Cover",
            category="lid",
            material=params.housing_material,
            color=lid_color,
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(x0, -y_out, b, x1 + tw, y_out, z_top, dxf_layer="OUTLINE", dxf_emit=False)],
        ),
        # Central septum along port stub zone [x0 .. x0 + l_stub]
        _make_part(
            part_id="wg_center_stub_septum",
            name="Port Stub Central Partition Wall",
            category="iris_wall",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x0, -y_mid_half, 0.0, x0 + l_stub, y_mid_half, b, dxf_layer="CAVITY_WALLS")],
        ),
    ]

    # Column X bounds
    cursor = x0 + l_stub
    col_x_spans: list[tuple[float, float]] = []
    wall_x_spans: list[tuple[float, float]] = []  # index 0 = IO wall; index 1..n_cols-1 = inter-column walls
    for c in range(n_cols):
        wall_x_spans.append((cursor, cursor + ti))
        cursor += ti
        col_x_spans.append((cursor, cursor + col_lens[c]))
        cursor += col_lens[c]

    # Center pillars aligned with every vertical iris septum wall
    for w_idx, (wx0, wx1) in enumerate(wall_x_spans):
        parts.append(
            _make_part(
                part_id=f"wg_center_pillar_{w_idx}",
                name=f"Central Septum Pillar {w_idx}",
                category="iris_wall",
                material=params.housing_material,
                color=metal_color,
                primitives=[BoxPrimitive3D(wx0, -y_mid_half, 0.0, wx1, y_mid_half, b, dxf_layer="CAVITY_WALLS")],
            )
        )

    # Back-row vertical inductive irises (index 0 = Port 1 IO, 1..n_cols-1 = sequential back row)
    for c in range(n_cols):
        wx0, wx1 = wall_x_spans[c]
        w_ap = float(params.iris_widths_mm[c])
        half_ap = 0.5 * w_ap
        parts.append(
            _make_part(
                part_id=f"wg_iris_back_{c + 1}",
                name=f"Back-Row Inductive Iris {c + 1} (w={w_ap:.2f} mm)",
                category="iris_wall",
                material=params.housing_material,
                color=iris_color,
                primitives=[
                    BoxPrimitive3D(wx0, y_mid_half, 0.0, wx1, cy_back - half_ap, b, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(wx0, cy_back + half_ap, 0.0, wx1, y_in, b, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )

    # Front-row vertical inductive irises (index n = Port 2 IO at wall 0, n-1..n_cols+1 at walls 1..n_cols-1)
    for c in range(n_cols):
        wx0, wx1 = wall_x_spans[c]
        ir_idx = n - c
        w_ap = float(params.iris_widths_mm[ir_idx])
        half_ap = 0.5 * w_ap
        parts.append(
            _make_part(
                part_id=f"wg_iris_front_{ir_idx + 1}",
                name=f"Front-Row Inductive Iris {ir_idx + 1} (w={w_ap:.2f} mm)",
                category="iris_wall",
                material=params.housing_material,
                color=iris_color,
                primitives=[
                    BoxPrimitive3D(wx0, -y_in, 0.0, wx1, cy_front - half_ap, b, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(wx0, cy_front + half_ap, 0.0, wx1, -y_mid_half, b, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )

    # Central horizontal septum along Y=0: turnaround iris at col n_cols-1 + cross-coupling apertures at paired cols
    cross_map: dict[int, float] = {}
    neg_set = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in params.negative_cross_pairs}
    for ci, cj, w_c in params.cross_iris:
        lo_i, hi_i = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
        if lo_i < n_cols - 1 and hi_i == n - 1 - lo_i and float(w_c) > 1e-4:
            cross_map[lo_i] = float(w_c)

    for c in range(n_cols):
        cx0, cx1 = col_x_spans[c]
        cx_mid = 0.5 * (cx0 + cx1)
        lc = cx1 - cx0
        iris_margin = min(0.6, 0.20 * lc)
        if c == n_cols - 1:
            # Turnaround iris between Cav k and Cav k+1
            w_turn = min(lc - iris_margin, max(0.15 * lc, float(params.iris_widths_mm[n_cols])))
            parts.append(
                _make_part(
                    part_id=f"wg_turnaround_iris_{n_cols}_{n_cols + 1}",
                    name=f"H-Plane Turnaround Iris {n_cols}-{n_cols + 1} (w={w_turn:.2f} mm)",
                    category="iris_wall",
                    material=params.housing_material,
                    color=iris_color,
                    primitives=[
                        BoxPrimitive3D(cx0, -y_mid_half, 0.0, cx_mid - 0.5 * w_turn, y_mid_half, b, dxf_layer="CAVITY_WALLS"),
                        BoxPrimitive3D(cx_mid + 0.5 * w_turn, -y_mid_half, 0.0, cx1, y_mid_half, b, dxf_layer="CAVITY_WALLS"),
                    ],
                )
            )
        elif c in cross_map:
            w_cross = min(lc - iris_margin, max(0.12 * lc, cross_map[c]))
            is_neg = (c, n - 1 - c) in neg_set
            parts.append(
                _make_part(
                    part_id=f"wg_cross_iris_{c + 1}_{n - c}",
                    name=f"Waveguide Cross-Coupling Aperture {c + 1}-{n - c} (w={w_cross:.2f} mm)",
                    category="iris_wall",
                    material=params.housing_material,
                    color="#38bdf8",
                    primitives=[
                        BoxPrimitive3D(cx0, -y_mid_half, 0.0, cx_mid - 0.5 * w_cross, y_mid_half, b, dxf_layer="CAVITY_WALLS"),
                        BoxPrimitive3D(cx_mid + 0.5 * w_cross, -y_mid_half, 0.0, cx1, y_mid_half, b, dxf_layer="CAVITY_WALLS"),
                    ],
                )
            )
            if is_neg:
                # Capacitive E-plane phase-reversing coupling probe post suspended from top broadwall inside cross aperture
                p_r = min(0.32 * w_cross, max(0.35, 0.08 * a))
                p_len = round(0.55 * b, 3)
                parts.append(
                    _make_part(
                        part_id=f"wg_cross_cap_probe_{c + 1}_{n - c}",
                        name=f"Capacitive Cross-Coupling Post {c + 1}-{n - c}",
                        category="tuning_screw",
                        material="brass",
                        color="#eab308",
                        cutaway_hide=False,
                        primitives=[
                            CylinderPrimitive3D(
                                center_start=(cx_mid, 0.0, b - p_len),
                                axis="z",
                                length=p_len,
                                radius=p_r,
                                segments=16,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )
        else:
            parts.append(
                _make_part(
                    part_id=f"wg_center_solid_{c + 1}",
                    name=f"Central Isolation Wall Col {c + 1}",
                    category="iris_wall",
                    material=params.housing_material,
                    color=metal_color,
                    primitives=[BoxPrimitive3D(cx0, -y_mid_half, 0.0, cx1, y_mid_half, b, dxf_layer="CAVITY_WALLS")],
                )
            )

    # Dual-port side-by-side waveguide flange block at x0 - ft .. x0 (exact TE10 apertures around cy_back & cy_front)
    flange_t = max(2.0, min(4.0, 1.5 * tw))
    flange_pad_y = max(3.5, 0.25 * a)
    flange_pad_z = max(3.5, 0.45 * b)
    fy_out = y_out + flange_pad_y
    fz0 = z_bot - flange_pad_z
    fz1 = z_top + flange_pad_z
    fx0, fx1 = x0 - flange_t, x0
    for tag, prim in (
        ("bot", BoxPrimitive3D(fx0, -fy_out, fz0, fx1, fy_out, 0.0, dxf_layer="PORTS")),
        ("top", BoxPrimitive3D(fx0, -fy_out, b, fx1, fy_out, fz1, dxf_layer="PORTS")),
        ("neg_y", BoxPrimitive3D(fx0, -fy_out, 0.0, fx1, -y_in, b, dxf_layer="PORTS")),
        ("mid_y", BoxPrimitive3D(fx0, -y_mid_half, 0.0, fx1, y_mid_half, b, dxf_layer="PORTS")),
        ("pos_y", BoxPrimitive3D(fx0, y_in, 0.0, fx1, fy_out, b, dxf_layer="PORTS")),
    ):
        parts.append(
            _make_part(
                part_id=f"wg_folded_flange_{tag}",
                name=f"Folded Dual-Port {params.flange_style} Flange ({tag})",
                category="port",
                material="brass",
                color=flange_color,
                primitives=[prim],
            )
        )

    bbox = _compute_model_bbox(parts)
    x_port = round(fx0, 5)
    cav_centers_xy: list[list[float]] = []
    for i in range(n):
        c = i if i < n_cols else (n - 1 - i)
        cy = cy_back if i < n_cols else cy_front
        cx = 0.5 * (col_x_spans[c][0] + col_x_spans[c][1])
        cav_centers_xy.append([round(cx, 4), round(cy, 4)])
    return Filter3DModel(
        filter_kind="waveguide_iris",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "layout": "u_folded",
            "band_name": params.band_name,
            "flange_style": params.flange_style,
            "housing_material": params.housing_material,
            "a_mm": a,
            "b_mm": b,
            "wall_thickness_mm": tw,
            "port_stub_length_mm": l_stub,
            "iris_thickness_mm": ti,
            "iris_widths_mm": list(params.iris_widths_mm),
            "cavity_lengths_mm": list(params.cavity_lengths_mm),
            "cavity_centers_xy_mm": cav_centers_xy,
            "cross_iris": [list(c) for c in params.cross_iris],
            "negative_cross_pairs": [[int(i), int(j)] for i, j in params.negative_cross_pairs],
            "port_x_min_mm": x_port,
            "port_x_max_mm": round(x1 + tw, 5),
            "port_specs": [
                {
                    "port": 1,
                    "name": "Port1",
                    "kind": "waveguide_rect",
                    "axis": "x",
                    "sign": -1.0,
                    "e_dir": "z",
                    "center_mm": [x_port, round(cy_back, 5), round(0.5 * b, 5)],
                    "width_mm": a,
                    "height_mm": b,
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
                {
                    "port": 2,
                    "name": "Port2",
                    "kind": "waveguide_rect",
                    "axis": "x",
                    "sign": -1.0,
                    "e_dir": "z",
                    "center_mm": [x_port, round(cy_front, 5), round(0.5 * b, 5)],
                    "width_mm": a,
                    "height_mm": b,
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
            ],
            "total_length_mm": round(inner_x_len + tw + flange_t, 3),
        },
    )


def build_waveguide_iris_model(params: WaveguideIris3DParams) -> Filter3DModel:
    """Build a watertight, zero-overlap 3D rectangular waveguide inductive-iris bandpass model."""
    has_facing_cross = (
        params.order >= 4
        and (params.order % 2 == 0)
        and any(abs(int(i) - int(j)) > 1 and float(w) > 1e-4 for i, j, w in params.cross_iris)
    )
    if has_facing_cross:
        return _build_folded_waveguide_iris_model(params)
    a = float(params.a_mm)
    b = float(params.b_mm)
    tw = max(0.8, float(params.wall_thickness_mm))
    ti = float(params.iris_thickness_mm)
    l_stub = max(2.5, float(params.port_stub_length_mm))

    inner_x_len = 2.0 * l_stub + sum(params.cavity_lengths_mm) + (params.order + 1) * ti
    x0 = -0.5 * inner_x_len
    x1 = +0.5 * inner_x_len
    y_in = 0.5 * a
    y_out = y_in + tw
    z_bot = -tw
    z_top = b + tw

    metal_color = "#cbd5e1" if params.housing_material == "silver" else "#d97706"
    lid_color = "#94a3b8"
    iris_color = "#e2e8f0"
    flange_color = "#64748b"

    parts: list[PartMesh3D] = []

    # 1. Bottom wall, left/right side walls (zero overlap: floor spans full Y, side walls sit on [0, b])
    parts.append(
        _make_part(
            part_id="wg_floor",
            name=f"{params.band_name} Bottom Broad Wall",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x_min=x0, y_min=-y_out, z_min=z_bot, x_max=x1, y_max=y_out, z_max=0.0, dxf_layer="OUTLINE")],
        )
    )
    parts.append(
        _make_part(
            part_id="wg_wall_neg_y",
            name=f"{params.band_name} Narrow Side Wall (-Y)",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(x_min=x0, y_min=-y_out, z_min=0.0, x_max=x1, y_max=-y_in, z_max=b, dxf_layer="CAVITY_WALLS")],
        )
    )
    parts.append(
        _make_part(
            part_id="wg_wall_pos_y",
            name=f"{params.band_name} Narrow Side Wall (+Y)",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[BoxPrimitive3D(x_min=x0, y_min=y_in, z_min=0.0, x_max=x1, y_max=y_out, z_max=b, dxf_layer="CAVITY_WALLS")],
        )
    )

    # 2. Removable top broad wall lid (cutaway_hide=True so internal irises are visible in Cutaway!)
    parts.append(
        _make_part(
            part_id="wg_lid_top",
            name=f"{params.band_name} Removable Top Cover Plate",
            category="lid",
            material=params.housing_material,
            color=lid_color,
            cutaway_hide=True,
            primitives=[BoxPrimitive3D(x_min=x0, y_min=-y_out, z_min=b, x_max=x1, y_max=y_out, z_max=z_top, dxf_layer="OUTLINE", dxf_emit=False)],
        )
    )

    # 3. Symmetric inductive-iris septa pairs along X
    cursor = x0 + l_stub
    iris_x_centers: list[float] = []
    cav_x_centers: list[float] = []
    for idx in range(params.order + 1):
        w_ap = float(params.iris_widths_mm[idx])
        half_ap = 0.5 * w_ap
        ix0, ix1 = cursor, cursor + ti
        iris_x_centers.append(round(0.5 * (ix0 + ix1), 4))
        parts.append(
            _make_part(
                part_id=f"wg_iris_{idx + 1}",
                name=f"Inductive Iris {idx + 1} (w={w_ap:.2f} mm)",
                category="iris_wall",
                material=params.housing_material,
                color=iris_color,
                primitives=[
                    BoxPrimitive3D(x_min=ix0, y_min=-y_in, z_min=0.0, x_max=ix1, y_max=-half_ap, z_max=b, dxf_layer="CAVITY_WALLS"),
                    BoxPrimitive3D(x_min=ix0, y_min=half_ap, z_min=0.0, x_max=ix1, y_max=y_in, z_max=b, dxf_layer="CAVITY_WALLS"),
                ],
            )
        )
        cursor = ix1
        if idx < params.order:
            l_cav = float(params.cavity_lengths_mm[idx])
            cav_x_centers.append(round(cursor + 0.5 * l_cav, 4))
            cursor += l_cav

    # 4. Input / Output Waveguide Flanges (non-overlapping collars at x0 - ft .. x0 and x1 .. x1 + ft)
    flange_t = max(2.0, min(4.0, 1.5 * tw))
    flange_pad_y = max(3.5, 0.30 * a)
    flange_pad_z = max(3.5, 0.45 * b)
    fy_out = y_out + flange_pad_y
    fz0 = z_bot - flange_pad_z
    fz1 = z_top + flange_pad_z

    for p_idx, (fx0, fx1) in enumerate(((x0 - flange_t, x0), (x1, x1 + flange_t)), start=1):
        # 4 separate watertight flange frame bars around exact rectangular TE10 aperture [-y_in..y_in, 0..b]
        fl_bars = (
            ("bot", BoxPrimitive3D(x_min=fx0, y_min=-fy_out, z_min=fz0, x_max=fx1, y_max=fy_out, z_max=0.0, dxf_layer="PORTS")),
            ("top", BoxPrimitive3D(x_min=fx0, y_min=-fy_out, z_min=b, x_max=fx1, y_max=fy_out, z_max=fz1, dxf_layer="PORTS")),
            ("neg_y", BoxPrimitive3D(x_min=fx0, y_min=-fy_out, z_min=0.0, x_max=fx1, y_max=-y_in, z_max=b, dxf_layer="PORTS")),
            ("pos_y", BoxPrimitive3D(x_min=fx0, y_min=y_in, z_min=0.0, x_max=fx1, y_max=fy_out, z_max=b, dxf_layer="PORTS")),
        )
        for tag, prim in fl_bars:
            parts.append(
                _make_part(
                    part_id=f"wg_port{p_idx}_flange_{tag}",
                    name=f"Port {p_idx} {params.flange_style} Waveguide Flange ({tag})",
                    category="port",
                    material="brass",
                    color=flange_color,
                    primitives=[prim],
                )
            )
        # Waveport reference alignment dowel seated flush on outer flange face (zero air gap, zero overlap)
        dowel_len = 0.5
        dowel_x0 = (fx0 - dowel_len) if p_idx == 1 else fx1
        parts.append(
            _make_part(
                part_id=f"wg_port{p_idx}_dowel",
                name=f"Port {p_idx} Alignment Pin",
                category="fastener",
                material="steel",
                color="#cbd5e1",
                primitives=[
                    CylinderPrimitive3D(
                        center_start=(dowel_x0, fy_out - 1.5, fz1 - 1.5),
                        axis="x",
                        length=dowel_len,
                        radius=0.6,
                        segments=10,
                        dxf_emit=False,
                    )
                ],
            )
        )

    bbox = _compute_model_bbox(parts)
    x_port1 = round(x0 - flange_t, 5)
    x_port2 = round(x1 + flange_t, 5)
    return Filter3DModel(
        filter_kind="waveguide_iris",
        order=params.order,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "band_name": params.band_name,
            "flange_style": params.flange_style,
            "housing_material": params.housing_material,
            "a_mm": a,
            "b_mm": b,
            "wall_thickness_mm": tw,
            "port_stub_length_mm": l_stub,
            "iris_thickness_mm": ti,
            "iris_widths_mm": list(params.iris_widths_mm),
            "cavity_lengths_mm": list(params.cavity_lengths_mm),
            "iris_x_centers_mm": iris_x_centers,
            "cavity_x_centers_mm": cav_x_centers,
            "negative_cross_pairs": [[int(i), int(j)] for i, j in params.negative_cross_pairs],
            "inner_x_min_mm": round(x0, 5),
            "inner_x_max_mm": round(x1, 5),
            "port_x_min_mm": x_port1,
            "port_x_max_mm": x_port2,
            "port_specs": [
                {
                    "port": 1,
                    "name": "Port1",
                    "kind": "waveguide_rect",
                    "axis": "x",
                    "sign": -1.0,
                    "e_dir": "z",
                    "center_mm": [x_port1, 0.0, round(0.5 * b, 5)],
                    "width_mm": a,
                    "height_mm": b,
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
                {
                    "port": 2,
                    "name": "Port2",
                    "kind": "waveguide_rect",
                    "axis": "x",
                    "sign": 1.0,
                    "e_dir": "z",
                    "center_mm": [x_port2, 0.0, round(0.5 * b, 5)],
                    "width_mm": a,
                    "height_mm": b,
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
            ],
            "total_length_mm": round(inner_x_len + 2.0 * flange_t, 3),
        },
    )


def build_native_waveguide_hfss_script(
    params: WaveguideIris3DParams,
    *,
    center_freq_mhz: float,
    bandwidth_mhz: float,
    project_path: str = "waveguide_iris.aedt",
    s2p_path: str = "waveguide_iris.s2p",
    design_name: str | None = None,
    max_delta_s: float = 0.01,
    max_passes: int = 18,
    sweep_type: str = "Interpolating",
    sweep_points: int = 201,
    run_simulation: bool = True,
    waveport_deembed: bool = True,
    status_path: str | None = None,
    attach_existing: bool = False,
    com_prog_id: str | None = None,
    com_lock_path: str | None = None,
) -> str:
    """Generate a self-contained native HFSS Python script for an inductive-iris rectangular waveguide filter.

    Compatible with standalone HFSS execution (AEDT 2015–2026+ and legacy HFSS 13–15),
    external COM attach (``attach_existing=True``), AND the persistent COM Auto-ASM worker
    (``__WORKER_PROJECT__`` / ``__WORKER_SKIP_SOLVE__``).
    """
    f0_ghz = float(center_freq_mhz) / 1000.0
    bw_ghz = float(bandwidth_mhz) / 1000.0
    fc10_ghz = 299.792458 / (2.0 * float(params.a_mm))
    # Clamp sweep start strictly above TE10 cutoff so WavePorts remain propagating across entire sweep
    f_start = max(round(1.03 * fc10_ghz, 4), round(f0_ghz - 2.0 * bw_ghz, 4))
    f_stop = max(round(f_start + 0.1, 4), round(f0_ghz + 2.0 * bw_ghz, 4))
    n_pts = max(51, int(sweep_points))
    step_ghz = round((f_stop - f_start) / max(1, n_pts - 1), 6)
    dname = design_name or f"WG_Iris_N{params.order}"
    norm_sweep = _normalize_sweep_type(sweep_type)
    min_passes, min_conv_passes = _adaptive_pass_floor(max_passes, max_delta_s)
    if norm_sweep == "Fast":
        sweep_block = "\n".join(
            [
                '        "NAME:Sweep1",',
                '        "IsEnabled:=", True,',
                '        "RangeType:=", "LinearStep",',
                '        "RangeStart:=", str(CFG["f_start_ghz"]) + "GHz",',
                '        "RangeEnd:=", str(CFG["f_stop_ghz"]) + "GHz",',
                '        "RangeStep:=", str(CFG["step_ghz"]) + "GHz",',
                '        "Type:=", "Fast",',
                '        "SaveFields:=", False,',
                '        "SaveRadFields:=", False,',
                '        "ExtrapToDC:=", False,',
                '        "GenerateSurfaceCurrent:=", False,',
                '        "SaveRadFieldsOnly:=", False,',
            ]
        )
    else:
        sweep_block = "\n".join(
            [
                '        "NAME:Sweep1",',
                '        "Type:=", "Interpolating",',
                '        "RangeType:=", "LinearCount",',
                '        "RangeStart:=", str(CFG["f_start_ghz"]) + "GHz",',
                '        "RangeEnd:=", str(CFG["f_stop_ghz"]) + "GHz",',
                '        "RangeCount:=", int(CFG.get("sweep_points", 201)),',
            ]
        )

    has_folded_cross = (
        params.order >= 4
        and (params.order % 2 == 0)
        and any(abs(int(i) - int(j)) > 1 and float(w) > 1e-4 for i, j, w in params.cross_iris)
    )
    cfg = {
        "band": params.band_name,
        "design_name": dname,
        "layout": "u_folded" if has_folded_cross else "inline",
        "a_mm": float(params.a_mm),
        "b_mm": float(params.b_mm),
        "cavity_lengths_mm": [float(v) for v in params.cavity_lengths_mm],
        "iris_widths_mm": [float(v) for v in params.iris_widths_mm],
        "iris_thickness_mm": float(params.iris_thickness_mm),
        "port_stub_length_mm": float(params.port_stub_length_mm),
        "cross_iris": [[int(ci), int(cj), float(cw)] for ci, cj, cw in params.cross_iris],
        "negative_cross_pairs": [[int(ci), int(cj)] for ci, cj in params.negative_cross_pairs],
        "housing_material": str(params.housing_material or "silver"),
        "f0_ghz": round(f0_ghz, 4),
        "f_start_ghz": f_start,
        "f_stop_ghz": f_stop,
        "step_ghz": step_ghz,
        "sweep_points": n_pts,
        "max_delta_s": float(max_delta_s),
        "max_passes": int(max_passes),
        "sweep_type": norm_sweep,
        "run_simulation": bool(run_simulation),
        "waveport_deembed": bool(waveport_deembed),
        "do_renorm": False,
        "z0_ohm": 50.0,
        "project_path": str(project_path),
        "s2p_path": str(s2p_path),
        "status_path": str(status_path) if status_path else "",
        "attach_existing": bool(attach_existing),
        "com_prog_id": str(com_prog_id or "Ansoft.ElectronicsDesktop"),
        "com_lock_path": str(com_lock_path or ""),
    }
    cfg_json = json.dumps(cfg, ensure_ascii=True)

    return f'''# -*- coding: utf-8 -*-
"""Auto-generated Native HFSS Script: Rectangular Waveguide Inductive-Iris Bandpass ({params.band_name}, N={params.order})."""
from __future__ import print_function
import json
import os
import traceback

CFG = json.loads({cfg_json!r})


def _mm(v):
    return "{{:.6f}}mm".format(float(v))


def _write_status(stage, message, **extra):
    sp = CFG.get("status_path") or ""
    if not sp:
        return
    try:
        payload = {{}}
        if os.path.isfile(sp):
            with open(sp, "r") as fp:
                payload = json.load(fp)
        payload["stage"] = stage
        payload["message"] = message
        for k, v in extra.items():
            payload[k] = v
        tmp_p = sp + ".tmp"
        with open(tmp_p, "w") as fp:
            json.dump(payload, fp)
        try:
            os.replace(tmp_p, sp)
        except Exception:
            if os.path.isfile(sp):
                os.remove(sp)
            os.rename(tmp_p, sp)
    except Exception:
        pass


def run_waveguide_hfss(oDesktop):
    worker_proj = globals().get("__WORKER_PROJECT__")
    skip_solve = bool(globals().get("__WORKER_SKIP_SOLVE__", False))
    dname = str(CFG.get("design_name") or "WG_Iris_N{params.order}")
    _write_status("modeling", "正在构建原生矩形波导膜片 3D 空气腔体与 TE10 波端口...")
    if worker_proj is not None:
        oProject = worker_proj
    elif CFG.get("attach_existing"):
        oProject = oDesktop.GetActiveProject()
        if oProject is None:
            oProject = oDesktop.NewProject()
    else:
        oProject = oDesktop.NewProject()
    try:
        existing = list(oProject.GetTopDesignList() or [])
    except Exception:
        existing = []
    if dname in existing:
        try:
            oProject.DeleteDesign(dname)
        except Exception:
            pass
    oProject.InsertDesign("HFSS", dname, "DrivenModal", "")
    oDesign = oProject.SetActiveDesign(dname)
    oEditor = oDesign.SetActiveEditor("3D Modeler")
    oEditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])

    a = CFG["a_mm"]
    b = CFG["b_mm"]
    ti = CFG["iris_thickness_mm"]
    l_stub = CFG["port_stub_length_mm"]
    cavs = CFG["cavity_lengths_mm"]
    irises = CFG["iris_widths_mm"]

    # Build continuous interior air channel as united boxes (inline OR 2-row H-plane U-folded)
    segments = []
    cap_probes = []
    is_folded = str(CFG.get("layout", "inline")) == "u_folded" and (len(cavs) >= 4) and (len(cavs) % 2 == 0)
    if is_folded:
        n_f = len(cavs)
        n_cols = n_f // 2
        col_lens = [0.5 * (float(cavs[c]) + float(cavs[n_f - 1 - c])) for c in range(n_cols)]
        cy_back = 0.5 * (a + ti)
        cy_front = -0.5 * (a + ti)
        # Port stubs at x=0..l_stub on +Y (Port 1) and -Y (Port 2)
        segments.append(("Air_Port1_Stub", 0.0, cy_back - 0.5 * a, 0.0, l_stub, a, b))
        segments.append(("Air_Port2_Stub", 0.0, cy_front - 0.5 * a, 0.0, l_stub, a, b))
        cur_x = l_stub
        col_spans = []
        for c in range(n_cols):
            w_b = float(irises[c])
            w_f = float(irises[n_f - c])
            segments.append(("Air_Iris_Back_" + str(c + 1), cur_x, cy_back - 0.5 * w_b, 0.0, ti, w_b, b))
            segments.append(("Air_Iris_Front_" + str(n_f - c + 1), cur_x, cy_front - 0.5 * w_f, 0.0, ti, w_f, b))
            cur_x += ti
            lc = col_lens[c]
            col_spans.append((cur_x, cur_x + lc))
            segments.append(("Air_Cav_" + str(c + 1), cur_x, cy_back - 0.5 * a, 0.0, lc, a, b))
            segments.append(("Air_Cav_" + str(n_f - c), cur_x, cy_front - 0.5 * a, 0.0, lc, a, b))
            cur_x += lc
        # Turnaround iris across Y=0 at far-right column
        cx0_t, cx1_t = col_spans[n_cols - 1]
        lc_t = cx1_t - cx0_t
        w_turn = min(lc_t - min(0.6, 0.20 * lc_t), max(0.15 * lc_t, float(irises[n_cols])))
        segments.append(("Air_Turnaround_Iris", 0.5 * (cx0_t + cx1_t) - 0.5 * w_turn, -0.5 * ti, 0.0, w_turn, ti, b))
        # Facing cross-coupling irises across Y=0 + optional capacitive phase-reversing probes
        neg_set = set((min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1]))) for p in (CFG.get("negative_cross_pairs") or []))
        for ci, cj, w_c in (CFG.get("cross_iris") or []):
            lo_i, hi_i = (int(ci), int(cj)) if int(ci) < int(cj) else (int(cj), int(ci))
            if lo_i < n_cols - 1 and hi_i == n_f - 1 - lo_i and float(w_c) > 1e-4:
                cx0_c, cx1_c = col_spans[lo_i]
                lc_c = cx1_c - cx0_c
                cx_mid_c = 0.5 * (cx0_c + cx1_c)
                w_cr = min(lc_c - min(0.6, 0.20 * lc_c), max(0.12 * lc_c, float(w_c)))
                segments.append(("Air_Cross_" + str(lo_i + 1) + "_" + str(hi_i + 1), cx_mid_c - 0.5 * w_cr, -0.5 * ti, 0.0, w_cr, ti, b))
                if (lo_i, hi_i) in neg_set:
                    p_r = min(0.32 * w_cr, max(0.35, 0.08 * a))
                    p_len = round(0.55 * b, 3)
                    cap_probes.append(("CrossProbe_" + str(lo_i + 1) + "_" + str(hi_i + 1), cx_mid_c, 0.0, b - p_len, p_r, p_len))
        port_defs = (("Port1", 0.0, cy_back), ("Port2", 0.0, cy_front))
    else:
        x = 0.0
        segments.append(("Air_Port1_Stub", x, -0.5 * a, 0.0, l_stub, a, b))
        x += l_stub
        for idx, w_ap in enumerate(irises):
            segments.append(("Air_Iris_" + str(idx + 1), x, -0.5 * w_ap, 0.0, ti, w_ap, b))
            x += ti
            if idx < len(cavs):
                lc = cavs[idx]
                segments.append(("Air_Cav_" + str(idx + 1), x, -0.5 * a, 0.0, lc, a, b))
                x += lc
        segments.append(("Air_Port2_Stub", x, -0.5 * a, 0.0, l_stub, a, b))
        x_total = x + l_stub
        port_defs = (("Port1", 0.0, 0.0), ("Port2", x_total, 0.0))

    names = []
    for name, px, py, pz, dx, dy, dz in segments:
        oEditor.CreateBox(
            ["NAME:BoxParameters", "XPosition:=", _mm(px), "YPosition:=", _mm(py), "ZPosition:=", _mm(pz),
             "XSize:=", _mm(dx), "YSize:=", _mm(dy), "ZSize:=", _mm(dz)],
            ["NAME:Attributes", "Name:=", name, "MaterialValue:=", '"vacuum"', "SolveInside:=", True]
        )
        names.append(name)

    oEditor.Unite(["NAME:Selections", "Selections:=", ",".join(names)], ["NAME:UniteParameters", "KeepOriginals:=", False])
    oEditor.RenamePart(["NAME:Rename Data", "Old Name:=", names[0], "New Name:=", "WG_AirVolume"])

    # Carve capacitive phase-reversing E-plane probes out of folded air volume (if any)
    if cap_probes:
        probe_names = []
        for pname, pcx, pcy, pz0, pr, plen in cap_probes:
            oEditor.CreateCylinder(
                ["NAME:CylinderParameters", "XCenter:=", _mm(pcx), "YCenter:=", _mm(pcy), "ZCenter:=", _mm(pz0),
                 "Radius:=", _mm(pr), "Height:=", _mm(plen), "WhichAxis:=", "Z", "NumSides:=", "0"],
                ["NAME:Attributes", "Name:=", pname, "MaterialValue:=", '"brass"', "SolveInside:=", False]
            )
            probe_names.append(pname)
        oEditor.Subtract(
            ["NAME:Selections", "Blank Parts:=", "WG_AirVolume", "Tool Parts:=", ",".join(probe_names)],
            ["NAME:SubtractParameters", "KeepOriginals:=", False]
        )

    # Assign Wave Ports with explicit TE10 +Z IntLine and port-stub de-embedding
    oBoundary = oDesign.GetModule("BoundarySetup")
    port_face_ids = set()
    deembed_on = bool(CFG.get("waveport_deembed", True) and float(l_stub) > 1e-6)
    for pid, px, py in port_defs:
        fid = oEditor.GetFaceByPosition(["NAME:FaceParameters", "BodyName:=", "WG_AirVolume", "XPosition:=", _mm(px), "YPosition:=", _mm(py), "ZPosition:=", _mm(0.5 * b)])
        port_face_ids.add(int(fid))
        wp_args = [
            "NAME:" + pid,
            "Faces:=", [int(fid)],
            "NumModes:=", 1,
            "RenormalizeAllTerminals:=", False,
            "UseLineModeAlignment:=", False,
            "DoDeembed:=", deembed_on,
        ]
        if deembed_on:
            wp_args.extend(["DeembedDist:=", _mm(l_stub)])
        wp_args.extend([
            [
                "NAME:Modes",
                [
                    "NAME:Mode1",
                    "ModeNum:=", 1,
                    "UseIntLine:=", True,
                    [
                        "NAME:IntLine",
                        "Start:=", [_mm(px), _mm(py), _mm(0.0)],
                        "End:=", [_mm(px), _mm(py), _mm(b)],
                    ],
                    "AlignmentGroup:=", 0,
                    "CharImp:=", "Zpi",
                ],
            ],
            "ShowReporterFilter:=", False,
            "ReporterFilter:=", [True],
            "UseAnalyticAlignment:=", False,
        ])
        oBoundary.AssignWavePort(wp_args)

    # Assign realistic Finite Conductivity on all non-port waveguide walls (instead of lossless PEC)
    mat_sigma = {{
        "silver": 6.1e7,
        "copper": 5.8e7,
        "gold": 4.1e7,
        "aluminum": 3.8e7,
        "aluminium": 3.8e7,
        "brass": 1.5e7,
    }}
    mat_key = str(CFG.get("housing_material", "silver") or "silver").strip().lower()
    sigma_sm = mat_sigma.get(mat_key, 6.1e7)
    try:
        all_faces = [int(f) for f in (oEditor.GetFaceIDs("WG_AirVolume") or [])]
        wall_faces = [f for f in all_faces if f not in port_face_ids]
        if wall_faces:
            oBoundary.AssignFiniteCond([
                "NAME:WG_Walls_Cond",
                "Faces:=", wall_faces,
                "UseMaterial:=", False,
                "Conductivity:=", str(sigma_sm),
                "Permeability:=", "1",
                "Roughness:=", "0um",
                "UseThickness:=", False,
                "InfGroundPlane:=", False,
            ])
    except Exception:
        pass

    # DrivenModal Setup + Interpolating/Fast Sweep
    oAnalysis = oDesign.GetModule("AnalysisSetup")
    oAnalysis.InsertSetup("HfssDriven", [
        "NAME:Setup1",
        "Frequency:=", str(CFG["f0_ghz"]) + "GHz",
        "MaxDeltaS:=", float(CFG.get("max_delta_s", 0.01)),
        "MaximumPasses:=", int(CFG.get("max_passes", 18)),
        "MinimumPasses:=", {min_passes},
        "MinimumConvergedPasses:=", {min_conv_passes},
    ])
    oAnalysis.InsertFrequencySweep("Setup1", [
{sweep_block}
    ])
    if worker_proj is None and not CFG.get("attach_existing"):
        oProject.SaveAs(CFG["project_path"], True)
    if CFG.get("run_simulation", True) and not skip_solve:
        _write_status("solving", "波导膜片 HFSS 建模与 TE10 波端口就绪，正在执行 DrivenModal 扫频仿真...")
        oDesign.AnalyzeAll()
        oSolutions = oDesign.GetModule("Solutions")
        # Keep DoRenorm=False to preserve dispersive TE10 waveguide modal impedance (never renormalize to 50 ohm!)
        for sweep_key in ("Setup1 : Sweep1", "Setup1:Sweep1"):
            try:
                oSolutions.ExportNetworkData("", [sweep_key], 3, CFG["s2p_path"], ["All"], False, 50, "S", -1, 0, 15, True, True, False)
                break
            except Exception:
                continue
        _write_status("completed", "矩形波导膜片 HFSS 仿真已完成并导出 Touchstone .s2p。", ports_created=["Port1", "Port2"])
    else:
        _write_status("ready", "矩形波导膜片 HFSS 原生模型、TE10 波端口与 Setup1 已创建就绪。", ports_created=["Port1", "Port2"])


def _acquire_com_lock(timeout_s=600.0):
    lp = CFG.get("com_lock_path") or ""
    if not lp:
        return None
    import time as _t
    use_msvcrt = False
    if os.name == "nt":
        try:
            import msvcrt as _msvcrt
            use_msvcrt = hasattr(_msvcrt, "locking") and hasattr(_msvcrt, "LK_NBLCK")
        except Exception:
            use_msvcrt = False
    if os.name == "nt" and not use_msvcrt:
        start = _t.time()
        notified = False
        try:
            from System.IO import FileStream, FileMode, FileAccess, FileShare
        except Exception:
            return None
        while True:
            try:
                return FileStream(lp, FileMode.OpenOrCreate, FileAccess.ReadWrite, getattr(FileShare, "None"))
            except Exception:
                if not notified:
                    _write_status("queued", "Waiting for active HFSS COM operation to finish...")
                    notified = True
                if _t.time() - start > timeout_s:
                    raise RuntimeError("Timed out waiting for HFSS COM lock (%ds)." % int(timeout_s))
                _t.sleep(0.25)
    fp = open(lp, "a+b")
    fp.seek(0, 2)
    if fp.tell() == 0:
        fp.write(b" ")
        fp.flush()
    start = _t.time()
    notified = False
    while True:
        try:
            fp.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fp
        except (IOError, OSError):
            if not notified:
                _write_status("queued", "Waiting for active HFSS COM operation to finish...")
                notified = True
            if _t.time() - start > timeout_s:
                fp.close()
                raise RuntimeError("Timed out waiting for HFSS COM lock (%ds)." % int(timeout_s))
            _t.sleep(0.25)


def _release_com_lock(fp):
    if fp is None:
        return
    if hasattr(fp, "Dispose"):
        try:
            fp.Close()
        except Exception:
            pass
        try:
            fp.Dispose()
        except Exception:
            pass
        return
    try:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt
            if hasattr(msvcrt, "locking"):
                msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fp.close()
    except Exception:
        pass


def _release_job_lease():
    sp = CFG.get("status_path") or ""
    if not sp:
        return
    try:
        lease_p = os.path.join(os.path.dirname(sp), ".job_lease.json")
        if os.path.isfile(lease_p):
            os.remove(lease_p)
    except Exception:
        pass


def _bootstrap_run():
    desktop = globals().get("oDesktop")
    script_env = None
    lock_held = None
    try:
        lock_held = _acquire_com_lock()
        if desktop is None:
            if CFG.get("attach_existing"):
                import win32com.client
                oAnsoftApp = win32com.client.Dispatch(CFG.get("com_prog_id") or "Ansoft.ElectronicsDesktop")
                desktop = oAnsoftApp.GetAppDesktop()
            else:
                import ScriptEnv
                ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
                script_env = ScriptEnv
                desktop = globals().get("oDesktop") or getattr(ScriptEnv, "oDesktop", None)
        if desktop is not None:
            run_waveguide_hfss(desktop)
    except Exception as exc:
        _write_status("error", "波导 HFSS 建模失败: %s" % str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if script_env is not None:
            try:
                script_env.Shutdown()
            except Exception:
                pass
        _release_com_lock(lock_held)
        _release_job_lease()


if "__WORKER_PROJECT__" in globals():
    if "oDesktop" in globals():
        run_waveguide_hfss(oDesktop)
elif __name__ == "__main__" or "oDesktop" in globals():
    _bootstrap_run()
'''


@dataclass(frozen=True)
class CircularWaveguide3DParams:
    """Parametric 3D geometry for an N-cavity TE111 direct-coupled circular waveguide iris filter."""

    order: int
    radius_mm: float
    cavity_lengths_mm: tuple[float, ...]
    iris_diameters_mm: tuple[float, ...]
    iris_thickness_mm: float = 1.5
    wall_thickness_mm: float = 2.0
    port_stub_length_mm: float = 7.0
    dual_mode: bool = False
    housing_material: str = "silver"
    requested_radius_mm: float | None = None
    radius_auto_corrected: bool = False
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.order < 2 or self.order > 16:
            raise ValueError(f"Circular waveguide order must be in [2, 16], got {self.order}.")
        if len(self.cavity_lengths_mm) != self.order:
            raise ValueError("len(cavity_lengths_mm) must equal order.")
        if len(self.iris_diameters_mm) != self.order + 1:
            raise ValueError("len(iris_diameters_mm) must equal order + 1.")
        if self.radius_mm <= 0.5 or self.iris_thickness_mm <= 0.05 or self.wall_thickness_mm <= 0.2:
            raise ValueError("Circular waveguide radius, iris thickness, and wall thickness must be positive.")
        d_lo = 0.08 * self.radius_mm
        d_hi = 2.0 * self.radius_mm - 0.10
        for idx, d_ap in enumerate(self.iris_diameters_mm):
            if not (d_lo <= d_ap < d_hi):
                raise ValueError(
                    f"iris_diameters_mm[{idx}] ({d_ap}) must lie strictly inside "
                    f"[0.08*R, 2*R - 0.10] = [{d_lo:.3f}, {d_hi:.3f}) for radius_mm={self.radius_mm:.3f}."
                )


def _circular_cradle_saddle_yz(
    r_out: float,
    half_w: float,
    z_bot: float,
    segments: int = 36,
) -> tuple[tuple[float, float], ...]:
    """Build CCW (Y, Z) polygon for a mounting cradle whose concave top conforms exactly to the outer N-gon barrel."""
    k = max(12, int(segments))
    hw = min(float(half_w), 0.92 * float(r_out))
    ring_yz = [
        (r_out * math.cos(2.0 * math.pi * i / k), r_out * math.sin(2.0 * math.pi * i / k))
        for i in range(k)
    ]

    def _intersect_lower_y(y_tgt: float) -> float:
        for idx in range(k):
            y0, z0 = ring_yz[idx]
            y1, z1 = ring_yz[(idx + 1) % k]
            if min(z0, z1) > 1e-9:
                continue
            if (y0 - 1e-12 <= y_tgt <= y1 + 1e-12) or (y1 - 1e-12 <= y_tgt <= y0 + 1e-12):
                dy = y1 - y0
                if abs(dy) < 1e-12:
                    z_hit = min(z0, z1)
                else:
                    t = (y_tgt - y0) / dy
                    z_hit = z0 + t * (z1 - z0)
                if z_hit <= 1e-9:
                    return z_hit
        return -math.sqrt(max(0.0, r_out * r_out - y_tgt * y_tgt))

    z_left = _intersect_lower_y(-hw)
    z_right = _intersect_lower_y(hw)
    interior = sorted(
        (
            (yv, zv)
            for yv, zv in ring_yz
            if zv < 0.0 and (-hw + 2e-5 < yv < hw - 2e-5)
        ),
        key=lambda p: p[0],
    )
    top_arc_right_to_left = [(hw, z_right), *reversed(interior), (-hw, z_left)]
    return ((-hw, z_bot), (hw, z_bot), *top_arc_right_to_left)


def _circular_annular_arc_yz(
    r_inner: float,
    r_outer: float,
    m_start: int,
    m_end: int,
    segments: int = 36,
) -> tuple[tuple[float, float], ...]:
    """Build a closed CCW 2D (Y, Z) annular sector polygon on exact N-gon barrel vertices."""
    k = max(12, int(segments))
    outer_pts = [
        (
            r_outer * math.cos(2.0 * math.pi * (m % k) / k),
            r_outer * math.sin(2.0 * math.pi * (m % k) / k),
        )
        for m in range(m_start, m_end + 1)
    ]
    inner_pts = [
        (
            r_inner * math.cos(2.0 * math.pi * (m % k) / k),
            r_inner * math.sin(2.0 * math.pi * (m % k) / k),
        )
        for m in range(m_end, m_start - 1, -1)
    ]
    return (*outer_pts, *inner_pts)


def build_circular_waveguide_model(params: CircularWaveguide3DParams) -> Filter3DModel:
    """Build a watertight, zero-overlap 3D TE111 circular waveguide inductive-iris assembly."""
    n = int(params.order)
    r_in = float(params.radius_mm)
    tw = max(min(0.8, 0.25 * r_in), float(params.wall_thickness_mm))
    r_out = r_in + tw
    ti = float(params.iris_thickness_mm)
    l_stub = max(min(2.5, 0.60 * r_in), float(params.port_stub_length_mm))

    inner_x_len = 2.0 * l_stub + sum(params.cavity_lengths_mm) + (n + 1) * ti
    x0 = -0.5 * inner_x_len
    x1 = +0.5 * inner_x_len
    flange_t = round(max(min(2.0, 1.2 * tw), min(4.5, 1.5 * tw)), 4)
    flange_r = round(r_out + max(min(3.2, 0.55 * r_in), 0.38 * r_in), 4)

    metal_color = "#cbd5e1" if params.housing_material == "silver" else "#d97706"
    barrel_color = "#94a3b8"
    iris_color = "#e2e8f0"
    flange_color = "#64748b"

    parts: list[PartMesh3D] = []

    # 1. Input & Output Circular UG-style Flanges + 4 Circumferential Bolt Dowels each
    for p_idx, (fx0, fx1) in enumerate(((x0 - flange_t, x0), (x1, x1 + flange_t)), start=1):
        parts.append(
            _make_part(
                part_id=f"wg_circ_port{p_idx}_flange",
                name=f"Port {p_idx} Circular Waveguide Flange (Ø{2.0 * flange_r:.1f} mm)",
                category="port",
                material="brass",
                color=flange_color,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(fx0, 0.0, 0.0),
                        axis="x",
                        length=flange_t,
                        r_inner=r_in,
                        r_outer=flange_r,
                        segments=36,
                        dxf_layer="PORTS",
                    )
                ],
            )
        )
        r_bolt = 0.5 * (r_out + flange_r)
        bolt_len = min(0.60, 0.45 * flange_t)
        pin_x = (fx0 - bolt_len) if p_idx == 1 else fx1
        bolt_r = max(min(0.35, 0.12 * (flange_r - r_out)), min(0.85, 0.18 * (flange_r - r_out)))
        for b_idx, ang_deg in enumerate((45.0, 135.0, 225.0, 315.0), start=1):
            rad = math.radians(ang_deg)
            parts.append(
                _make_part(
                    part_id=f"wg_circ_port{p_idx}_bolt_{b_idx}",
                    name=f"Port {p_idx} Flange Alignment Bolt {b_idx}",
                    category="fastener",
                    material="steel",
                    color="#cbd5e1",
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(pin_x, r_bolt * math.cos(rad), r_bolt * math.sin(rad)),
                            axis="x",
                            length=bolt_len,
                            radius=bolt_r,
                            segments=10,
                            dxf_emit=False,
                        )
                    ],
                )
            )

    # 2. Port Stub Cylindrical Barrels: split into kept 280° lower/back/top-ridge shell + removable 80° (-Y, +Z) cutaway shell
    kept_barrel_yz = _circular_annular_arc_yz(r_in, r_out, 18, 46, segments=36)
    cut_barrel_yz = _circular_annular_arc_yz(r_in, r_out, 10, 18, segments=36)
    for s_idx, (sx0, slen) in enumerate(((x0, l_stub), (x1 - l_stub, l_stub)), start=1):
        parts.append(
            _make_part(
                part_id=f"wg_circ_stub_{s_idx}",
                name=f"Circular Waveguide Port {s_idx} Stub Barrel",
                category="housing",
                material=params.housing_material,
                color=barrel_color,
                cutaway_hide=False,
                primitives=[
                    OrientedPrismPrimitive3D(
                        origin=(0.0, 0.0, 0.0),
                        axis="x",
                        points_uv=kept_barrel_yz,
                        w_min=sx0,
                        w_max=sx0 + slen,
                        dxf_layer="OUTLINE",
                        dxf_emit=True,
                    )
                ],
            )
        )
        parts.append(
            _make_part(
                part_id=f"wg_circ_stub_{s_idx}_cut",
                name=f"Circular Waveguide Port {s_idx} Stub Cutaway Window",
                category="lid",
                material=params.housing_material,
                color=barrel_color,
                cutaway_hide=True,
                primitives=[
                    OrientedPrismPrimitive3D(
                        origin=(0.0, 0.0, 0.0),
                        axis="x",
                        points_uv=cut_barrel_yz,
                        w_min=sx0,
                        w_max=sx0 + slen,
                        dxf_layer="OUTLINE",
                        dxf_emit=False,
                    )
                ],
            )
        )

    # 3. Alternating Circular Inductive Iris Diaphragms + Cylindrical Cavity Barrels + Tuning Screws
    cursor = x0 + l_stub
    cav_x_centers: list[float] = []
    iris_x_centers: list[float] = []
    if r_in < 2.5:
        screw_r = round(max(0.02, 0.09 * r_in), 4)
        screw_pen = round(max(0.04, 0.26 * r_in), 4)
    else:
        screw_r = round(max(0.30, min(1.2, 0.09 * r_in)), 3)
        screw_pen = round(max(0.4, min(0.28 * r_in, 2.2)), 3)

    r_apoth = r_in * math.cos(math.pi / 36.0)
    r_in_chord = math.sqrt(max(1e-6, r_apoth * r_apoth - screw_r * screw_r))
    hw_45 = round(0.82 * screw_r, 5)
    r_in_chord_45 = math.sqrt(max(1e-6, r_apoth * r_apoth - hw_45 * hw_45))
    tip_clr = max(0.015, 0.16 * screw_r)
    min_tip_vh = screw_r + tip_clr
    min_tip_45 = hw_45 + math.sqrt(2.0) * (screw_r + tip_clr)
    seat_len = min(max(0.02, 0.12 * tw), 0.25 * max(0.04, r_in_chord - min_tip_vh))
    r_seat_0 = r_in_chord - seat_len
    min_inner_len = min(0.20, 0.35 * max(0.04, r_seat_0 - min_tip_vh))
    tip_start = max(min_tip_vh, min(r_in - screw_pen, r_seat_0 - min_inner_len))
    inner_tuner_len = max(0.02, r_seat_0 - tip_start)
    eff_screw_depth = round(r_in - tip_start, 4)
    outer_tuner_len = round(min(1.2, max(0.18, 0.48 * r_in)), 4) if r_in < 2.5 else 1.2

    for idx in range(n + 1):
        d_ap = float(params.iris_diameters_mm[idx])
        r_ap = 0.5 * d_ap
        ix0, ix1 = cursor, cursor + ti
        iris_x_centers.append(round(0.5 * (ix0 + ix1), 4))
        parts.append(
            _make_part(
                part_id=f"wg_circ_iris_{idx + 1}",
                name=f"Circular Inductive Iris {idx + 1} (Ø{d_ap:.2f} mm)",
                category="iris_wall",
                material=params.housing_material,
                color=iris_color,
                primitives=[
                    AnnularCylinderPrimitive3D(
                        center_start=(ix0, 0.0, 0.0),
                        axis="x",
                        length=ti,
                        r_inner=r_ap,
                        r_outer=r_out,
                        segments=36,
                        dxf_layer="CAVITY_WALLS",
                    )
                ],
            )
        )
        cursor = ix1

        if idx < n:
            l_cav = float(params.cavity_lengths_mm[idx])
            cx_mid = cursor + 0.5 * l_cav
            cav_x_centers.append(round(cx_mid, 4))
            parts.append(
                _make_part(
                    part_id=f"wg_circ_cav_{idx + 1}_barrel",
                    name=f"Circular TE111 Cavity {idx + 1} Barrel (L={l_cav:.2f} mm)",
                    category="housing",
                    material=params.housing_material,
                    color=barrel_color,
                    cutaway_hide=False,
                    primitives=[
                        OrientedPrismPrimitive3D(
                            origin=(0.0, 0.0, 0.0),
                            axis="x",
                            points_uv=kept_barrel_yz,
                            w_min=cursor,
                            w_max=cursor + l_cav,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=True,
                        )
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"wg_circ_cav_{idx + 1}_barrel_cut",
                    name=f"Circular TE111 Cavity {idx + 1} Barrel Cutaway Shell (L={l_cav:.2f} mm)",
                    category="lid",
                    material=params.housing_material,
                    color=barrel_color,
                    cutaway_hide=True,
                    primitives=[
                        OrientedPrismPrimitive3D(
                            origin=(0.0, 0.0, 0.0),
                            axis="x",
                            points_uv=cut_barrel_yz,
                            w_min=cursor,
                            w_max=cursor + l_cav,
                            dxf_layer="CAVITY_WALLS",
                            dxf_emit=False,
                        )
                    ],
                )
            )
            # Split radial tuning screws terminating cleanly at r_in_chord (zero penetration into [r_in, r_out]!)
            parts.append(
                _make_part(
                    part_id=f"wg_circ_cav_{idx + 1}_tuner_v",
                    name=f"Cavity {idx + 1} Vertical TE11 Tuning Screw",
                    category="tuning_screw",
                    material="brass",
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx_mid, 0.0, tip_start),
                            axis="z",
                            length=inner_tuner_len,
                            radius=screw_r,
                            segments=14,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                        CylinderPrimitive3D(
                            center_start=(cx_mid, 0.0, r_out),
                            axis="z",
                            length=outer_tuner_len,
                            radius=screw_r,
                            segments=14,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        ),
                    ],
                )
            )
            parts.append(
                _make_part(
                    part_id=f"wg_circ_cav_{idx + 1}_tuner_v_seat",
                    name=f"Cavity {idx + 1} Vertical TE11 Grounded Wall Seat",
                    category="housing",
                    material="brass",
                    color="#eab308",
                    cutaway_hide=False,
                    primitives=[
                        CylinderPrimitive3D(
                            center_start=(cx_mid, 0.0, r_seat_0),
                            axis="z",
                            length=seat_len,
                            radius=screw_r,
                            segments=14,
                            dxf_layer="TUNING_SCREWS",
                            dxf_emit=False,
                        )
                    ],
                )
            )
            if params.dual_mode:
                # Orthogonal horizontal (+Y) polarization tuning screw + grounded barrel-wall seat
                parts.append(
                    _make_part(
                        part_id=f"wg_circ_cav_{idx + 1}_tuner_h",
                        name=f"Cavity {idx + 1} Orthogonal TE11 Dual-Mode Screw",
                        category="tuning_screw",
                        material="brass",
                        color="#38bdf8",
                        cutaway_hide=False,
                        primitives=[
                            CylinderPrimitive3D(
                                center_start=(cx_mid, tip_start, 0.0),
                                axis="y",
                                length=inner_tuner_len,
                                radius=screw_r,
                                segments=14,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            ),
                            CylinderPrimitive3D(
                                center_start=(cx_mid, r_out, 0.0),
                                axis="y",
                                length=outer_tuner_len,
                                radius=screw_r,
                                segments=14,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            ),
                        ],
                    )
                )
                parts.append(
                    _make_part(
                        part_id=f"wg_circ_cav_{idx + 1}_tuner_h_seat",
                        name=f"Cavity {idx + 1} Orthogonal TE11 Grounded Wall Seat",
                        category="housing",
                        material="brass",
                        color="#38bdf8",
                        cutaway_hide=False,
                        primitives=[
                            CylinderPrimitive3D(
                                center_start=(cx_mid, r_seat_0, 0.0),
                                axis="y",
                                length=seat_len,
                                radius=screw_r,
                                segments=14,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            )
                        ],
                    )
                )
                # 45-degree polarization-coupling radial screw along axis_vec = (0, 1/sqrt(2), 1/sqrt(2))
                inv_rt2 = 1.0 / math.sqrt(2.0)
                min_len_45 = min(0.16, 0.35 * max(0.04, r_in_chord_45 - min_tip_45))
                s_in_0 = max(min_tip_45, min(r_in - 0.72 * screw_pen, r_in_chord_45 - min_len_45))
                s_in_1 = r_in_chord_45
                s_out_0 = r_out
                s_out_1 = r_out + outer_tuner_len

                def _rect_45_yz(sa: float, sb: float, hw: float = hw_45) -> tuple[tuple[float, float], ...]:
                    return (
                        (sa * inv_rt2 + hw * inv_rt2, sa * inv_rt2 - hw * inv_rt2),
                        (sb * inv_rt2 + hw * inv_rt2, sb * inv_rt2 - hw * inv_rt2),
                        (sb * inv_rt2 - hw * inv_rt2, sb * inv_rt2 + hw * inv_rt2),
                        (sa * inv_rt2 - hw * inv_rt2, sa * inv_rt2 + hw * inv_rt2),
                    )

                parts.append(
                    _make_part(
                        part_id=f"wg_circ_cav_{idx + 1}_tuner_45",
                        name=f"Cavity {idx + 1} 45° Polarization-Coupling Screw",
                        category="tuning_screw",
                        material="brass",
                        color="#f59e0b",
                        cutaway_hide=False,
                        primitives=[
                            OrientedPrismPrimitive3D(
                                origin=(0.0, 0.0, 0.0),
                                axis="x",
                                points_uv=_rect_45_yz(s_in_0, s_in_1),
                                w_min=cx_mid - hw_45,
                                w_max=cx_mid + hw_45,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            ),
                            OrientedPrismPrimitive3D(
                                origin=(0.0, 0.0, 0.0),
                                axis="x",
                                points_uv=_rect_45_yz(s_out_0, s_out_1),
                                w_min=cx_mid - hw_45,
                                w_max=cx_mid + hw_45,
                                dxf_layer="TUNING_SCREWS",
                                dxf_emit=False,
                            ),
                        ],
                    )
                )
            cursor += l_cav

    # 4. Concave-Saddle Machined Bench Mounting Cradle conforming to the outer 36-gon waveguide barrel
    cradle_h = round(max(min(1.5, 0.35 * r_out), 0.20 * r_out), 4)
    cradle_w = round(1.1 * r_out, 4)
    cradle_pts_yz = _circular_cradle_saddle_yz(
        r_out=r_out,
        half_w=0.5 * cradle_w,
        z_bot=-(r_out + cradle_h),
        segments=36,
    )
    parts.append(
        _make_part(
            part_id="wg_circ_cradle_base",
            name="Circular Waveguide Mounting Base Rail",
            category="housing",
            material=params.housing_material,
            color=metal_color,
            primitives=[
                OrientedPrismPrimitive3D(
                    origin=(0.0, 0.0, 0.0),
                    axis="x",
                    points_uv=cradle_pts_yz,
                    w_min=x0,
                    w_max=x1,
                    dxf_layer="OUTLINE",
                )
            ],
        )
    )

    bbox = _compute_model_bbox(parts)
    x_port1 = round(x0 - flange_t, 5)
    x_port2 = round(x1 + flange_t, 5)
    fc_te11_mhz = round((1.8411837813406593 * 299792.458) / (2.0 * math.pi * r_in), 2)
    req_r = round(float(params.requested_radius_mm), 4) if params.requested_radius_mm is not None else None
    auto_corr = bool(params.radius_auto_corrected or (req_r is not None and abs(req_r - r_in) > 1e-4))
    warn_list = [str(w) for w in params.warnings if str(w).strip()]
    if auto_corr and not warn_list and req_r is not None:
        fc_req_mhz = (1.8411837813406593 * 299792.458) / (2.0 * math.pi * max(req_r, 1e-3))
        warn_list.append(
            f"输入圆波导半径 {req_r:.3f} mm (fc_TE11={fc_req_mhz:.2f} MHz) 触发 TE11 截止保护，"
            f"已修正为 {r_in:.3f} mm (fc_TE11={fc_te11_mhz:.2f} MHz)。"
        )
    return Filter3DModel(
        filter_kind="waveguide_circular",
        order=n,
        parts=tuple(parts),
        bounding_box_mm=bbox,
        metadata={
            "mode": "TE111",
            "dual_mode": bool(params.dual_mode),
            "coupling_screw_axis_vec": (
                [0.0, round(1.0 / math.sqrt(2.0), 6), round(1.0 / math.sqrt(2.0), 6)]
                if params.dual_mode
                else None
            ),
            "housing_material": params.housing_material,
            "radius_mm": r_in,
            "diameter_mm": round(2.0 * r_in, 4),
            "cutoff_te11_mhz": fc_te11_mhz,
            "requested_radius_mm": req_r,
            "radius_auto_corrected": auto_corr,
            "radius_correction_warning": warn_list[0] if (auto_corr and warn_list) else None,
            "warnings": warn_list,
            "wall_thickness_mm": tw,
            "iris_thickness_mm": ti,
            "port_stub_length_mm": l_stub,
            "iris_diameters_mm": list(params.iris_diameters_mm),
            "cavity_lengths_mm": list(params.cavity_lengths_mm),
            "iris_x_centers_mm": iris_x_centers,
            "cavity_x_centers_mm": cav_x_centers,
            "tuning_screw_depths_mm": [eff_screw_depth] * n,
            "inner_x_min_mm": round(x0, 5),
            "inner_x_max_mm": round(x1, 5),
            "port_x_min_mm": x_port1,
            "port_x_max_mm": x_port2,
            "port_specs": [
                {
                    "port": 1,
                    "name": "Port1",
                    "kind": "waveguide_circ",
                    "axis": "x",
                    "sign": -1.0,
                    "e_dir": "z",
                    "center_mm": [x_port1, 0.0, 0.0],
                    "radius_mm": r_in,
                    "width_mm": round(2.0 * r_in, 5),
                    "height_mm": round(2.0 * r_in, 5),
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
                {
                    "port": 2,
                    "name": "Port2",
                    "kind": "waveguide_circ",
                    "axis": "x",
                    "sign": 1.0,
                    "e_dir": "z",
                    "center_mm": [x_port2, 0.0, 0.0],
                    "radius_mm": r_in,
                    "width_mm": round(2.0 * r_in, 5),
                    "height_mm": round(2.0 * r_in, 5),
                    "deembed_mm": round(l_stub + flange_t, 5),
                },
            ],
            "total_length_mm": round(inner_x_len + 2.0 * flange_t, 3),
        },
    )
