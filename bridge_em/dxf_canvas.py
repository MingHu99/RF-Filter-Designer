"""AutoCAD R12 (AC1009, mm, GB/T 14691) Low-Level 2D DXF Canvas & Serializer (P2-2).

Decoupled from coaxial/PCB/waveguide view-projection geometry so ``dxf_export.py``,
``dxf_pcb.py``, and future CAD drawers share a single, pure-ASCII R12 canvas and header/table
serializer without circular imports.
"""

from __future__ import annotations

import io
import math
import re
from collections.abc import Sequence

_GB_TEXT_STYLE = "GB_FANGSONG"
_GB_PRIMARY_FONT = "gbenor.shx"
_GB_BIG_FONT = "gbcbig.shx"
_GB_WIDTH_FACTOR = 0.70

_DXF_LAYERS: tuple[tuple[str, int, str], ...] = (
    ("OUTLINE", 7, "CONTINUOUS"),
    ("COPPER_TOP", 30, "CONTINUOUS"),
    ("CAVITY_WALLS", 4, "CONTINUOUS"),
    ("RESONATORS", 2, "CONTINUOUS"),
    ("PORTS", 1, "CONTINUOUS"),
    ("TUNING_SCREWS", 6, "CONTINUOUS"),
    ("THREAD_MINOR", 8, "CONTINUOUS"),
    ("HATCH_SECTION", 8, "CONTINUOUS"),
    ("HIDDEN", 9, "DASHED"),
    ("SPLIT_LINE", 5, "CENTER"),
    ("CENTERLINES", 3, "CENTER"),
    ("DIMENSIONS", 3, "CONTINUOUS"),
    ("ANNOTATIONS", 7, "CONTINUOUS"),
    ("GDT_CALLOUTS", 5, "CONTINUOUS"),
    ("DIELECTRIC", 30, "CONTINUOUS"),
    ("ASSEMBLY_REF", 8, "CONTINUOUS"),
)

_U_ESC_RE = re.compile(r"\\U\+([0-9A-Fa-f]{4})")


def encode_dxf_gb_text(text: str) -> str:
    """Encode Chinese & mechanical symbols to pure-ASCII AutoCAD R12 (AC1009) escapes."""
    out: list[str] = []
    for ch in text:
        if ch in ("Ø", "∅", "Φ"):
            out.append("%%C")
        elif ch == "±":
            out.append("%%P")
        elif ch == "°":
            out.append("%%D")
        elif ord(ch) < 128:
            out.append(ch)
        else:
            out.append(f"\\U+{ord(ch):04X}")
    return "".join(out)


def decode_dxf_gb_text(text: str) -> str:
    """Decode AutoCAD ``\\U+XXXX`` and ``%%C/%%P/%%D`` escapes back to readable Unicode."""
    s = _U_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
    return s.replace("%%C", "Ø").replace("%%P", "±").replace("%%D", "°")


def _display_char_units(text: str) -> float:
    """Approximate visual width in em-units (CJK full-width ~1.0, ASCII ~0.60) with GB 0.70 width factor."""
    units = 0.0
    for ch in text:
        units += 1.0 if ord(ch) >= 128 else 0.60
    return max(0.75, units * _GB_WIDTH_FACTOR)


def _fmt_mm(val: float) -> str:
    return f"{val:.2f}".rstrip("0").rstrip(".") if abs(val - round(val, 2)) < 1e-6 else f"{val:.2f}"


def _dxf_pair(buf: io.StringIO, code: int, value: str | float) -> None:
    if isinstance(value, float) and not isinstance(value, int):
        clean = 0.0 if abs(value) < 1e-13 else value
        buf.write(f"{code:3d}\n{clean:.6f}\n")
    else:
        buf.write(f"{code:3d}\n{value}\n")


class _DxfCanvas:
    """Strict AC1009 (R12) 2D entity buffer tracking exact planar drawing extents ($EXTMIN / $EXTMAX)."""

    def __init__(self, init_min: tuple[float, float, float], init_max: tuple[float, float, float]) -> None:
        self.buf = io.StringIO()
        self.min_x = float(init_min[0])
        self.min_y = float(init_min[1])
        self.min_z = 0.0
        self.max_x = float(init_max[0])
        self.max_y = float(init_max[1])
        self.max_z = 0.0

    def _include_pt(self, x: float, y: float) -> None:
        fx = float(x)
        fy = float(y)
        self.min_x = min(self.min_x, fx)
        self.max_x = max(self.max_x, fx)
        self.min_y = min(self.min_y, fy)
        self.max_y = max(self.max_y, fy)

    def closed_polyline(self, layer: str, pts_xy: Sequence[tuple[float, float]]) -> None:
        _dxf_pair(self.buf, 0, "POLYLINE")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 66, 1)
        _dxf_pair(self.buf, 10, 0.0)
        _dxf_pair(self.buf, 20, 0.0)
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 70, 1)  # Closed polyline flag
        for x, y in pts_xy:
            self._include_pt(x, y)
            _dxf_pair(self.buf, 0, "VERTEX")
            _dxf_pair(self.buf, 8, layer)
            _dxf_pair(self.buf, 10, float(x))
            _dxf_pair(self.buf, 20, float(y))
            _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 0, "SEQEND")
        _dxf_pair(self.buf, 8, layer)

    def rect(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        if xb - xa <= 1e-6 or yb - ya <= 1e-6:
            return
        self.closed_polyline(layer, ((xa, ya), (xb, ya), (xb, yb), (xa, yb)))

    def circle(self, layer: str, cx: float, cy: float, radius: float) -> None:
        r = float(radius)
        if r <= 1e-6:
            return
        self._include_pt(cx - r, cy - r)
        self._include_pt(cx + r, cy + r)
        _dxf_pair(self.buf, 0, "CIRCLE")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 10, float(cx))
        _dxf_pair(self.buf, 20, float(cy))
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 40, r)

    def arc(
        self,
        layer: str,
        cx: float,
        cy: float,
        radius: float,
        start_deg: float,
        end_deg: float,
    ) -> None:
        r = float(radius)
        if r <= 1e-6:
            return
        self._include_pt(cx - r, cy - r)
        self._include_pt(cx + r, cy + r)
        _dxf_pair(self.buf, 0, "ARC")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 10, float(cx))
        _dxf_pair(self.buf, 20, float(cy))
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 40, r)
        _dxf_pair(self.buf, 50, float(start_deg))
        _dxf_pair(self.buf, 51, float(end_deg))

    def line(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        self._include_pt(x0, y0)
        self._include_pt(x1, y1)
        _dxf_pair(self.buf, 0, "LINE")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 10, float(x0))
        _dxf_pair(self.buf, 20, float(y0))
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 11, float(x1))
        _dxf_pair(self.buf, 21, float(y1))
        _dxf_pair(self.buf, 31, 0.0)

    def solid_tri(
        self,
        layer: str,
        p0: tuple[float, float],
        p1: tuple[float, float],
        p2: tuple[float, float],
    ) -> None:
        """Emit a filled 2D SOLID triangle (used for crisp GB/T mechanical arrowheads)."""
        for px, py in (p0, p1, p2):
            self._include_pt(px, py)
        _dxf_pair(self.buf, 0, "SOLID")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 10, float(p0[0]))
        _dxf_pair(self.buf, 20, float(p0[1]))
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 11, float(p1[0]))
        _dxf_pair(self.buf, 21, float(p1[1]))
        _dxf_pair(self.buf, 31, 0.0)
        _dxf_pair(self.buf, 12, float(p2[0]))
        _dxf_pair(self.buf, 22, float(p2[1]))
        _dxf_pair(self.buf, 32, 0.0)
        _dxf_pair(self.buf, 13, float(p2[0]))
        _dxf_pair(self.buf, 23, float(p2[1]))
        _dxf_pair(self.buf, 33, 0.0)

    def text(
        self,
        layer: str,
        x: float,
        y: float,
        height: float,
        content: str,
        *,
        rotation_deg: float = 0.0,
        h_align: str = "left",
        style: str = _GB_TEXT_STYLE,
    ) -> float:
        """Emit GB/T TEXT entity and return its maximum X coordinate."""
        h = max(0.22, float(height))
        est_w = h * _display_char_units(content)
        rot = float(rotation_deg)
        tx = float(x)
        ty = float(y)
        if h_align == "center":
            if abs(rot) < 1e-3:
                tx -= 0.5 * est_w
            elif abs(rot - 90.0) < 1e-3:
                ty -= 0.5 * est_w
        elif h_align == "right":
            if abs(rot) < 1e-3:
                tx -= est_w
            elif abs(rot - 90.0) < 1e-3:
                ty -= est_w

        rad = math.radians(rot)
        ca, sa = math.cos(rad), math.sin(rad)
        corners = (
            (tx, ty),
            (tx + est_w * ca, ty + est_w * sa),
            (tx - h * sa, ty + h * ca),
            (tx + est_w * ca - h * sa, ty + est_w * sa + h * ca),
        )
        max_x_local = tx
        for cx_p, cy_p in corners:
            self._include_pt(cx_p, cy_p)
            max_x_local = max(max_x_local, cx_p)

        _dxf_pair(self.buf, 0, "TEXT")
        _dxf_pair(self.buf, 8, layer)
        _dxf_pair(self.buf, 7, style)
        _dxf_pair(self.buf, 10, tx)
        _dxf_pair(self.buf, 20, ty)
        _dxf_pair(self.buf, 30, 0.0)
        _dxf_pair(self.buf, 40, h)
        _dxf_pair(self.buf, 41, _GB_WIDTH_FACTOR)
        if abs(rot) > 1e-3:
            _dxf_pair(self.buf, 50, rot)
        _dxf_pair(self.buf, 1, encode_dxf_gb_text(content))
        return max_x_local

    def arrow(
        self,
        layer: str,
        tip_x: float,
        tip_y: float,
        dx: float,
        dy: float,
        length: float,
    ) -> None:
        """Draw a filled GB/T 4458.4 narrow arrowhead pointing toward (tip_x, tip_y) along (dx, dy)."""
        norm = math.hypot(dx, dy)
        if norm <= 1e-9 or length <= 1e-6:
            return
        ux, uy = dx / norm, dy / norm
        px, py = -uy, ux
        half_w = 0.22 * length
        bx, by = tip_x - ux * length, tip_y - uy * length
        self.solid_tri(
            layer,
            (tip_x, tip_y),
            (bx + px * half_w, by + py * half_w),
            (bx - px * half_w, by - py * half_w),
        )

    def hatch_rect(
        self,
        layer: str,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        spacing: float,
        angle_deg: float = 45.0,
    ) -> None:
        """Emit clean 45 deg or 135 deg GB/T 4458.6 section hatch lines strictly clipped to rectangle."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        sp = max(0.12, float(spacing))
        if xb - xa <= 1e-4 or yb - ya <= 1e-4:
            return
        m = 1.0 if abs(angle_deg % 180.0 - 45.0) < 45.0 else -1.0
        dc = sp * math.sqrt(2.0)
        if m > 0.0:
            c_min, c_max = ya - xb, yb - xa
        else:
            c_min, c_max = ya + xa, yb + xb
        k_start = math.floor(c_min / dc) + 1
        k_end = math.ceil(c_max / dc) - 1
        for k in range(k_start, k_end + 1):
            c = k * dc
            pts: list[tuple[float, float]] = []
            y_at_xa = m * xa + c
            if ya - 1e-7 <= y_at_xa <= yb + 1e-7:
                pts.append((xa, max(ya, min(yb, y_at_xa))))
            y_at_xb = m * xb + c
            if ya - 1e-7 <= y_at_xb <= yb + 1e-7:
                pts.append((xb, max(ya, min(yb, y_at_xb))))
            x_at_ya = (ya - c) / m
            if xa - 1e-7 <= x_at_ya <= xb + 1e-7:
                pts.append((max(xa, min(xb, x_at_ya)), ya))
            x_at_yb = (yb - c) / m
            if xa - 1e-7 <= x_at_yb <= xb + 1e-7:
                pts.append((max(xa, min(xb, x_at_yb)), yb))
            uniq: list[tuple[float, float]] = []
            for p in pts:
                if not any(math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-5 for q in uniq):
                    uniq.append(p)
            if len(uniq) >= 2:
                self.line(layer, uniq[0][0], uniq[0][1], uniq[1][0], uniq[1][1])

    def dim_horizontal(
        self,
        x0: float,
        x1: float,
        y_ref: float,
        y_dim: float,
        label: str,
        *,
        txt_h: float,
        layer: str = "DIMENSIONS",
        text_above: bool = True,
        outside_text_side: str | None = None,
        shared_side: str | None = None,
    ) -> float:
        """Draw a GB/T 4458.4 horizontal linear dimension from x0..x1 at y_dim without double-stacked arrows."""
        xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
        span = xb - xa
        if span <= 1e-5:
            return xb
        sgn = 1.0 if y_dim >= y_ref else -1.0
        gap_ext = min(0.22, 0.35 * txt_h)
        over_ext = max(0.20, 0.50 * txt_h)
        min_in_arr = max(0.22, 0.65 * txt_h)
        arr_len = min(0.40 * span, max(0.24, 0.85 * txt_h))
        self.line(layer, xa, y_ref + sgn * gap_ext, xa, y_dim + sgn * over_ext)
        self.line(layer, xb, y_ref + sgn * gap_ext, xb, y_dim + sgn * over_ext)

        est_w = txt_h * _display_char_units(label)
        ty = (y_dim + 0.24 * txt_h) if text_above else (y_dim - 1.24 * txt_h)
        arrows_inside = span >= 2.2 * min_in_arr
        shelf_ext = max(0.75 * txt_h, est_w + 0.35 * txt_h)
        max_x_used = xb

        if arrows_inside:
            self.line(layer, xa, y_dim, xb, y_dim)
            self.arrow(layer, xa, y_dim, -1.0, 0.0, arr_len)
            self.arrow(layer, xb, y_dim, 1.0, 0.0, arr_len)
            if outside_text_side == "left":
                self.line(layer, xa - shelf_ext, y_dim, xa, y_dim)
                self.text(layer, xa - 0.20 * txt_h, ty, txt_h, label, h_align="right")
            elif outside_text_side == "right":
                self.line(layer, xb, y_dim, xb + shelf_ext, y_dim)
                max_x_used = max(
                    xb + shelf_ext,
                    self.text(layer, xb + 0.20 * txt_h, ty, txt_h, label, h_align="left"),
                )
            elif outside_text_side == "center" or span >= est_w * 0.90:
                max_x_used = max(
                    xb,
                    self.text(layer, 0.5 * (xa + xb), ty, txt_h, label, h_align="center"),
                )
            else:
                self.line(layer, xb, y_dim, xb + shelf_ext, y_dim)
                max_x_used = max(
                    xb + shelf_ext,
                    self.text(layer, xb + 0.20 * txt_h, ty, txt_h, label, h_align="left"),
                )
        else:
            out_arr = max(0.22, 0.70 * txt_h)
            tail = max(out_arr * 1.25, 0.50 * txt_h)
            x_line_l = xa if shared_side == "left" else (xa - tail)
            x_line_r = xb if shared_side == "right" else (xb + tail)
            self.line(layer, x_line_l, y_dim, x_line_r, y_dim)
            if shared_side != "left":
                self.arrow(layer, xa, y_dim, 1.0, 0.0, out_arr)
            if shared_side != "right":
                self.arrow(layer, xb, y_dim, -1.0, 0.0, out_arr)
            side = outside_text_side or ("left" if shared_side == "right" else "right")
            if side == "left":
                self.text(layer, x_line_l - 0.18 * txt_h, ty, txt_h, label, h_align="right")
            elif side == "center":
                max_x_used = max(
                    x_line_r,
                    self.text(layer, 0.5 * (xa + xb), ty, txt_h, label, h_align="center"),
                )
            else:
                max_x_used = max(
                    x_line_r,
                    self.text(layer, x_line_r + 0.18 * txt_h, ty, txt_h, label, h_align="left"),
                )
        return max_x_used

    def dim_vertical(
        self,
        y0: float,
        y1: float,
        x_ref: float,
        x_dim: float,
        label: str,
        *,
        txt_h: float,
        layer: str = "DIMENSIONS",
    ) -> None:
        """Draw a GB/T 4458.4 vertical linear dimension from y0..y1 at x_dim (text faces left per GB)."""
        ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
        span = yb - ya
        if span <= 1e-5:
            return
        sgn = 1.0 if x_dim >= x_ref else -1.0
        gap_ext = min(0.22, 0.35 * txt_h)
        over_ext = max(0.20, 0.50 * txt_h)
        arr_len = min(0.40 * span, max(0.24, 0.85 * txt_h))
        self.line(layer, x_ref + sgn * gap_ext, ya, x_dim + sgn * over_ext, ya)
        self.line(layer, x_ref + sgn * gap_ext, yb, x_dim + sgn * over_ext, yb)
        if span >= 2.2 * arr_len:
            self.line(layer, x_dim, ya, x_dim, yb)
            self.arrow(layer, x_dim, ya, 0.0, -1.0, arr_len)
            self.arrow(layer, x_dim, yb, 0.0, 1.0, arr_len)
        else:
            out_arr = max(0.22, 0.70 * txt_h)
            tail = max(out_arr * 1.25, 0.50 * txt_h)
            self.line(layer, x_dim, ya - tail, x_dim, yb + tail)
            self.arrow(layer, x_dim, ya, 0.0, 1.0, out_arr)
            self.arrow(layer, x_dim, yb, 0.0, -1.0, out_arr)
        self.text(
            layer,
            x_dim - 0.28 * txt_h,
            0.5 * (ya + yb),
            txt_h,
            label,
            rotation_deg=90.0,
            h_align="center",
        )

    def leader(
        self,
        tip_x: float,
        tip_y: float,
        elbow_x: float,
        elbow_y: float,
        label: str,
        *,
        txt_h: float,
        layer: str = "DIMENSIONS",
    ) -> float:
        """Draw a GB/T mechanical leader callout (arrowhead -> slanted stem -> horizontal shelf + text)."""
        arr_len = max(0.24, 0.80 * txt_h)
        self.arrow(layer, tip_x, tip_y, tip_x - elbow_x, tip_y - elbow_y, arr_len)
        self.line(layer, tip_x, tip_y, elbow_x, elbow_y)
        est_w = txt_h * _display_char_units(label)
        dir_x = 1.0 if elbow_x >= tip_x else -1.0
        shelf_end = elbow_x + dir_x * (est_w + 0.45 * txt_h)
        self.line(layer, elbow_x, elbow_y, shelf_end, elbow_y)
        tx = (elbow_x + 0.18 * txt_h) if dir_x > 0 else (shelf_end + 0.18 * txt_h)
        txt_max_x = self.text(layer, tx, elbow_y + 0.24 * txt_h, txt_h, label, h_align="left")
        return max(elbow_x, shelf_end, txt_max_x)


def serialize_r12_dxf(canvas: _DxfCanvas) -> str:
    """Serialize any ``_DxfCanvas`` into strict AutoCAD R12 (AC1009, mm, GB/T 14691) DXF text."""
    out = io.StringIO()
    _dxf_pair(out, 0, "SECTION")
    _dxf_pair(out, 2, "HEADER")
    _dxf_pair(out, 9, "$ACADVER")
    _dxf_pair(out, 1, "AC1009")
    _dxf_pair(out, 9, "$DWGCODEPAGE")
    _dxf_pair(out, 3, "ANSI_936")
    _dxf_pair(out, 9, "$TEXTSTYLE")
    _dxf_pair(out, 7, _GB_TEXT_STYLE)
    _dxf_pair(out, 9, "$LUNITS")
    _dxf_pair(out, 70, 2)  # 2 = Decimal (Millimetres)
    _dxf_pair(out, 9, "$EXTMIN")
    _dxf_pair(out, 10, canvas.min_x)
    _dxf_pair(out, 20, canvas.min_y)
    _dxf_pair(out, 30, 0.0)
    _dxf_pair(out, 9, "$EXTMAX")
    _dxf_pair(out, 10, canvas.max_x)
    _dxf_pair(out, 20, canvas.max_y)
    _dxf_pair(out, 30, 0.0)
    _dxf_pair(out, 0, "ENDSEC")

    _dxf_pair(out, 0, "SECTION")
    _dxf_pair(out, 2, "TABLES")

    _dxf_pair(out, 0, "TABLE")
    _dxf_pair(out, 2, "LTYPE")
    _dxf_pair(out, 70, 3)
    _dxf_pair(out, 0, "LTYPE")
    _dxf_pair(out, 2, "CONTINUOUS")
    _dxf_pair(out, 70, 0)
    _dxf_pair(out, 3, "Solid line")
    _dxf_pair(out, 72, 65)
    _dxf_pair(out, 73, 0)
    _dxf_pair(out, 40, 0.0)
    _dxf_pair(out, 0, "LTYPE")
    _dxf_pair(out, 2, "CENTER")
    _dxf_pair(out, 70, 0)
    _dxf_pair(out, 3, "Center ____ _ ____ _ ____")
    _dxf_pair(out, 72, 65)
    _dxf_pair(out, 73, 4)
    _dxf_pair(out, 40, 5.0)
    _dxf_pair(out, 49, 2.5)
    _dxf_pair(out, 49, -0.75)
    _dxf_pair(out, 49, 1.0)
    _dxf_pair(out, 49, -0.75)
    _dxf_pair(out, 0, "LTYPE")
    _dxf_pair(out, 2, "DASHED")
    _dxf_pair(out, 70, 0)
    _dxf_pair(out, 3, "Dashed __ __ __ __")
    _dxf_pair(out, 72, 65)
    _dxf_pair(out, 73, 2)
    _dxf_pair(out, 40, 3.0)
    _dxf_pair(out, 49, 2.0)
    _dxf_pair(out, 49, -1.0)
    _dxf_pair(out, 0, "ENDTAB")

    _dxf_pair(out, 0, "TABLE")
    _dxf_pair(out, 2, "LAYER")
    _dxf_pair(out, 70, len(_DXF_LAYERS))
    for layer_name, aci_color, ltype_name in _DXF_LAYERS:
        _dxf_pair(out, 0, "LAYER")
        _dxf_pair(out, 2, layer_name)
        _dxf_pair(out, 70, 0)
        _dxf_pair(out, 62, aci_color)
        _dxf_pair(out, 6, ltype_name)
    _dxf_pair(out, 0, "ENDTAB")

    # Chinese GB/T 14691 Engineering Font STYLE Table (gbenor.shx + gbcbig.shx, width factor 0.70)
    _dxf_pair(out, 0, "TABLE")
    _dxf_pair(out, 2, "STYLE")
    _dxf_pair(out, 70, 2)
    for style_name in ("STANDARD", _GB_TEXT_STYLE):
        _dxf_pair(out, 0, "STYLE")
        _dxf_pair(out, 2, style_name)
        _dxf_pair(out, 70, 0)
        _dxf_pair(out, 40, 0.0)
        _dxf_pair(out, 41, _GB_WIDTH_FACTOR)
        _dxf_pair(out, 50, 0.0)
        _dxf_pair(out, 71, 0)
        _dxf_pair(out, 42, 2.5)
        _dxf_pair(out, 3, _GB_PRIMARY_FONT)
        _dxf_pair(out, 4, _GB_BIG_FONT)
    _dxf_pair(out, 0, "ENDTAB")

    _dxf_pair(out, 0, "ENDSEC")

    _dxf_pair(out, 0, "SECTION")
    _dxf_pair(out, 2, "ENTITIES")
    out.write(canvas.buf.getvalue())
    _dxf_pair(out, 0, "ENDSEC")
    _dxf_pair(out, 0, "EOF")
    return out.getvalue()
