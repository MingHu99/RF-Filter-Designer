"""HFSS coaxial half-symmetry routing (Longitudinal Y=0 Perfect-H vs Folded/CQ Even-Odd) and S1P combiner.

Extracted from ``bridge_em.solvers`` for clean modularity and re-exported there for backwards compatibility.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def resolve_coax_half_symmetry(
    params: Any,
    *,
    symmetry_mode: str = "auto",
) -> tuple[bool, str, str]:
    """Resolve optimal HFSS half-symmetry mode for a coaxial cavity filter.

    Routes folded/CQ models and inline models onto their electromagnetically optimal
    symmetry planes:
    - ``longitudinal_h``: Inline filters with Y=0 centered ports (``end_wall`` / ``bottom_floor``)
      and no off-Y=0 cross features. Slices along ``Y=0`` (``ZX`` plane, ``Y>=0``) with a
      ``Perfect H`` symmetry boundary + ``ChangeImpedanceMult(0.5)``, keeping ALL resonators
      and BOTH semicircular WavePorts in a SINGLE 2-port HFSS solve (works even for even-order
      interdigital or left-right asymmetric filters!).
    - ``even_odd``: Folded/CQ filters (``Y>=0`` across the U-fold plane) or inline ``side_wall``
      filters (``X<=0`` transverse cut). Requires exact left-right mirror symmetry and solves
      ``Even_H`` + ``Odd_E`` 1-port designs combined into exact 2-port S2P.

    Returns ``(ok, resolved_mode, reason)`` where ``resolved_mode`` is one of
    ``'longitudinal_h'``, ``'even_odd'``, or ``'none'``.
    """
    req_mode = str(symmetry_mode or "auto").strip().lower()
    if req_mode == "none":
        return False, "none", "已关闭半模型对称加速。"
    if req_mode not in ("auto", "longitudinal_h", "even_odd"):
        return False, "none", f"不支持的半模型对称模式: {symmetry_mode!r}"

    n = int(params.order)
    if n < 2:
        return False, "none", "阶数小于 2，无法启用半模型对称加速。"

    from bridge_em.coax_params import (
        is_box_grid_coax_params,
        is_cascaded_triplet_coax_params,
        is_cul_de_sac_coax_params,
        is_u_folded_coax_params,
    )

    if is_box_grid_coax_params(params):
        return (
            False,
            "none",
            "Box / Extended Box 2×M 网格滤波器采用对角端口与非对称符号排布，不具备单平面镜像对称，请使用全模型求解。",
        )
    if is_cul_de_sac_coax_params(params):
        return (
            False,
            "none",
            "Cul-de-Sac 交错三排拓扑上下支路耦合极性反相，不具备单平面镜像对称，请使用全模型求解。",
        )
    if is_cascaded_triplet_coax_params(params):
        return (
            False,
            "none",
            "CT 级联三元组交错双排布局（三角偏置顶腔）不具备 Y=0 纵向镜像对称，请使用全模型求解。",
        )

    cross_iris = [(int(i), int(j), float(cw)) for i, j, cw in getattr(params, "cross_iris", ())]
    cross_style = str(getattr(params, "cross_coupling_style", "capacitive_probe"))
    port_face = str(getattr(params, "port_face", "end_wall"))
    use_folded = is_u_folded_coax_params(params)
    if use_folded and (n % 2 == 1):
        return (
            False,
            "none",
            f"奇数阶（N={n}）U 型弯折顶腔跨越 Y=0 错位半窗，建议直接使用全模型求解。",
        )
    has_off_y_cross_screw = (
        (not use_folded)
        and cross_style == "coupling_screw_window"
        and any(abs(i - j) > 1 for i, j, _ in cross_iris)
    )

    can_longitudinal_h = (
        (not use_folded)
        and port_face in ("end_wall", "bottom_floor")
        and (not has_off_y_cross_screw)
    )
    if req_mode == "longitudinal_h":
        if can_longitudinal_h:
            return True, "longitudinal_h", "ok"
        if use_folded:
            return False, "none", "弯折/CQ 拓扑端口分居 Y=0 两侧，无法使用 Y=0 纵向磁壁半模型，请改用奇偶模 (even_odd) 或自动模式。"
        if port_face == "side_wall":
            return False, "none", "直条滤波器侧壁出端口 (side_wall) 位于 -Y 侧，不满足 Y=0 纵向对称，请改用奇偶模 (even_odd) 或自动模式。"
        return False, "none", "当前直条非相邻交叉耦合螺钉偏离 Y=0 中心面，无法使用 Y=0 纵向磁壁半模型，请改用全模型或自动模式。"

    if req_mode == "auto" and can_longitudinal_h:
        return True, "longitudinal_h", "ok"

    # Even/Odd mirror symmetry validation (folded/CQ on Y=0, inline side_wall / explicit even_odd on X=0)
    rod_lens = [float(v) for v in params.rod_lengths_mm]
    iris_widths = [float(v) for v in params.iris_widths_mm]
    screw_depths = [float(v) for v in params.tuning_screw_depths_mm]

    from bridge_em.geometry_3d import _resolve_inverted_posts

    inverted_posts: set[int] = _resolve_inverted_posts(params)

    for i in range(n):
        if (i in inverted_posts) != ((n - 1 - i) in inverted_posts):
            inv_list = ", ".join(str(k + 1) for k in sorted(inverted_posts))
            if cross_style == "interdigital_inline":
                msg = (
                    f"偶数阶（N={n}）直条反向交指（interdigital_inline）中，谐振柱 {i + 1} 与镜像位 {n - i} 朝向相反"
                    f"（倒置柱 [{inv_list}]，满足滑移反对称而非平面镜像对称），无法使用 X=0 奇偶模对称（请改用 Y=0 纵向磁壁半模型或全模型）。"
                )
            else:
                msg = (
                    f"当前反向起杆（reversed_post）仅倒置了谐振柱 [{inv_list}]，谐振柱 {i + 1} 与镜像对称柱 {n - i} 朝向相反，"
                    "不满足镜像对称（这正是产生负交叉耦合的原因），请取消勾选「半模型对称加速」改用全模型仿真。"
                )
            return False, "none", msg

    cross_map: dict[tuple[int, int], float] = {}
    for ci, cj, cw in cross_iris:
        if 0 <= ci < n and 0 <= cj < n and ci != cj:
            lo, hi = (ci, cj) if ci < cj else (cj, ci)
            cross_map[(lo, hi)] = cw
    tol = 0.05
    for (lo, hi), cw in cross_map.items():
        m_lo, m_hi = n - 1 - hi, n - 1 - lo
        if (m_lo, m_hi) not in cross_map or abs(cross_map[(m_lo, m_hi)] - cw) > tol:
            msg = (
                f"交叉耦合 ({lo + 1}, {hi + 1}) 缺少镜像对称配对 ({m_lo + 1}, {m_hi + 1}) 或窗宽不对称，"
                "请取消勾选「半模型对称加速」改用全模型仿真。"
            )
            return False, "none", msg

    cross_pens = [(int(i), int(j), float(p)) for i, j, p in getattr(params, "cross_probe_pens_mm", ())]
    pen_map: dict[tuple[int, int], float] = {}
    for ci, cj, pen in cross_pens:
        if 0 <= ci < n and 0 <= cj < n and ci != cj:
            lo, hi = (ci, cj) if ci < cj else (cj, ci)
            pen_map[(lo, hi)] = pen
    for (lo, hi), pen in pen_map.items():
        m_lo, m_hi = n - 1 - hi, n - 1 - lo
        if (m_lo, m_hi) not in pen_map or abs(pen_map[(m_lo, m_hi)] - pen) > tol:
            msg = (
                f"电容跨耦合探针 ({lo + 1}, {hi + 1}) 缺少镜像对称配对 ({m_lo + 1}, {m_hi + 1}) 或插深不对称，"
                "请改用全模型仿真。"
            )
            return False, "none", msg

    from bridge_em.geometry_3d import resolve_iris_screw_diameters, resolve_tuning_screw_diameters

    raw_iris_t = getattr(params, "iris_thicknesses_mm", None)
    iris_thicknesses = [float(v) for v in raw_iris_t] if raw_iris_t else [float(params.iris_thickness_mm)] * (n - 1)
    raw_iris_sc = getattr(params, "iris_screw_depths_mm", None)
    iris_screw_depths = (
        [float(v) for v in raw_iris_sc]
        if raw_iris_sc is not None and len(raw_iris_sc) == n - 1
        else [float(getattr(params, "iris_coupling_screw_depth_mm", 0.0))] * (n - 1)
    )
    tuning_screw_diams = list(resolve_tuning_screw_diameters(params))
    iris_screw_diams = list(resolve_iris_screw_diameters(params))

    for i in range(n // 2):
        if abs(rod_lens[i] - rod_lens[n - 1 - i]) > tol:
            msg = (
                f"谐振柱长度不对称（L{i + 1}={rod_lens[i]:.2f} mm vs L{n - i}={rod_lens[n - 1 - i]:.2f} mm），"
                "请改用全模型仿真。"
            )
            return False, "none", msg
        if abs(screw_depths[i] - screw_depths[n - 1 - i]) > tol:
            msg = (
                f"调谐螺钉深度不对称（d{i + 1}={screw_depths[i]:.2f} mm vs d{n - i}={screw_depths[n - 1 - i]:.2f} mm），"
                "请改用全模型仿真。"
            )
            return False, "none", msg
        if abs(tuning_screw_diams[i] - tuning_screw_diams[n - 1 - i]) > tol:
            msg = (
                f"调谐螺钉直径不对称（Ø{i + 1}={tuning_screw_diams[i]:.2f} mm vs "
                f"Ø{n - i}={tuning_screw_diams[n - 1 - i]:.2f} mm），请改用全模型仿真。"
            )
            return False, "none", msg
    is_open_ch = getattr(params, "channel_mode", "iris_septum") == "open_channel"
    if is_open_ch:
        pitches = [float(v) for v in (getattr(params, "post_spacings_mm", None) or ())]
        if len(pitches) == n - 1:
            for i in range((n - 1) // 2):
                if abs(pitches[i] - pitches[n - 2 - i]) > tol:
                    msg = (
                        f"交指杆节距不对称（s_{i + 1}_{i + 2}={pitches[i]:.3f} mm vs "
                        f"s_{n - 1 - i}_{n - i}={pitches[n - 2 - i]:.3f} mm），请改用全模型仿真。"
                    )
                    return False, "none", msg
        end_clrs = getattr(params, "end_wall_clearances_mm", None)
        if end_clrs is not None and len(end_clrs) == 2 and abs(float(end_clrs[0]) - float(end_clrs[1])) > tol:
            msg = (
                f"输入/输出端壁净距不对称（s_end_in={float(end_clrs[0]):.3f} mm vs "
                f"s_end_out={float(end_clrs[1]):.3f} mm），请改用全模型仿真。"
            )
            return False, "none", msg
    else:
        for i in range((n - 1) // 2):
            if abs(iris_widths[i] - iris_widths[n - 2 - i]) > tol:
                msg = (
                    f"主耦合窗宽不对称（Iris {i + 1}-{i + 2}={iris_widths[i]:.2f} mm vs "
                    f"Iris {n - 1 - i}-{n - i}={iris_widths[n - 2 - i]:.2f} mm），请改用全模型仿真。"
                )
                return False, "none", msg
            if abs(iris_screw_depths[i] - iris_screw_depths[n - 2 - i]) > tol:
                msg = (
                    f"主耦合螺钉深度不对称（Iris {i + 1}-{i + 2}={iris_screw_depths[i]:.2f} mm vs "
                    f"Iris {n - 1 - i}-{n - i}={iris_screw_depths[n - 2 - i]:.2f} mm），请改用全模型仿真。"
                )
                return False, "none", msg
            if abs(iris_screw_diams[i] - iris_screw_diams[n - 2 - i]) > tol:
                msg = (
                    f"主耦合螺钉直径不对称（Iris {i + 1}-{i + 2}=Ø{iris_screw_diams[i]:.2f} mm vs "
                    f"Iris {n - 1 - i}-{n - i}=Ø{iris_screw_diams[n - 2 - i]:.2f} mm），请改用全模型仿真。"
                )
                return False, "none", msg
            if abs(iris_thicknesses[i] - iris_thicknesses[n - 2 - i]) > tol:
                msg = (
                    f"耦合隔墙厚度不对称（Iris {i + 1}-{i + 2}={iris_thicknesses[i]:.2f} mm vs "
                    f"Iris {n - 1 - i}-{n - i}={iris_thicknesses[n - 2 - i]:.2f} mm），请改用全模型仿真。"
                )
                return False, "none", msg
    if abs(float(params.tap_heights_mm[0]) - float(params.tap_heights_mm[1])) > tol:
        msg = (
            f"输入/输出内抽头高度不对称（{float(params.tap_heights_mm[0]):.2f} vs "
            f"{float(params.tap_heights_mm[1]):.2f} mm），请改用全模型仿真。"
        )
        return False, "none", msg
    if params.port_heights_mm is not None and (
        abs(float(params.port_heights_mm[0]) - float(params.port_heights_mm[1])) > tol
    ):
        msg = (
            f"输入/输出外端口高度不对称（{float(params.port_heights_mm[0]):.2f} vs "
            f"{float(params.port_heights_mm[1]):.2f} mm），请改用全模型仿真。"
        )
        return False, "none", msg
    return True, "even_odd", "ok"


def check_coax_half_symmetry(
    params: Any,
    *,
    symmetry_mode: str = "auto",
) -> tuple[bool, str]:
    """Check whether a coaxial cavity filter is eligible for half-model symmetry acceleration.

    Returns ``(True, 'ok')`` when eligible, or ``(False, chinese_reason)`` explaining the exact asymmetry.
    """
    ok, _resolved_mode, reason = resolve_coax_half_symmetry(params, symmetry_mode=symmetry_mode)
    return ok, reason


def combine_even_odd_s1p_to_s2p(
    even_s1p_path: str | Path,
    odd_s1p_path: str | Path,
    out_s2p_path: str | Path,
) -> int:
    """Synthesize an exact 2-port Touchstone .s2p from Even (Perfect H) and Odd (Perfect E) 1-port .s1p files.

    Uses exact symmetric network superposition:
        S11 = S22 = 0.5 * (Gamma_even + Gamma_odd)
        S21 = S12 = 0.5 * (Gamma_even - Gamma_odd)
    Returns the number of synthesized frequency points.
    """
    unit_scale = {"hz": 1e-9, "khz": 1e-6, "mhz": 1e-3, "ghz": 1.0}

    def _parse_s1p(path: Path) -> tuple[float, list[tuple[float, complex]]]:
        z0 = 50.0
        fmt = "ma"
        f_mult = 1.0
        tokens: list[float] = []
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line[1:].strip().lower().split()
                for idx, tok in enumerate(parts):
                    if tok in unit_scale:
                        f_mult = unit_scale[tok]
                    elif tok in ("ri", "ma", "db"):
                        fmt = tok
                    elif tok == "r" and idx + 1 < len(parts):
                        try:
                            z0 = float(parts[idx + 1])
                        except ValueError:
                            z0 = 50.0
                continue
            for tok in line.split():
                tokens.append(float(tok))
        if len(tokens) < 3 or len(tokens) % 3 != 0:
            raise ValueError(f"Invalid 1-port Touchstone data in {path}")
        pts: list[tuple[float, complex]] = []
        for i in range(0, len(tokens), 3):
            f_ghz = tokens[i] * f_mult
            a, b = tokens[i + 1], tokens[i + 2]
            if fmt == "ri":
                g = complex(a, b)
            elif fmt == "ma":
                rad = math.radians(b)
                g = complex(a * math.cos(rad), a * math.sin(rad))
            else:
                mag = 10.0 ** (a / 20.0)
                rad = math.radians(b)
                g = complex(mag * math.cos(rad), mag * math.sin(rad))
            pts.append((f_ghz, g))
        return z0, pts

    z0_e, even_pts = _parse_s1p(Path(even_s1p_path))
    z0_o, odd_pts = _parse_s1p(Path(odd_s1p_path))
    if not even_pts or len(even_pts) != len(odd_pts):
        raise ValueError(
            f"Even/Odd S1P point count mismatch ({len(even_pts)} vs {len(odd_pts)})."
        )
    # Exact Möbius bilinear renormalization of Gamma_odd from Z0_odd to Z0_even if Z0 differs
    need_renorm = abs(z0_o - z0_e) > 1e-3 and (z0_o + z0_e) > 1e-12
    r_z0 = (z0_o - z0_e) / (z0_o + z0_e) if need_renorm else 0.0
    out_lines = [
        "! Synthesized exact 2-port S-parameters from Even (Perfect H) & Odd (Perfect E) half-models",
        f"# GHz S RI R {z0_e:g}",
    ]
    for (fe, ge), (fo, go) in zip(even_pts, odd_pts, strict=True):
        if abs(fe - fo) > 1e-4:
            raise ValueError(f"Even/Odd S1P frequency grid mismatch ({fe} GHz vs {fo} GHz).")
        if need_renorm:
            go = (go + r_z0) / (1.0 + r_z0 * go)
        s11 = 0.5 * (ge + go)
        s21 = 0.5 * (ge - go)
        out_lines.append(
            f"{fe:.8f} {s11.real:.8e} {s11.imag:.8e} {s21.real:.8e} {s21.imag:.8e} "
            f"{s21.real:.8e} {s21.imag:.8e} {s11.real:.8e} {s11.imag:.8e}"
        )
    Path(out_s2p_path).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return len(even_pts)


_EMBEDDED_S1P_COMBINER_CODE = (
    "def combine_even_odd_s1p_to_s2p(even_path, odd_path, out_path):\n"
    "    unit_scale = {'hz': 1e-9, 'khz': 1e-6, 'mhz': 1e-3, 'ghz': 1.0}\n"
    "    def _parse(p):\n"
    "        z0, fmt, f_mult, toks = 50.0, 'ma', 1.0, []\n"
    "        with open(p, 'r') as fp:\n"
    "            for raw in fp:\n"
    "                line = raw.split('!', 1)[0].strip()\n"
    "                if not line:\n"
    "                    continue\n"
    "                if line.startswith('#'):\n"
    "                    parts = line[1:].strip().lower().split()\n"
    "                    for idx, tok in enumerate(parts):\n"
    "                        if tok in unit_scale:\n"
    "                            f_mult = unit_scale[tok]\n"
    "                        elif tok in ('ri', 'ma', 'db'):\n"
    "                            fmt = tok\n"
    "                        elif tok == 'r' and idx + 1 < len(parts):\n"
    "                            try:\n"
    "                                z0 = float(parts[idx + 1])\n"
    "                            except Exception:\n"
    "                                z0 = 50.0\n"
    "                    continue\n"
    "                for tok in line.split():\n"
    "                    toks.append(float(tok))\n"
    "        if len(toks) < 3 or len(toks) % 3 != 0:\n"
    "            raise RuntimeError('Invalid 1-port Touchstone file: %s' % p)\n"
    "        pts = []\n"
    "        for i in range(0, len(toks), 3):\n"
    "            fg = toks[i] * f_mult\n"
    "            a, b = toks[i + 1], toks[i + 2]\n"
    "            if fmt == 'ri':\n"
    "                g = complex(a, b)\n"
    "            elif fmt == 'ma':\n"
    "                rad = math.radians(b)\n"
    "                g = complex(a * math.cos(rad), a * math.sin(rad))\n"
    "            else:\n"
    "                mag = 10.0 ** (a / 20.0)\n"
    "                rad = math.radians(b)\n"
    "                g = complex(mag * math.cos(rad), mag * math.sin(rad))\n"
    "            pts.append((fg, g))\n"
    "        return z0, pts\n"
    "    z0_e, ev = _parse(even_path)\n"
    "    z0_o, od = _parse(odd_path)\n"
    "    if (not ev) or len(ev) != len(od):\n"
    "        raise RuntimeError('Even/Odd S1P point mismatch: %d vs %d' % (len(ev), len(od)))\n"
    "    need_renorm = abs(z0_o - z0_e) > 1e-3 and (z0_o + z0_e) > 1e-12\n"
    "    r_z0 = (z0_o - z0_e) / (z0_o + z0_e) if need_renorm else 0.0\n"
    "    lines = [\n"
    "        '! Synthesized 2-port S2P from Even (Perfect H) & Odd (Perfect E) half-models',\n"
    "        '# GHz S RI R %g' % z0_e,\n"
    "    ]\n"
    "    for idx in range(len(ev)):\n"
    "        fe, ge = ev[idx]\n"
    "        fo, go = od[idx]\n"
    "        if abs(fe - fo) > 1e-4:\n"
    "            raise RuntimeError('Even/Odd S1P frequency mismatch: %s vs %s' % (fe, fo))\n"
    "        if need_renorm:\n"
    "            go = (go + r_z0) / (1.0 + r_z0 * go)\n"
    "        s11 = 0.5 * (ge + go)\n"
    "        s21 = 0.5 * (ge - go)\n"
    "        lines.append('%.8f %.8e %.8e %.8e %.8e %.8e %.8e %.8e %.8e' % (\n"
    "            fe, s11.real, s11.imag, s21.real, s21.imag, s21.real, s21.imag, s11.real, s11.imag\n"
    "        ))\n"
    "    with open(out_path, 'w') as fp:\n"
    "        fp.write('\\n'.join(lines) + '\\n')\n"
    "    return len(ev)\n"
    "\n"
)


