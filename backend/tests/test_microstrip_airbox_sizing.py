"""Ansys-guideline 3D EM AirBox & WavePort sizing tests for Microstrip & SIW HFSS scripts.

Verifies across 2.4 / 10 / 28 GHz and thin (0.254 mm) / standard (0.508 mm) / thick (1.524 mm)
substrates for hairpin, folded-CQ open-loop, SIW (taper & coax-probe), and metal shield modes:
  1. Open-air top height ``air_pad_z`` (~10.5h; 5.1..6.0 mm at 0.508 mm @ 2.4 GHz; <= 0.12*lambda_0
     whenever WavePort clearance permits; strictly >= wp_h + 2h so WavePorts never touch ceiling).
  2. Open-air lateral overhang ``air_pad_xy`` (~4h..6h on +/-Y and unported +/-X; 0 mm on port planes).
  3. Shielded enclosure ``shield_air_h``: explicit ``shield_air_height_mm`` priority, 8h..10h default.
  4. Pure-Python mock execution of both native COM (``hfss_planar_siw.py``) and standalone PyAEDT
     (``hfss_scripts_com.py``) scripts confirming port coplanarity, bottom GND & Radiation BC coverage,
     and clean ``compile(..., 'exec')`` syntax without launching any external EM solver process.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.core.planar_synth import synthesize_microstrip_filter  # noqa: E402
from app.core.siw_synth import synthesize_siw_filter  # noqa: E402
from app.core.synth import synthesize_coupling_matrix  # noqa: E402
from bridge_em.geometry_3d import Microstrip3DParams  # noqa: E402
from bridge_em.hfss_planar_siw import (  # noqa: E402
    C0_MM_GHZ,
    _extract_planar_spec,
    build_native_planar_or_siw_hfss_script,
    compute_planar_airbox_sizing,
)
from bridge_em.hfss_scripts_com import build_pyaedt_hfss_script  # noqa: E402
from bridge_em.microstrip_3d import (  # noqa: E402
    build_microstrip_filter_model,
    microstrip_params_from_synth,
)
from bridge_em.siw_3d import build_siw_filter_model, siw_params_from_synth  # noqa: E402


def _mm_val(expr: Any, var_map: dict[str, float]) -> float:
    if isinstance(expr, (int, float)):
        return float(expr)
    s = str(expr).strip()
    if s in var_map:
        return var_map[s]
    if s.endswith("mm"):
        return float(s[:-2])
    return float(s)


def _extract_embedded_cfg(script_text: str) -> dict[str, Any]:
    m = re.search(r'CFG = json\.loads\("""(.*?)"""\)', script_text, flags=re.DOTALL)
    assert m is not None, "Embedded CFG JSON block missing in planar HFSS script"
    return json.loads(m.group(1).replace("\\\\", "\\"))


class _MockComEditor:
    """In-memory AEDT 3D Modeler recorder with realistic AirTop-minus-Substrate face centers."""

    def __init__(self, var_map: dict[str, float]) -> None:
        self.var_map = var_map
        self.boxes: dict[str, tuple[float, float, float, float, float, float]] = {}
        self.polylines: dict[str, list[tuple[float, float, float]]] = {}
        self.subtracts: list[tuple[str, list[str], bool]] = []
        self._faces: dict[int, tuple[float, float, float]] = {}
        self._obj_faces: dict[str, list[int]] = {}
        self._next_fid = 100

    def _add_face(self, obj_name: str, cx: float, cy: float, cz: float) -> int:
        fid = self._next_fid
        self._next_fid += 1
        self._faces[fid] = (cx, cy, cz)
        self._obj_faces.setdefault(obj_name, []).append(fid)
        return fid

    def _populate_box_faces(
        self, name: str, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
    ) -> None:
        self._obj_faces[name] = []
        mx, my, mz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        self._add_face(name, x0, my, mz)
        self._add_face(name, x1, my, mz)
        self._add_face(name, mx, y0, mz)
        self._add_face(name, mx, y1, mz)
        self._add_face(name, mx, my, z0)
        self._add_face(name, mx, my, z1)

    def CreateBox(self, box_params: list[Any], attrs: list[Any]) -> str:
        p = dict(zip(box_params[1::2], box_params[2::2]))
        a = dict(zip(attrs[1::2], attrs[2::2]))
        name = str(a["Name:="])
        x0 = _mm_val(p["XPosition:="], self.var_map)
        y0 = _mm_val(p["YPosition:="], self.var_map)
        z0 = _mm_val(p["ZPosition:="], self.var_map)
        dx = _mm_val(p["XSize:="], self.var_map)
        dy = _mm_val(p["YSize:="], self.var_map)
        dz = _mm_val(p["ZSize:="], self.var_map)
        self.boxes[name] = (x0, y0, z0, x0 + dx, y0 + dy, z0 + dz)
        self._populate_box_faces(name, x0, y0, z0, x0 + dx, y0 + dy, z0 + dz)
        return name

    def CreatePolyline(self, pl_params: list[Any], attrs: list[Any]) -> str:
        a = dict(zip(attrs[1::2], attrs[2::2]))
        name = str(a["Name:="])
        pts_block = next(x for x in pl_params if isinstance(x, list) and x and x[0] == "NAME:PolylinePoints")
        pts: list[tuple[float, float, float]] = []
        for item in pts_block[1:]:
            d = dict(zip(item[1::2], item[2::2]))
            pts.append(
                (
                    _mm_val(d["X:="], self.var_map),
                    _mm_val(d["Y:="], self.var_map),
                    _mm_val(d["Z:="], self.var_map),
                )
            )
        self.polylines[name] = pts[:-1] if len(pts) > 1 else pts
        return name

    def CreateCylinder(self, cyl_params: list[Any], attrs: list[Any]) -> str:
        a = dict(zip(attrs[1::2], attrs[2::2]))
        return str(a["Name:="])

    def CreateCircle(self, circ_params: list[Any], attrs: list[Any]) -> str:
        a = dict(zip(attrs[1::2], attrs[2::2]))
        return str(a["Name:="])

    def SweepAlongVector(self, *_args: Any) -> None:
        return None

    def ChangeProperty(self, *_args: Any) -> None:
        return None

    def Unite(self, *_args: Any) -> None:
        return None

    def Subtract(self, sel: list[Any], sub_params: list[Any]) -> None:
        sd = dict(zip(sel[1::2], sel[2::2]))
        pd = dict(zip(sub_params[1::2], sub_params[2::2]))
        blank = str(sd["Blank Parts:="])
        tools = [t.strip() for t in str(sd["Tool Parts:="]).split(",") if t.strip()]
        keep = bool(pd["KeepOriginals:="])
        self.subtracts.append((blank, tools, keep))

        # Rebuild exact faces when AirTop subtracts Substrate so face-center BC selection is verified!
        if blank == "AirTop" and "Substrate" in tools and "AirTop" in self.boxes and "Substrate" in self.boxes:
            ax0, ay0, az0, ax1, ay1, az1 = self.boxes["AirTop"]
            bx0, by0, bz0, bx1, by1, bz1 = self.boxes["Substrate"]
            self._obj_faces["AirTop"] = []
            mx, my = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
            # Outer top face (z = az1) and outer +/-Y faces (y = ay0, ay1)
            self._add_face("AirTop", mx, my, az1)
            self._add_face("AirTop", mx, ay0, 0.5 * (az0 + az1))
            self._add_face("AirTop", mx, ay1, 0.5 * (az0 + az1))
            # Outer -X / +X faces (either full wall if padded, or U-shaped upper air face if flush with board)
            if ax0 < bx0 - 1e-4:
                self._add_face("AirTop", ax0, my, 0.5 * (az0 + az1))
                self._add_face("AirTop", bx0, 0.5 * (by0 + by1), 0.5 * (bz0 + bz1))  # internal diel wall
                self._add_face("AirTop", 0.5 * (ax0 + bx0), 0.5 * (by0 + by1), az0)  # bottom -X overhang
            else:
                self._add_face("AirTop", ax0, my, 0.5 * (bz1 + az1))
            if ax1 > bx1 + 1e-4:
                self._add_face("AirTop", ax1, my, 0.5 * (az0 + az1))
                self._add_face("AirTop", bx1, 0.5 * (by0 + by1), 0.5 * (bz0 + bz1))  # internal diel wall
                self._add_face("AirTop", 0.5 * (bx1 + ax1), 0.5 * (by0 + by1), az0)  # bottom +X overhang
            else:
                self._add_face("AirTop", ax1, my, 0.5 * (bz1 + az1))
            # Overhang bottom air-collar faces at z = 0 (-Y and +Y collars)
            if ay0 < by0 - 1e-4:
                self._add_face("AirTop", mx, 0.5 * (ay0 + by0), az0)
                self._add_face("AirTop", 0.5 * (bx0 + bx1), by0, 0.5 * (bz0 + bz1))  # internal diel wall
            if ay1 > by1 + 1e-4:
                self._add_face("AirTop", mx, 0.5 * (by1 + ay1), az0)
                self._add_face("AirTop", 0.5 * (bx0 + bx1), by1, 0.5 * (bz0 + bz1))  # internal diel wall
            # Internal substrate top interface face at z = sub_h (MUST NEVER get Radiation!)
            self._add_face("AirTop", 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bz1)

    def GetFaceIDs(self, obj_name: str) -> list[int]:
        return list(self._obj_faces.get(obj_name, []))

    def GetFaceCenter(self, fid: int) -> list[str]:
        cx, cy, cz = self._faces[int(fid)]
        return [f"{cx:.5f}mm", f"{cy:.5f}mm", f"{cz:.5f}mm"]


class _MockComBoundary:
    def __init__(self) -> None:
        self.finite_conds: list[dict[str, Any]] = []
        self.radiations: list[dict[str, Any]] = []
        self.waveports: list[dict[str, Any]] = []

    @staticmethod
    def _to_dict(args: list[Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"_header": args[0]}
        idx = 1
        while idx + 1 < len(args):
            if isinstance(args[idx], str) and args[idx].endswith(":="):
                out[args[idx]] = args[idx + 1]
                idx += 2
            else:
                idx += 1
        return out

    def AssignFiniteCond(self, args: list[Any]) -> None:
        self.finite_conds.append(self._to_dict(args))

    def AssignRadiation(self, args: list[Any]) -> None:
        self.radiations.append(self._to_dict(args))

    def AssignWavePort(self, args: list[Any]) -> None:
        self.waveports.append(self._to_dict(args))


class _MockComAnalysis:
    def __init__(self) -> None:
        self.setups: list[Any] = []
        self.sweeps: list[Any] = []

    def InsertSetup(self, kind: str, args: list[Any]) -> None:
        self.setups.append((kind, args))

    def InsertFrequencySweep(self, setup_name: str, args: list[Any]) -> None:
        self.sweeps.append((setup_name, args))


class _MockComReport:
    def CreateReport(self, *_args: Any) -> None:
        return None


class _MockComDesign:
    def __init__(self) -> None:
        self.var_map: dict[str, float] = {}
        self.editor = _MockComEditor(self.var_map)
        self.boundary = _MockComBoundary()
        self.analysis = _MockComAnalysis()
        self.report = _MockComReport()

    def SetActiveEditor(self, _name: str) -> _MockComEditor:
        return self.editor

    def GetModule(self, name: str) -> Any:
        if name == "BoundarySetup":
            return self.boundary
        if name == "AnalysisSetup":
            return self.analysis
        return self.report

    def ChangeProperty(self, args: list[Any]) -> None:
        tab = args[1]
        new_props = tab[2][1]
        vname = str(new_props[0]).split(":", 1)[1]
        d = dict(zip(new_props[1::2], new_props[2::2]))
        val_s = str(d["Value:="]).strip()
        if val_s.endswith("mm"):
            self.var_map[vname] = float(val_s[:-2])


class _MockComDefMgr:
    def __init__(self) -> None:
        self.materials: set[str] = set()

    def DoesMaterialExist(self, name: str) -> bool:
        return name in self.materials

    def AddMaterial(self, args: list[Any]) -> None:
        self.materials.add(str(args[0]).split(":", 1)[1])


class _MockComProject:
    def __init__(self) -> None:
        self.def_mgr = _MockComDefMgr()
        self.designs: dict[str, _MockComDesign] = {}
        self.active_design: _MockComDesign | None = None

    def GetTopDesignList(self) -> list[str]:
        return list(self.designs.keys())

    def DeleteDesign(self, name: str) -> None:
        self.designs.pop(name, None)

    def InsertDesign(self, _dtype: str, name: str, _sol: str, _opt: str) -> None:
        self.designs[name] = _MockComDesign()

    def SetActiveDesign(self, name: str) -> _MockComDesign:
        self.active_design = self.designs[name]
        return self.active_design

    def GetDefinitionManager(self) -> _MockComDefMgr:
        return self.def_mgr

    def SaveAs(self, *_args: Any) -> None:
        return None


def _run_native_script_in_mock(script_text: str) -> tuple[dict[str, Any], _MockComDesign, str]:
    """Compile and execute ``build_native_planar_siw`` against pure-Python mock COM objects."""
    ast.parse(script_text)
    code = compile(script_text, "<native_planar_hfss>", "exec")
    ns: dict[str, Any] = {"__name__": "mock_planar_hfss_runner"}
    exec(code, ns)
    proj = _MockComProject()
    design, design_name = ns["build_native_planar_siw"](object(), proj)
    return ns["CFG"], design, design_name


@pytest.mark.parametrize("f0_ghz", [2.4, 10.0, 28.0])
@pytest.mark.parametrize("sub_h_mm", [0.254, 0.508, 1.524])
def test_airbox_sizing_matrix_across_frequencies_and_substrate_thicknesses(
    f0_ghz: float, sub_h_mm: float
) -> None:
    """Verify open-air & shield sizing formulas across 2.4/10/28 GHz and 0.254/0.508/1.524 mm."""
    res = compute_planar_airbox_sizing(sub_h_mm, f0_ghz, shield_enabled=False)
    lambda0_mm = C0_MM_GHZ / f0_ghz
    wp_h = res["wp_h_mm"]
    air_z = res["air_pad_z_mm"]
    air_xy = res["air_pad_xy_mm"]

    # 1. WavePort height strictly 5h..6h
    assert 5.0 * sub_h_mm - 1e-6 <= wp_h <= 6.0 * sub_h_mm + 1e-6

    # 2. Top clearance strictly covers WavePort + 2h (both air_pad_z >= wp_h + 2h AND z_top >= wp_h + 3h)
    assert air_z >= wp_h + 2.0 * sub_h_mm - 1e-6
    assert res["z_top_mm"] - wp_h >= 2.0 * sub_h_mm - 1e-6

    # 3. Upper 0.12 * lambda0 cap holds whenever compatible with WavePort + 2h clearance floor
    if wp_h + 2.0 * sub_h_mm <= 0.12 * lambda0_mm:
        assert air_z <= 0.12 * lambda0_mm + 1e-5
    else:
        assert air_z == pytest.approx(wp_h + 2.0 * sub_h_mm, abs=1e-5)

    # 4. Lateral overhang strictly in [4h, 6h]
    assert 4.0 * sub_h_mm - 1e-6 <= air_xy <= 6.0 * sub_h_mm + 1e-6
    expected_xy = max(4.0 * sub_h_mm, min(0.04 * lambda0_mm, 6.0 * sub_h_mm))
    assert air_xy == pytest.approx(expected_xy, abs=1e-5)

    # 5. Headline 0.508 mm @ 2.4 GHz engineering target window
    if abs(f0_ghz - 2.4) < 1e-6 and abs(sub_h_mm - 0.508) < 1e-6:
        assert 5.1 <= air_z <= 6.0
        assert 2.0 <= air_xy <= 3.1

    # 6. Ultra-thin substrate protection & default shield height in 8h..10h
    assert 8.0 * sub_h_mm - 1e-6 <= res["default_shield_air_h_mm"] <= 10.0 * sub_h_mm + 1e-6


def test_ultra_thin_mmwave_substrate_floor_protection() -> None:
    """Verify ultra-thin (0.10 mm) board retains reasonable air height while honoring 0.12*lambda_0 & wp_h+2h."""
    r_10g = compute_planar_airbox_sizing(0.10, 10.0, shield_enabled=False)
    assert r_10g["air_pad_z_mm"] == pytest.approx(1.5, abs=1e-5)
    assert r_10g["air_pad_z_mm"] >= r_10g["wp_h_mm"] + 0.20

    r_28g = compute_planar_airbox_sizing(0.10, 28.0, shield_enabled=False)
    assert r_28g["air_pad_z_mm"] == pytest.approx(0.12 * (C0_MM_GHZ / 28.0), abs=1e-4)
    assert r_28g["air_pad_z_mm"] >= r_28g["wp_h_mm"] + 0.20


@pytest.mark.parametrize(
    "kind,topology,zeros,f0_mhz,bw_mhz,sub_preset,sub_h_mm",
    [
        ("microstrip_hairpin", "inline", [], 2400.0, 150.0, "rogers_4350b", 0.508),
        ("microstrip_open_loop", "cq", [-1.8j, 1.8j], 2400.0, 140.0, "rogers_4350b", 0.508),
        ("microstrip_hairpin", "inline", [], 10000.0, 600.0, "rogers_4350b", 0.254),
        ("microstrip_open_loop", "cq", [-1.8j, 1.8j], 10000.0, 600.0, "rogers_4003c", 1.524),
        ("microstrip_hairpin", "inline", [], 28000.0, 1400.0, "rogers_5880", 0.254),
    ],
)
def test_microstrip_open_air_coplanarity_waveport_clearance_and_radiation_faces(
    kind: str,
    topology: str,
    zeros: list[complex],
    f0_mhz: float,
    bw_mhz: float,
    sub_preset: str,
    sub_h_mm: float,
) -> None:
    """Execute generated microstrip open-air HFSS scripts in mock COM to verify 3D boxes, ports & BCs."""
    cm = synthesize_coupling_matrix(
        order=4, return_loss_db=20.0, transmission_zeros=zeros, topology=topology
    ).matrix
    synth = synthesize_microstrip_filter(
        cm,
        filter_kind=kind,  # type: ignore[arg-type]
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        substrate_preset=sub_preset,
        height_mm=sub_h_mm,
        shield_enabled=False,
    )
    mdl = build_microstrip_filter_model(microstrip_params_from_synth(synth))
    script = build_native_planar_or_siw_hfss_script(
        mdl,
        project_path=f"exports/{kind}_{int(f0_mhz)}.aedt",
        s2p_out_path=f"exports/{kind}_{int(f0_mhz)}.s2p",
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=bw_mhz,
        run_simulation=False,
    )
    cfg, design, _ = _run_native_script_in_mock(script)
    ed = design.editor
    bd = design.boundary

    bx0, by0, _bz0, bx1, by1, bz1 = ed.boxes["Substrate"]
    ax0, ay0, az0, ax1, ay1, az1 = ed.boxes["AirTop"]
    pad_xy = cfg["air_pad_xy_mm"]
    pad_z = cfg["air_pad_z_mm"]
    assert bz1 == pytest.approx(sub_h_mm, abs=1e-5)
    assert az0 == pytest.approx(0.0, abs=1e-5)
    assert az1 == pytest.approx(sub_h_mm + pad_z, abs=1e-4)

    # +/-Y always padded by pad_xy in [4h, 6h]
    assert by0 - ay0 == pytest.approx(pad_xy, abs=1e-4)
    assert ay1 - by1 == pytest.approx(pad_xy, abs=1e-4)
    assert 4.0 * sub_h_mm - 1e-4 <= pad_xy <= 6.0 * sub_h_mm + 1e-4

    # Ported X sides have 0 mm overhang; unported +X on folded CQ open-loop has pad_xy overhang!
    port_sides = {str(ps["side"]) for ps in cfg["port_specs"]}
    if "-x" in port_sides:
        assert ax0 == pytest.approx(bx0, abs=1e-5)
    else:
        assert bx0 - ax0 == pytest.approx(pad_xy, abs=1e-4)
    if "+x" in port_sides:
        assert ax1 == pytest.approx(bx1, abs=1e-5)
    else:
        assert ax1 - bx1 == pytest.approx(pad_xy, abs=1e-4)

    # Verify WavePorts: exact coplanarity on board edge, height 5h..6h, top clearance >= 2h, no Y-overlap
    assert len(bd.waveports) == 2
    p1_pts = ed.polylines["PortFace_1"]
    p2_pts = ed.polylines["PortFace_2"]
    for idx_p, (ps, pts) in enumerate(zip(cfg["port_specs"], (p1_pts, p2_pts)), start=1):
        pxs = [p[0] for p in pts]
        pys = [p[1] for p in pts]
        pzs = [p[2] for p in pts]
        expected_x = bx0 if ps["side"] == "-x" else bx1
        assert all(abs(x - expected_x) < 1e-4 for x in pxs), f"Port {idx_p} not coplanar with board edge"
        assert min(pzs) == pytest.approx(0.0, abs=1e-5)
        wp_h_actual = max(pzs)
        assert 5.0 * sub_h_mm - 1e-4 <= wp_h_actual <= 6.0 * sub_h_mm + 1e-4
        assert pad_z >= wp_h_actual + 2.0 * sub_h_mm - 1e-4
        assert az1 - wp_h_actual >= 2.0 * sub_h_mm - 1e-4
        # Port bottom edge rests strictly inside Ground_Bottom Y span [by0, by1]
        assert min(pys) >= by0 + 0.049
        assert max(pys) <= by1 - 0.049

    if port_sides == {"-x"}:
        p1_y0, p1_y1 = min(p[1] for p in p1_pts), max(p[1] for p in p1_pts)
        p2_y0, p2_y1 = min(p[1] for p in p2_pts), max(p[1] for p in p2_pts)
        assert p1_y1 <= p2_y0 - 0.15 or p2_y1 <= p1_y0 - 0.15, "Dual -X folded-CQ WavePorts overlapped!"

    # Verify Ground_Bottom finite-conductivity assignment & Radiation BC face coverage (no internal/GND leak)
    assert "Ground_Bottom" in ed.polylines
    cu_cond = next(fc for fc in bd.finite_conds if fc["_header"] == "NAME:Copper_Rough_Cond")
    assert "Ground_Bottom" in cu_cond["Objects:="]

    rad_main = next(r for r in bd.radiations if r["_header"] == "NAME:Rad_OpenAir")
    assigned_fids = list(rad_main["Faces:="])
    assigned_centers = [ed._faces[fid] for fid in assigned_fids]
    # Internal z=sub_h substrate interface MUST NOT be in Rad_OpenAir
    assert not any(
        abs(cz - sub_h_mm) < 1e-3 and bx0 < cx < bx1 and by0 < cy < by1
        for cx, cy, cz in assigned_centers
    )
    # Top face, +/-Y faces, and overhang z=0 air-collar bottom faces MUST be in Rad_OpenAir
    assert any(abs(cz - az1) < 1e-3 for _, _, cz in assigned_centers)
    assert any(abs(cy - ay0) < 1e-3 for _, cy, _ in assigned_centers)
    assert any(abs(cy - ay1) < 1e-3 for _, cy, _ in assigned_centers)
    assert sum(1 for _, _, cz in assigned_centers if abs(cz) < 1e-3) >= 2
    if "+x" not in port_sides:
        assert any(abs(cx - ax1) < 1e-3 for cx, _, _ in assigned_centers)

    # Port end-planes covered by RadEnd_W (/ RadEnd_E) with PortFace subtracted
    rad_ports = next(r for r in bd.radiations if r["_header"] == "NAME:Rad_OpenAir_Ports")
    expected_rad_sheets = (["RadEnd_W"] if "-x" in port_sides else []) + (
        ["RadEnd_E"] if "+x" in port_sides else []
    )
    assert rad_ports["Objects:="] == expected_rad_sheets


def test_siw_taper_and_coax_probe_airbox_and_shield_priority() -> None:
    """Verify SIW 28 GHz open-air (taper & coax_probe) and shield_enabled override vs 8h..10h default."""
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, transmission_zeros=[], topology="inline").matrix
    for feed in ("microstrip_taper", "coax_probe"):
        siw = synthesize_siw_filter(
            cm,
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
            cavity_shape="rectangular",
            substrate_preset="rogers_5880",
            height_mm=0.254,
            feed_type=feed,  # type: ignore[arg-type]
        )
        mdl = build_siw_filter_model(siw_params_from_synth(siw))
        sc = build_native_planar_or_siw_hfss_script(
            mdl,
            project_path=f"exports/siw_{feed}.aedt",
            s2p_out_path=f"exports/siw_{feed}.s2p",
            center_freq_mhz=28000.0,
            bandwidth_mhz=1400.0,
            run_simulation=False,
        )
        cfg, design, _ = _run_native_script_in_mock(sc)
        ed = design.editor
        bx0, by0, _, bx1, by1, _ = ed.boxes["Substrate"]
        ax0, ay0, _, ax1, ay1, az1 = ed.boxes["AirTop"]
        assert cfg["air_pad_z_mm"] == pytest.approx(7.0 * 0.254, abs=1e-4)  # wp_h(5h) + 2h at 28 GHz
        assert az1 == pytest.approx(8.0 * 0.254, abs=1e-4)
        if feed == "microstrip_taper":
            assert ax0 == pytest.approx(bx0, abs=1e-5)
            assert ax1 == pytest.approx(bx1, abs=1e-5)
        else:
            # Coax probe launches from -Z -> all 4 lateral sides +/-X, +/-Y get 4h..6h air collar
            assert bx0 - ax0 == pytest.approx(cfg["air_pad_xy_mm"], abs=1e-4)
            assert ax1 - bx1 == pytest.approx(cfg["air_pad_xy_mm"], abs=1e-4)
        assert by0 - ay0 == pytest.approx(cfg["air_pad_xy_mm"], abs=1e-4)
        assert ay1 - by1 == pytest.approx(cfg["air_pad_xy_mm"], abs=1e-4)

    # Shielded mode priority: user-specified shield_air_height_mm wins; unspecified falls back to 8h..10h (not 31 mm!)
    ms_explicit = build_microstrip_filter_model(
        Microstrip3DParams(
            order=3,
            style="hairpin",
            substrate_er=3.66,
            substrate_height_mm=0.508,
            strip_widths_mm=(1.05, 1.05, 1.05),
            strip_lengths_mm=(18.0, 18.0, 18.0),
            gaps_mm=(0.45, 0.45),
            feed_width_mm=1.08,
            feed_length_mm=3.5,
            shield_enabled=True,
            shield_air_height_mm=3.6,
        )
    )
    sc_exp = build_native_planar_or_siw_hfss_script(
        ms_explicit,
        project_path="exports/ms_shield_exp.aedt",
        s2p_out_path="exports/ms_shield_exp.s2p",
        center_freq_mhz=2400.0,
        bandwidth_mhz=120.0,
        run_simulation=False,
    )
    cfg_exp, des_exp, _ = _run_native_script_in_mock(sc_exp)
    assert cfg_exp["shield_enabled"] is True
    assert cfg_exp["shield_air_h_mm"] == pytest.approx(3.6, abs=1e-5)
    bx0, by0, _, bx1, by1, _ = des_exp.editor.boxes["Substrate"]
    ax0, ay0, az0, ax1, ay1, az1 = des_exp.editor.boxes["AirTop"]
    assert (ax0, ay0, az0, ax1, ay1, az1) == pytest.approx((bx0, by0, 0.508, bx1, by1, 0.508 + 3.6), abs=1e-4)
    assert not des_exp.boundary.radiations

    # Unspecified shield_air_height_mm (None in metadata) at 2.4 GHz -> 9h = 4.572 mm (8h..10h, never 31.2 mm)
    meta_no_sh = dict(ms_explicit.metadata)
    meta_no_sh["shield_air_height_mm"] = None
    mdl_default_sh = dataclasses.replace(ms_explicit, metadata=meta_no_sh)
    spec_def_sh = _extract_planar_spec(mdl_default_sh, center_freq_mhz=2400.0, bandwidth_mhz=120.0)
    assert 8.0 * 0.508 <= spec_def_sh["shield_air_h_mm"] <= 10.0 * 0.508
    assert spec_def_sh["shield_air_h_mm"] == pytest.approx(9.0 * 0.508, abs=1e-4)


@pytest.mark.parametrize(
    "f0_mhz,sub_h_mm,shield_enabled,shield_h_override",
    [
        (2400.0, 0.508, False, None),
        (10000.0, 0.508, False, None),
        (28000.0, 0.254, False, None),
        (2400.0, 0.508, True, None),
        (2400.0, 0.508, True, 3.8),
    ],
)
def test_pyaedt_standalone_script_airbox_parity_and_mock_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    f0_mhz: float,
    sub_h_mm: float,
    shield_enabled: bool,
    shield_h_override: float | None,
) -> None:
    """Execute ``build_pyaedt_hfss_script`` with a mock ``Hfss`` class to verify AirRegion & BC parity."""
    design_dict: dict[str, Any] = {
        "order": 4,
        "z0_ohm": 50.0,
        "substrate_er": 3.66,
        "substrate_tan_d": 0.0037,
        "substrate_height_mm": sub_h_mm,
        "shield_enabled": shield_enabled,
    }
    if shield_h_override is not None:
        design_dict["shield_air_height_mm"] = shield_h_override

    py_src = build_pyaedt_hfss_script(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=f0_mhz,
        bandwidth_mhz=0.06 * f0_mhz,
        design_dict=design_dict,
        aedt_version="2026.1",
    )
    ast.parse(py_src)
    script_file = tmp_path / "hfss_microstrip_hairpin_order4.py"
    step_file = tmp_path / "microstrip_hairpin_order4.step"
    script_file.write_text(py_src, encoding="utf-8")
    step_file.write_text("ISO-10303-21;", encoding="utf-8")

    created_boxes: dict[str, tuple[list[float], list[float], str]] = {}
    rad_assigned_faces: list[int] = []

    class _FakeFace:
        def __init__(self, fid: int, center: list[float]) -> None:
            self.id = fid
            self.center = center

    class _FakeObj:
        def __init__(self, bbox: list[float], faces: list[_FakeFace] | None = None) -> None:
            self.bounding_box = bbox
            self.faces = faces or []

    class _FakeModeler:
        def __init__(self) -> None:
            self.model_units = "mm"
            self._objs: dict[str, _FakeObj] = {
                "pcb_substrate": _FakeObj([-20.0, -12.0, 0.0, 20.0, 12.0, sub_h_mm]),
                "ground_plane": _FakeObj([-20.0, -12.0, -0.018, 20.0, 12.0, 0.0]),
                "port_in": _FakeObj([-20.0, -0.55, sub_h_mm, -16.0, 0.55, sub_h_mm + 0.018]),
                "port_out": _FakeObj([16.0, -0.55, sub_h_mm, 20.0, 0.55, sub_h_mm + 0.018]),
                "hairpin_1": _FakeObj([-10.0, -6.0, sub_h_mm, -2.0, 6.0, sub_h_mm + 0.018]),
            }

        @property
        def object_names(self) -> list[str]:
            return list(self._objs.keys())

        def __getitem__(self, name: str) -> _FakeObj:
            return self._objs[name]

        def import_3d_cad(self, _path: str) -> bool:
            return True

        def create_rectangle(self, *, orientation: str, origin: list[float], sizes: list[float], name: str) -> str:
            _ = orientation
            self._objs[name] = _FakeObj([origin[0], origin[1], origin[2], origin[0], origin[1] + sizes[0], origin[2] + sizes[1]])
            return name

        def create_box(
            self, *, origin: list[float], sizes: list[float], name: str, material: str = "vacuum"
        ) -> str:
            created_boxes[name] = (list(origin), list(sizes), material)
            x0, y0, z0 = origin
            x1, y1, z1 = x0 + sizes[0], y0 + sizes[1], z0 + sizes[2]
            faces = [
                _FakeFace(1, [x0, 0.0, 0.5 * (sub_h_mm + z1)]),        # -X upper air above port
                _FakeFace(2, [x0, 0.0, 0.5 * sub_h_mm]),                # -X board port region (skip!)
                _FakeFace(3, [x0, y0 + 0.2, 0.5 * sub_h_mm]),           # -X lateral air collar (must get Rad!)
                _FakeFace(4, [x1, 0.0, 0.5 * (sub_h_mm + z1)]),        # +X upper air above port
                _FakeFace(5, [0.0, y0, 0.5 * z1]),                      # -Y outer wall
                _FakeFace(6, [0.0, y1, 0.5 * z1]),                      # +Y outer wall
                _FakeFace(7, [0.0, 0.0, z1]),                           # +Z top ceiling
                _FakeFace(8, [0.0, y0 + 0.2, 0.0]),                     # z=0 overhang air collar (must get Rad!)
                _FakeFace(9, [0.0, 0.0, 0.0]),                          # z=0 board ground (skip!)
                _FakeFace(10, [0.0, 0.0, sub_h_mm]),                    # z=sub_h internal interface (skip!)
            ]
            self._objs[name] = _FakeObj([x0, y0, z0, x1, y1, z1], faces=faces)
            return name

        def subtract(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        def delete(self, names: list[str]) -> None:
            for n in names:
                self._objs.pop(n, None)

    class _FakeMat:
        permittivity = 1.0
        permeability = 1.0
        conductivity = 0.0
        dielectric_loss_tangent = 0.0

    class _FakeMaterials:
        def __init__(self) -> None:
            self._m: set[str] = set()

        def checkifmaterialexists(self, name: str) -> bool:
            return name in self._m

        def add_material(self, name: str) -> _FakeMat:
            self._m.add(name)
            return _FakeMat()

    class _FakeSetup:
        def update(self) -> None:
            return None

        def create_linear_step_sweep(self, **_kwargs: Any) -> None:
            return None

    class _FakeHfss:
        def __init__(self, **_kwargs: Any) -> None:
            self.modeler = _FakeModeler()
            self.materials = _FakeMaterials()
            self.oboundary = types.SimpleNamespace(AssignLumpedPort=lambda *_a: None, AssignWavePort=lambda *_a: None)

        def assign_material(self, *_args: Any) -> None:
            return None

        def lumped_port(self, **_kwargs: Any) -> None:
            return None

        def assign_radiation_boundary_to_faces(self, fids: list[int], **_kwargs: Any) -> None:
            rad_assigned_faces.extend(fids)

        def assign_radiation_boundary_to_objects(self, *_args: Any) -> None:
            return None

        def create_setup(self, **_kwargs: Any) -> _FakeSetup:
            return _FakeSetup()

    ansys_pkg = types.ModuleType("ansys")
    aedt_pkg = types.ModuleType("ansys.aedt")
    core_mod = types.ModuleType("ansys.aedt.core")
    core_mod.Hfss = _FakeHfss  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ansys", ansys_pkg)
    monkeypatch.setitem(sys.modules, "ansys.aedt", aedt_pkg)
    monkeypatch.setitem(sys.modules, "ansys.aedt.core", core_mod)

    ns: dict[str, Any] = {"__file__": str(script_file), "__name__": "__main__"}
    exec(compile(py_src, str(script_file), "exec"), ns)

    assert "AirRegion" in created_boxes
    origin, sizes, mat = created_boxes["AirRegion"]
    assert mat == "vacuum"
    expected = compute_planar_airbox_sizing(
        sub_h_mm,
        f0_mhz / 1000.0,
        shield_enabled=shield_enabled,
        shield_air_height_mm=shield_h_override,
    )
    if not shield_enabled:
        pad_xy = expected["air_pad_xy_mm"]
        pad_z = expected["air_pad_z_mm"]
        # Both -X and +X have ports -> 0 mm X overhang, pad_xy on +/-Y, sub_h + pad_z height
        assert origin == pytest.approx([-20.0, -12.0 - pad_xy, 0.0], abs=1e-3)
        assert sizes == pytest.approx([40.0, 24.0 + 2.0 * pad_xy, sub_h_mm + pad_z], abs=1e-3)
        # Exterior faces (including overhang bottom 8 and lateral port-plane air collar 3) get Rad_OpenAir,
        # while port face 2, board ground 9, and internal substrate top 10 are excluded!
        assert set(rad_assigned_faces) == {1, 3, 4, 5, 6, 7, 8}
    else:
        assert origin == pytest.approx([-20.0, -12.0, sub_h_mm], abs=1e-3)
        assert sizes == pytest.approx([40.0, 24.0, expected["shield_air_h_mm"]], abs=1e-3)
        assert rad_assigned_faces == []
