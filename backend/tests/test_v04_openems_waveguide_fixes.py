"""Native openEMS geometry, CFL and TE10 power-wave regression tests."""

from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from bridge_em.opensource_runner import (
    _te10_impedance,
    convert_openems_probes_to_s2p,
    launch_opensource_em_job,
    prepare_openems_palace_bundle,
)
from bridge_em.primitives_3d import BoxPrimitive3D, verify_mesh_watertight


@pytest.fixture(scope="module")
def wr340():
    # Reconstruct the six-cavity reference job from the exported flange and iris faces.
    return prepare_openems_palace_bundle(
        filter_kind="waveguide_iris",
        center_freq_mhz=2400,
        bandwidth_mhz=100,
        geometry_payload={
            "order": 6,
            "band": "WR-340",
            "a_mm": 92.436,
            "b_mm": 41.596,
            "cavity_lengths_mm": [72.5025, 79.6175, 80.4755, 80.4755, 79.6175, 72.5025],
            "iris_widths_mm": [42.5525, 25.6945, 22.5053, 22.079, 22.5053, 25.6945, 42.5525],
            "iris_thickness_mm": 2,
            "wall_thickness_mm": 7.39,
            "port_stub_length_mm": 59.305,
        },
    )


def _corners(box: ET.Element) -> np.ndarray:
    return np.array([[float(point.attrib[axis]) for axis in "XYZ"] for point in box])


def test_exact_boxes_in_all_drivers(wr340):
    bundle, _, _, metals, _, _ = wr340
    expected = [prim.bounds_mm for part in metals for prim in part.primitives]
    assert len(expected) == 26
    for xml in [bundle["openems_xml"], *bundle["openems_xml_ports"].values()]:
        root = ET.fromstring(xml)
        assert root.find(".//PolyhedronReader") is None
        boxes = root.findall(".//Metal[@Name='FilterMetal']/Primitives/Box")
        assert all(box.attrib["Priority"] == "100" for box in boxes)
        np.testing.assert_allclose([_corners(box) for box in boxes], expected, atol=1e-9)
    script = bundle["openems_py"]
    assert "metal_parts.stl" not in script and "AddPolyhedronReader" not in script
    assert script.count("metal_prop.AddBox(") == len(expected)
    compile(script, "run_openems.py", "exec")


@pytest.mark.parametrize("kind", ["coaxial_cavity", "waveguide_circular"])
def test_closed_mesh_per_curved_part(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("RF_OPENSOURCE_JOBS_DIR", str(tmp_path))
    geometry = {"order": 3}
    if kind == "coaxial_cavity":
        geometry.update(
            rod_lengths_mm=[22.0] * 3,
            cavity_width_mm=24,
            cavity_height_mm=30,
            feedthrough_preset="bead_038",
        )
    params = dict(
        filter_kind=kind, center_freq_mhz=2400, bandwidth_mhz=100, geometry_payload=geometry
    )
    _, _, _, metals, groups, _ = prepare_openems_palace_bundle(**params)
    job = launch_opensource_em_job(**params, solver="openems", dry_run_export_only=True)
    directory = tmp_path / job["job_id"]
    assert (directory / "metal_parts.stl").is_file()
    script = (directory / "run_openems.py").read_text(encoding="utf-8")
    assert "metal_parts.stl" not in script
    expected = []
    for part in [*metals, *(p for g in groups for p in g["parts"])]:
        if not part.primitives or any(
            not isinstance(prim, BoxPrimitive3D) for prim in part.primitives
        ):
            expected.append(part)
    root = ET.parse(directory / "openems_sim.xml")
    files = [r.attrib["FileName"] for r in root.findall(".//PolyhedronReader")]
    assert len(set(files)) == len(files) == len(expected) > 1
    if kind == "coaxial_cavity":
        assert len(root.findall(".//Material/Primitives/PolyhedronReader")) == 2
    for index in [1, 2]:
        port_xml = ET.parse(directory / f"openems_sim_p{index}.xml")
        assert [r.attrib["FileName"] for r in port_xml.findall(".//PolyhedronReader")] == files
    assert script.count("AddPolyhedronReader(") == len(files)
    for name, part in zip(files, expected, strict=True):
        assert "_part_" in name and name in script
        vertices = [
            float(coord)
            for line in (directory / name).read_text().splitlines()
            if line.strip().startswith("vertex ")
            for coord in line.split()[1:]
        ]
        assert len(vertices) == 3 * len(part.indices)
        assert verify_mesh_watertight(vertices, range(len(part.indices)))


def test_yee_grid_and_modal_probes(wr340):
    bundle = wr340[0]
    definitions = {
        node.targets[0].id: node.value
        for node in ast.parse(bundle["openems_py"]).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    ports = ast.literal_eval(definitions["PORT_DEFS"])
    for excited, xml in enumerate(bundle["openems_xml_ports"].values(), 1):
        root = ET.fromstring(xml)
        fdtd = root.find("FDTD")
        assert float(fdtd.attrib["endCriteria"]) <= 1e-5
        assert int(fdtd.attrib["NumberOfTimesteps"]) >= 100000
        grid = {}
        for axis in "XYZ":
            lines = np.fromstring(root.findtext(f".//{axis}Lines"), sep=",")
            grid[axis] = lines
            np.testing.assert_allclose(
                lines, ast.literal_eval(definitions[f"{axis.lower()}_lines"].args[0])
            )
            steps = np.diff(lines)
            assert min(steps) >= (2.0 if axis == "X" else 1.5)
            assert np.max(np.abs(np.diff(np.log(steps)))) <= np.log(1.5)
        assert root.find(".//LumpedElement") is None
        source = _corners(root.find(".//Properties/Excitation/Primitives/Box"))
        assert source[0, 0] == source[1, 0] == ports[excited - 1][1][0]
        for index, start, stop, *_ in ports:
            direction = 1 if index == 1 else -1
            assert 2 <= direction * (stop[0] - start[0]) <= 5
            assert list(grid["X"]).index(stop[0]) - list(grid["X"]).index(start[0]) == direction
            for label, kind, component in [("ut", "10", "Z"), ("it", "11", "Y")]:
                probe = root.find(f".//ProbeBox[@Name='port_p{excited}_{label}{index}']")
                assert probe.attrib["Type"] == kind and probe.attrib["NormDir"] == "0"
                assert "sin(" in probe.find("ModeFunction").attrib[component]
                lo, hi = _corners(probe.find("Primitives/Box"))
                assert lo[0] == hi[0] == stop[0]
                assert -46.218 < lo[1] < hi[1] < 46.218
                assert 0 < lo[2] < hi[2] < 41.596
                if label == "it":
                    assert float(probe.attrib["Weight"]) == pytest.approx(
                        direction * np.sqrt(9 / 8)
                    )


@pytest.mark.parametrize("full", [True, False])
def test_dispersive_te10_power_waves(wr340, tmp_path: Path, full):
    meta = wr340[0]["openems_meta"]
    cutoff = 299792458 / (2 * 0.092436)
    assert meta["te10_cutoff_hz"] == pytest.approx(cutoff)
    freq = np.linspace(2350e6, 2450e6, 11)
    impedance = 376.730313668 * freq / np.sqrt(freq**2 - cutoff**2)
    np.testing.assert_allclose(_te10_impedance(freq, cutoff), impedance)
    with pytest.raises(ValueError, match="cutoff"):
        _te10_impedance(np.array([cutoff]), cutoff)

    # Orthogonal tones over 100 ns. Each current sample is half a timestep later.
    t = np.arange(1024) * (100e-9 / 1024)
    ti = t + t[1] / 2
    voltage_basis = np.exp(2j * np.pi * np.outer(t, freq))
    current_basis = np.exp(2j * np.pi * np.outer(ti, freq))
    for excitation in [1, 2] if full else [1]:
        prefix = f"port_p{excitation}_" if full else "port_"
        for port in [1, 2]:
            incident, outgoing = (1, 0.1j) if port == excitation else (0, 0.8 - 0.2j)
            voltage = np.real(voltage_basis * (incident + outgoing)).sum(axis=1)
            current = np.real(current_basis @ ((incident - outgoing) / impedance))
            np.savetxt(tmp_path / f"{prefix}ut{port}", np.column_stack((t, voltage)))
            np.savetxt(tmp_path / f"{prefix}it{port}", np.column_stack((ti, current)))
    out = convert_openems_probes_to_s2p(
        tmp_path,
        f_start_hz=freq[0],
        f_stop_hz=freq[-1],
        num_points=len(freq),
        z0_ohm=meta["z0_ohm"],
        te10_cutoff_hz=meta["te10_cutoff_hz"],
    )
    data = np.loadtxt(out, comments=["!", "#"])
    values = data[:, 1::2] + 1j * data[:, 2::2]
    np.testing.assert_allclose(values[:, [0, 3]], 0.1j, atol=1e-8)
    np.testing.assert_allclose(values[:, [1, 2]], 0.8 - 0.2j, atol=1e-8)
