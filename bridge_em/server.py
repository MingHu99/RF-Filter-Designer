"""Standalone FastAPI microservice for the independent 3D EM & CAD bridge process.

Default preferred port: 8010 (override with BRIDGE_EM_PORT).
Can be launched independently:
    uvicorn bridge_em.server:app --host 127.0.0.1 --port 8010
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Literal, get_args

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bridge_em.geometry_3d import (
    CoaxialCavity3DParams,
    export_dxf_string,
    export_step_string,
    model_to_three_mesh_dict,
)
from bridge_em.gerber_export import export_pcb_gerber_bundle
from bridge_em.solvers import (
    BridgeJobManager,
    build_openems_palace_bundle,
    build_pyaedt_hfss_script,
    detect_local_solvers,
)

BRIDGE_EM_PORT = int(os.environ.get("BRIDGE_EM_PORT", "8010"))
_START_TIME = time.time()
job_manager = BridgeJobManager()

app = FastAPI(
    title="RF Filter Designer — Independent 3D EM Bridge",
    version="0.5.0",
    description="Isolated 3D CAD (.step/.dxf/Three.js mesh) & EM solver (pyAEDT / Gmsh / openEMS / Palace) service.",
)


class GeometryBuildRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    filter_kind: Literal[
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
        "dielectric_resonator",
        "diplexer_manifold",
    ] = "coaxial_cavity"
    order: int = Field(default=4, ge=2, le=20)
    # Coaxial parameters
    cavity_width_mm: float = 24.0
    cavity_height_mm: float = 28.0
    rod_diameter_mm: float = 6.68
    rod_lengths_mm: list[float] | None = None
    iris_widths_mm: list[float] | None = None
    iris_heights_mm: list[float] | None = None
    iris_thicknesses_mm: list[float] | None = None
    iris_screw_depths_mm: list[float] | None = None
    iris_thickness_mm: float = 3.0
    channel_mode: Literal["iris_septum", "open_channel"] | None = None
    post_spacings_mm: list[float] | None = None
    end_wall_clearances_mm: tuple[float, float] | None = None
    iris_coupling_screw_depth_mm: float = 0.0
    wall_thickness_mm: float = 4.0
    cover_thickness_mm: float | None = None
    side_wall_thickness_mm: float | None = None
    port_wall_thickness_mm: float | None = None
    tuning_screw_diameter_mm: float = 3.0
    tuning_screw_diameters_mm: list[float] | None = None
    iris_screw_diameter_mm: float | None = None
    iris_screw_diameters_mm: list[float] | None = None
    tuning_screw_depths_mm: list[float] | None = None
    tap_heights_mm: tuple[float, float] = (8.0, 8.0)
    port_heights_mm: tuple[float, float] | None = None
    feedthrough_preset: Literal[
        "bead_038",
        "bead_030",
        "bead_050",
        "bead_0635",
        "sma_ptfe_127",
        "conn_185_ptfe_030",
        "bead_020_mmwave",
        "custom",
    ] = "bead_038"
    feedthrough_dielectric: Literal["corning_7070", "sealing_glass_48", "ptfe", "custom"] = "corning_7070"
    feedthrough_er: float = 4.1
    feedthrough_tand: float = 0.0006
    feedthrough_pin_diameter_mm: float = 0.38
    feedthrough_diel_diameter_mm: float | None = 2.05
    feedthrough_sleeve_diameter_mm: float | None = 2.50
    feedthrough_pin_protrusion_mm: float = 1.8
    tap_connection_style: Literal["integral_arm", "bent_pin"] = "integral_arm"
    tap_arm_width_mm: float = 2.0
    tap_arm_thickness_mm: float = 1.8
    tap_wall_clearance_mm: float = 1.2
    cross_iris: list[tuple[int, int, float]] = Field(default_factory=list)
    cross_probe_pens_mm: list[tuple[int, int, float]] = Field(default_factory=list)
    negative_cross_pairs: list[tuple[int, int]] = Field(default_factory=list)
    cross_section: Literal["square", "circular"] = "square"
    cavity_corner_radius_mm: float = 0.0
    post_cross_section: Literal["circular", "square"] = "circular"
    post_style: Literal["straight_rod", "top_hat_disk", "hollow_post", "stepped_sir", "t_shaped_sir"] = "straight_rod"
    top_hat_diameter_mm: float | None = None
    top_hat_thickness_mm: float = 3.0
    hollow_bore_diameter_mm: float | None = None
    hollow_bore_depth_mm: float | None = None
    top_diel_enabled: bool = False
    top_diel_preset: str = "alumina_996"
    top_diel_er: float = 9.8
    top_diel_tan_d: float = 0.0002
    top_diel_od_mm: float | None = None
    top_diel_id_mm: float | None = None
    top_diel_thickness_mm: float = 1.5
    tap_style: Literal["direct_tap", "capacitive_probe", "inductive_loop"] = "direct_tap"
    port_face: Literal["side_wall", "end_wall", "bottom_floor"] = "end_wall"
    probe_gap_mm: float = 1.2
    loop_area_mm2: float = 18.0
    cross_coupling_style: Literal[
        "capacitive_probe",
        "reversed_post",
        "coupling_screw_window",
        "inductive_iris",
        "interdigital_inline",
    ] = "capacitive_probe"
    housing_material: Literal["silver", "copper", "aluminum", "brass", "gold"] = "silver"
    resonator_material: Literal["silver", "copper", "aluminum", "brass", "gold"] | None = None
    screw_material: Literal["silver", "invar_silver", "copper", "brass", "stainless_steel"] = "silver"
    waveport_deembed: bool = True
    # Microstrip & Planar parameters
    substrate_preset: str = "rogers_4350b"
    substrate_er: float = 3.66
    substrate_tan_d: float = 0.0037
    substrate_height_mm: float = 0.508
    copper_thickness_mm: float = 0.0175
    roughness_rq_um: float = 0.60
    z0_ohm: float = 50.0
    strip_widths_mm: list[float] | None = None
    strip_lengths_mm: list[float] | None = None
    gaps_mm: list[float] | None = None
    feed_width_mm: float = 1.08
    feed_length_mm: float = 4.0
    miter_cut_mm: float = 0.0
    tap_offset_mm: float | None = None
    tap_offset_in_mm: float | None = None
    tap_offset_out_mm: float | None = None
    feed_mode: Literal["auto", "tapped", "coupled"] | None = None
    io_coupled_gap_mm: float | None = None
    ground_via_diameter_mm: float = 0.30
    open_loop_side_mm: float | None = None
    open_loop_gap_mm: float = 0.30
    cross_coupling_gap_mm: float | None = None
    cross_coupling_electric: bool = True
    shield_enabled: bool = False
    shield_air_height_mm: float = 6.0
    # SIW parameters
    siw_cavity_shape: Literal["rectangular", "circular", "hexagonal"] = "rectangular"
    siw_layout: Literal["inline", "folded_cq", "triplet_ct"] = "inline"
    siw_feed_type: Literal["microstrip_taper", "gcpw_taper", "coax_probe"] = "microstrip_taper"
    via_diameter_mm: float = 0.30
    via_pitch_mm: float = 0.55
    siw_cavities: list[list[float]] | None = None
    siw_iris_apertures: list[list[float]] | None = None
    siw_cross_slots: list[list[float]] | None = None
    taper_width_mm: float = 1.60
    taper_length_mm: float = 2.60
    cpw_gap_mm: float = 0.15
    probe_diameter_mm: float = 0.30
    antipad_diameter_mm: float = 1.05
    probe_inset_mm: float = 1.20
    equivalent_wall_mode: bool = False
    verify_watertight: bool = True
    mesh_encoding: Literal["json", "f32_b64"] = "json"

    @model_validator(mode="before")
    @classmethod
    def _strip_none_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        for fname, finfo in cls.model_fields.items():
            if fname in cleaned and cleaned[fname] is None and finfo.default is not None:
                # Preserve explicit None on fields whose annotation permits None (e.g. auto-50Ω feedthrough_diel_diameter_mm)
                if type(None) not in get_args(finfo.annotation):
                    cleaned.pop(fname)
        return cleaned


class GeometryExportRequest(GeometryBuildRequest):
    fmt: Literal["step", "dxf", "gerber", "gerber_zip", "svg"] = "step"
    svg_dark_mode: bool = False


class SimulateJobRequest(BaseModel):
    solver: Literal["surrogate", "pyaedt", "openems", "palace"] = "surrogate"
    filter_kind: Literal[
        "coaxial_cavity",
        "waveguide_iris",
        "dielectric_resonator",
        "diplexer_manifold",
        "microstrip_coupled_line",
        "microstrip_hairpin",
        "microstrip_open_loop",
        "microstrip_interdigital",
        "microstrip_stub_lc",
        "microstrip_stepped_lpf",
        "microstrip_radial_stub",
        "microstrip_spiral_lc",
        "siw_cavity",
    ] = "coaxial_cavity"
    center_freq_mhz: float = 2400.0
    bandwidth_mhz: float = 100.0
    study_type: Literal["driven_modal", "eigenmode"] = "driven_modal"
    aedt_version: str = "2024.2"
    design: dict[str, Any] = Field(default_factory=dict)


def build_coax_params_from_req(req: GeometryBuildRequest) -> CoaxialCavity3DParams:
    from bridge_em.model_factory import build_coax_params_from_payload

    return build_coax_params_from_payload(req.model_dump())


def _build_model_from_req(req: GeometryBuildRequest) -> Any:
    from bridge_em.model_factory import build_model_from_payload

    if req.filter_kind in ("waveguide_iris", "dielectric_resonator", "diplexer_manifold"):
        # Preserve caller-supplied family fields without injecting coaxial defaults over unset keys
        payload = {**req.model_dump(exclude_unset=True, exclude_none=True), "filter_kind": req.filter_kind}
        return build_model_from_payload(payload)
    return build_model_from_payload(req.model_dump())


@app.get("/health")
def bridge_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "bridge_em",
        "port": BRIDGE_EM_PORT,
        "uptime_sec": round(time.time() - _START_TIME, 2),
        "solvers": detect_local_solvers(),
    }


@app.post("/geometry/build")
def bridge_geometry_build(req: GeometryBuildRequest) -> dict[str, Any]:
    try:
        model = _build_model_from_req(req)
        return model_to_three_mesh_dict(
            model,
            verify_watertight=req.verify_watertight,
            binary_buffers=(req.mesh_encoding == "f32_b64"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/geometry/export")
def bridge_geometry_export(req: GeometryExportRequest) -> dict[str, Any]:
    try:
        model = _build_model_from_req(req)
        if req.fmt == "gerber":
            bundle = export_pcb_gerber_bundle(model)
            content = json.dumps(bundle["files"], ensure_ascii=False, indent=2)
            return {
                "format": "gerber",
                "filename": f"{req.filter_kind}_order{req.order}_gerber.json",
                "files": bundle["files"],
                "summary": bundle["summary"],
                "content": content,
                "bytes": len(content.encode("utf-8")),
            }
        if req.fmt == "gerber_zip":
            import base64
            import io
            import zipfile

            from bridge_em.pcb_bom import build_pcb_fabrication_bom

            bundle = export_pcb_gerber_bundle(model)
            bom = build_pcb_fabrication_bom(model)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fname, text in bundle["files"].items():
                    zf.writestr(fname, text.encode("utf-8"))
                zf.writestr("PCB_BOM_README.md", bom["markdown"].encode("utf-8"))
                zf.writestr("pcb_drill_dimensions.csv", bom["csv"].encode("utf-8"))
            raw_zip = buf.getvalue()
            b64_zip = base64.b64encode(raw_zip).decode("ascii")
            return {
                "format": "gerber_zip",
                "filename": f"{req.filter_kind}_order{req.order}_gerber_fab.zip",
                "files": bundle["files"],
                "summary": bundle["summary"],
                "content": b64_zip,
                "content_b64": b64_zip,
                "encoding": "base64",
                "bytes": len(raw_zip),
            }
        if req.fmt == "svg":
            from bridge_em.pcb_svg_drawing import export_planar_siw_svg_string

            content = export_planar_siw_svg_string(model, dark_mode=req.svg_dark_mode)
            return {
                "format": "svg",
                "filename": f"{req.filter_kind}_order{req.order}_blueprint.svg",
                "content": content,
                "bytes": len(content.encode("utf-8")),
            }
        content = export_step_string(model) if req.fmt == "step" else export_dxf_string(model)
        ext = "step" if req.fmt == "step" else "dxf"
        return {
            "format": req.fmt,
            "filename": f"{req.filter_kind}_order{req.order}.{ext}",
            "content": content,
            "bytes": len(content.encode("utf-8")),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/jobs/simulate")
def bridge_submit_job(req: SimulateJobRequest) -> dict[str, Any]:
    solvers = detect_local_solvers()

    def _run() -> dict[str, Any]:
        if req.solver == "pyaedt":
            script = build_pyaedt_hfss_script(
                filter_kind=req.filter_kind,
                center_freq_mhz=req.center_freq_mhz,
                bandwidth_mhz=req.bandwidth_mhz,
                design_dict=req.design,
                study_type=req.study_type,
                aedt_version=req.aedt_version,
            )
            return {
                "solver": "pyaedt",
                "executed_live": False,
                "installed": solvers["pyaedt"]["available"],
                "script": script,
                "note": (
                    "pyAEDT detected; ready for live AEDT execution."
                    if solvers["pyaedt"]["available"]
                    else "Ansys HFSS/pyAEDT not installed locally; generated reproducible automation script."
                ),
            }
        if req.solver in ("openems", "palace"):
            from bridge_em.opensource_runner import prepare_openems_palace_bundle

            bundle = None
            if isinstance(req.design, dict) and req.design:
                try:
                    pl = dict(req.design)
                    pl.setdefault("filter_kind", req.filter_kind)
                    pl.setdefault("center_freq_mhz", req.center_freq_mhz)
                    pl.setdefault("bandwidth_mhz", req.bandwidth_mhz)
                    bundle, *_ = prepare_openems_palace_bundle(
                        filter_kind=req.filter_kind,
                        center_freq_mhz=req.center_freq_mhz,
                        bandwidth_mhz=req.bandwidth_mhz,
                        geometry_payload=pl,
                    )
                except Exception:  # noqa: BLE001
                    bundle = None
            if bundle is None:
                bundle = build_openems_palace_bundle(
                    filter_kind=req.filter_kind,
                    center_freq_mhz=req.center_freq_mhz,
                    bandwidth_mhz=req.bandwidth_mhz,
                    z0_ohm=float((req.design or {}).get("z0_ohm") or 50.0),
                )
            return {
                "solver": req.solver,
                "executed_live": False,
                "installed": solvers[req.solver]["available"],
                "artifacts": bundle,
                "note": f"Generated Gmsh + {req.solver} simulation bundle.",
            }
        return {
            "solver": "surrogate",
            "executed_live": True,
            "note": "Surrogate dispersive 3D-physics solver ready.",
        }

    job = job_manager.submit(req.solver, _run)
    return {"job_id": job.job_id, "solver": job.solver, "status": job.status}


@app.get("/jobs/{job_id}")
def bridge_get_job(job_id: str) -> dict[str, Any]:
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return {
        "job_id": job.job_id,
        "solver": job.solver,
        "status": job.status,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "result": job.result,
        "error": job.error,
    }


@app.post("/hfss/jobs/{job_id}/cancel")
def bridge_cancel_hfss_job(job_id: str) -> dict[str, Any]:
    from bridge_em.hfss_com_jobs import cancel_local_hfss_job

    try:
        return cancel_local_hfss_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
