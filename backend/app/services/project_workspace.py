"""Managed per-project file workspace separating design structure from simulation/bench data.

Directory layout under ``projects/<project_id>/``:
  - ``project.json``                 : Manifest (id, name, updated_at, schema_version=5, summary)
  - ``structure/spec.json``          : Electrical filter specification, masks, sweep settings
  - ``structure/matrix.json``        : Active coupling matrix & topology canvas node positions
  - ``structure/cavity_config.json`` : Physical 3D geometry config, live overrides, tuning timeline
  - ``structure/<artifacts>``        : Optional CAD/HFSS/BOM deliverables (.step, .py, .md)
  - ``data/synthesis.json``          : Synthesized baseline, golden result, polynomials, S-response
  - ``data/em_sim.json``             : Unit sim, tap Qe sweep, calibration, ASM, 3D scene, CNC tolerance
  - ``data/bench_cat_cme.json``      : Saved VNA/CAT tuning session & CME S2P/diagnostics
  - ``data/reliability.json``        : Time-domain TDR, Monte Carlo, power handling, thermal drift
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
import weakref
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$")
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_PROJECT_LOCKS_GUARD = threading.Lock()
_PROJECT_LOCKS: weakref.WeakValueDictionary[str, threading.RLock] = weakref.WeakValueDictionary()
_MANIFEST_FILENAME = "project.json"
_BACKUP_SUFFIX = ".bak"
_STANDARD_SHARD_FILES: tuple[str, ...] = (
    "structure/spec.json",
    "structure/matrix.json",
    "structure/cavity_config.json",
    "data/synthesis.json",
    "data/em_sim.json",
    "data/bench_cat_cme.json",
    "data/reliability.json",
)


class ProjectDataCorruptionError(ValueError):
    """Raised when a managed project shard is damaged and cannot be recovered from `.bak`."""

    def __init__(self, message: str, *, damaged_files: list[str] | None = None) -> None:
        super().__init__(message)
        self.damaged_files = list(damaged_files or [])


def _get_project_lock(project_id: str) -> threading.RLock:
    with _PROJECT_LOCKS_GUARD:
        lock = _PROJECT_LOCKS.get(project_id)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_LOCKS[project_id] = lock
        return lock


def get_projects_root() -> Path:
    """Return the workspace projects directory (overridable via RF_PROJECTS_DIR / RF_DATA_DIR)."""
    from app.runtime_paths import get_projects_dir

    root = get_projects_dir()
    root.mkdir(parents=True, exist_ok=True)
    return root


def sanitize_project_id(raw: str, *, strict: bool = False) -> str:
    """Validate and normalize a safe project identifier (no path traversal or Windows reserved device names)."""
    raw_stripped = (raw or "").strip()
    if ".." in raw_stripped or "/" in raw_stripped or "\\" in raw_stripped:
        raise ValueError(f"Invalid project_id (path traversal not allowed): {raw!r}")
    if strict:
        if not raw_stripped or not PROJECT_ID_RE.match(raw_stripped):
            raise ValueError(f"Invalid project_id: {raw!r}")
        if raw_stripped.upper() in _WINDOWS_RESERVED_NAMES:
            raise ValueError(f"Invalid project_id (reserved OS name): {raw!r}")
        return raw_stripped
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw_stripped).strip("_-")
    if not cleaned:
        raise ValueError(f"Invalid project_id (no alphanumeric characters): {raw!r}")
    cleaned = cleaned[:80]
    if not PROJECT_ID_RE.match(cleaned):
        raise ValueError(f"Invalid project_id: {raw!r}")
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid project_id (reserved OS name): {raw!r}")
    return cleaned


def _resolve_project_dir(project_id: str, *, strict: bool = True) -> Path:
    pid = sanitize_project_id(project_id, strict=strict)
    root = get_projects_root()
    raw = root / pid
    if raw.is_symlink():
        raise ValueError(f"Symlinked project directory is not allowed for id {project_id!r}")
    target = raw.resolve()
    if target.parent != root:
        raise ValueError(f"Unsafe project path for id {project_id!r}")
    return target


def _replace_with_retry(src: Path, dst: Path) -> None:
    """Atomically replace dst with src, retrying briefly on transient Windows file locks."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: OSError | None = None
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.02 * (attempt + 1))
    if last_err is not None:
        raise last_err


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        _replace_with_retry(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _read_json_optional(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_dict_safe(path: Path, *, allow_corrupt: bool = False) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        if allow_corrupt:
            return {}
        raise
    return parsed if isinstance(parsed, dict) else {}


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _backup_path(path: Path) -> Path:
    return path.with_name(f"{path.name}{_BACKUP_SUFFIX}")


def _is_auxiliary_file(name: str) -> bool:
    low = (name or "").lower()
    return low.endswith(_BACKUP_SUFFIX) or low.endswith(".tmp") or low.startswith(".")


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp.write_bytes(payload)
        _replace_with_retry(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _backup_bytes_atomic(path: Path, payload: bytes) -> None:
    """Best-effort atomic write of a sibling `.bak` file (never breaks a successful save)."""
    try:
        _write_bytes_atomic(_backup_path(path), payload)
    except OSError:
        pass


def _cleanup_stale_staging_dirs(pdir: Path) -> None:
    """Remove leftover `.staging_*` directories from crashed earlier saves."""
    try:
        candidates = list(pdir.glob(".staging_*"))
    except OSError:
        return
    for cand in candidates:
        try:
            if cand.is_dir() and not cand.is_symlink():
                shutil.rmtree(cand, ignore_errors=True)
            elif cand.is_file():
                cand.unlink(missing_ok=True)
        except OSError:
            continue


def _pl_asm_rl(pl_asm: dict[str, Any]) -> float | None:
    val = pl_asm.get("bestRlDb") if pl_asm.get("bestRlDb") is not None else pl_asm.get("best_rl_db")
    return float(val) if isinstance(val, (int, float)) else None


def _pl_asm_il(pl_asm: dict[str, Any]) -> float | None:
    val = pl_asm.get("bestIlDb") if pl_asm.get("bestIlDb") is not None else pl_asm.get("best_il_db")
    return float(val) if isinstance(val, (int, float)) else None


def _pl_asm_vars(pl_asm: dict[str, Any]) -> dict[str, Any]:
    v = pl_asm.get("bestVarsMm")
    if isinstance(v, dict):
        return v
    v2 = pl_asm.get("best_vars_mm")
    return v2 if isinstance(v2, dict) else {}


def _pl_asm_filter_kind(pl_asm: dict[str, Any]) -> str | None:
    fk = pl_asm.get("filterKind") or pl_asm.get("filter_kind")
    return str(fk) if isinstance(fk, str) and fk else None


def _pl_asm_converged(pl_asm: dict[str, Any]) -> bool:
    if isinstance(pl_asm.get("converged"), bool):
        return pl_asm["converged"]
    return str(pl_asm.get("status") or "").lower() == "converged"


def save_managed_project(
    project_id: str,
    bundle: dict[str, Any],
    *,
    artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Persist a project bundle split cleanly into ``structure/`` and ``data/`` directories."""
    pid = sanitize_project_id(project_id)
    with _get_project_lock(pid):
        return _save_managed_project_locked(pid, bundle, artifacts=artifacts)


def _save_managed_project_locked(
    pid: str,
    bundle: dict[str, Any],
    *,
    artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    pdir = _resolve_project_dir(pid)
    _cleanup_stale_staging_dirs(pdir)
    struct_dir = pdir / "structure"
    data_dir = pdir / "data"
    struct_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Support both v5 nested {structure, data} and flat v2..v4 payloads
    struct_in = bundle.get("structure") if isinstance(bundle.get("structure"), dict) else bundle
    data_in = (
        bundle.get("data")
        if isinstance(bundle.get("data"), dict)
        else (bundle.get("cached_results") if isinstance(bundle.get("cached_results"), dict) else {})
    )

    spec = struct_in.get("spec") if isinstance(struct_in.get("spec"), dict) else bundle.get("spec") or {}
    name = str(bundle.get("name") or spec.get("name") or pid)
    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Structure files
    spec_doc = {
        "spec": spec,
        "masks": struct_in.get("masks", bundle.get("masks", [])),
        "span_factor": struct_in.get("span_factor", bundle.get("span_factor")),
        "num_points": struct_in.get("num_points", bundle.get("num_points")),
        "predistort_qu": struct_in.get("predistort_qu", bundle.get("predistort_qu")),
    }
    matrix_doc = {
        "synthesis_stale": struct_in.get("synthesis_stale", bundle.get("synthesis_stale")) is True,
        "active_matrix": struct_in.get("active_matrix", bundle.get("active_matrix")),
        "topology_node_positions": struct_in.get(
            "topology_node_positions", bundle.get("topology_node_positions", {})
        ),
    }
    cavity_doc = {
        "geometry_builder_version": struct_in.get(
            "geometry_builder_version", bundle.get("geometry_builder_version")
        ),
        "cavity_config": struct_in.get("cavity_config", bundle.get("cavity_config")),
        "diplexer_config": struct_in.get("diplexer_config", bundle.get("diplexer_config")),
        "em_live_tune_overrides": struct_in.get(
            "em_live_tune_overrides", bundle.get("em_live_tune_overrides")
        ),
        "tuning_timeline": struct_in.get("tuning_timeline", bundle.get("tuning_timeline", [])),
        "active_timeline_id": struct_in.get("active_timeline_id", bundle.get("active_timeline_id")),
        "sym_tune_lock": struct_in.get("sym_tune_lock", bundle.get("sym_tune_lock")),
        "hfss_half_symmetry": struct_in.get("hfss_half_symmetry", bundle.get("hfss_half_symmetry")),
        "em_wizard_step": struct_in.get("em_wizard_step", bundle.get("em_wizard_step")),
        "em_target_rl": struct_in.get("em_target_rl", bundle.get("em_target_rl")),
        "em_max_iters": struct_in.get("em_max_iters", bundle.get("em_max_iters")),
        "active_stage": struct_in.get("active_stage", bundle.get("active_stage")),
        "active_tab": struct_in.get("active_tab", bundle.get("active_tab")),
        "reliability_sub_mode": struct_in.get("reliability_sub_mode", bundle.get("reliability_sub_mode")),
    }
    # Stage ALL files into a temporary directory first so serialization/write failures
    # never leave half-updated structure/ vs data/ files on disk.
    prev_manifest = _read_json_dict_safe(pdir / "project.json", allow_corrupt=True)
    raw_prev_gen = prev_manifest.get("generation", 0)
    try:
        prev_gen = int(raw_prev_gen) if isinstance(raw_prev_gen, (int, float, str)) and not isinstance(raw_prev_gen, bool) else 0
    except (TypeError, ValueError):
        prev_gen = 0
    next_gen = prev_gen + 1

    allowed_artifact_names = {
        "model_3d.step",
        "model_2d.dxf",
        "drawing_2d.dxf",
        "blueprint_2d.svg",
        "hfss_model.py",
        "bom.md",
        "cnc_holes.csv",
        "final_hfss.s2p",
        "asm_report.html",
        "asm_report.md",
        "top_copper.gtl",
        "bottom_copper.gbl",
        "top_soldermask.gts",
        "bottom_soldermask.gbs",
        "top_silkscreen.gto",
        "board_outline.gko",
        "drill.drl",
        "pcb_bom.md",
        "pcb_drill_dimensions.csv",
        "pcb_manifest.json",
    }

    # 2. Data files (strictly separated from structure)
    synthesis_doc = {
        "synthesized_baseline": data_in.get("synthesized_baseline"),
        "golden_result": data_in.get("golden_result"),
        "polynomials": data_in.get("polynomials"),
        "response": data_in.get("response"),
        "diagnostics": data_in.get("diagnostics"),
        "snapshots": data_in.get("snapshots", bundle.get("snapshots", [])),
        "plot_markers": data_in.get("plot_markers", bundle.get("plot_markers", [])),
    }
    em_sim_doc = {
        "em_unit_sim": data_in.get("em_unit_sim"),
        "em_tap_sweep": data_in.get("em_tap_sweep"),
        "em_calibration": data_in.get("em_calibration"),
        "em_space_mapping": data_in.get("em_space_mapping"),
        "coax_auto_asm_summary": data_in.get("coax_auto_asm_summary"),
        "planar_asm_converged": data_in.get("planar_asm_converged"),
        "em_scene_data": data_in.get("em_scene_data"),
        "em_cnc_tol": data_in.get("em_cnc_tol"),
        "wave3_family_data": data_in.get("wave3_family_data"),
    }
    bench_doc = {
        "cat_session": data_in.get("cat_session"),
        "cme_s2p_text": data_in.get("cme_s2p_text"),
        "cme_source_label": data_in.get("cme_source_label"),
        "cme_result": data_in.get("cme_result"),
        "cme_applied_indices": data_in.get("cme_applied_indices"),
        "cme_recommended_depths": data_in.get("cme_recommended_depths"),
    }
    reliability_doc = {
        "time_domain": data_in.get("time_domain"),
        "monte_carlo": data_in.get("monte_carlo"),
        "power_handling": data_in.get("power_handling"),
        "thermal_drift": data_in.get("thermal_drift"),
        "spurious_analysis": data_in.get("spurious_analysis"),
        "sensitivity_tornado": data_in.get("sensitivity_tornado"),
        "pcb_reliability": data_in.get("pcb_reliability"),
    }

    staging_dir = pdir / f".staging_{uuid.uuid4().hex[:8]}"
    staged_struct = staging_dir / "structure"
    staged_data = staging_dir / "data"
    staged_struct.mkdir(parents=True, exist_ok=True)
    staged_data.mkdir(parents=True, exist_ok=True)
    old_manifest_bytes: bytes | None = None
    manifest_path = pdir / _MANIFEST_FILENAME
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            old_manifest_bytes = manifest_path.read_bytes()
            old_parsed = json.loads(old_manifest_bytes.decode("utf-8"))
            if not isinstance(old_parsed, dict):
                old_manifest_bytes = None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            # Never overwrite a previously valid `.bak` manifest with corrupt bytes.
            old_manifest_bytes = None
    try:
        staged_pairs: list[tuple[Path, Path]] = []
        staged_rel_paths: list[str] = []
        file_sha256: dict[str, str] = {}

        def _stage_json(rel_sub: Path, target_sub: Path, fname: str, doc: Any) -> None:
            src = rel_sub / fname
            src.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            staged_pairs.append((src, target_sub / fname))
            rel_key = (target_sub / fname).relative_to(pdir).as_posix()
            staged_rel_paths.append(rel_key)
            file_sha256[rel_key] = _sha256_file(src)

        _stage_json(staged_struct, struct_dir, "spec.json", spec_doc)
        _stage_json(staged_struct, struct_dir, "matrix.json", matrix_doc)
        _stage_json(staged_struct, struct_dir, "cavity_config.json", cavity_doc)
        if artifacts:
            for fname, content in artifacts.items():
                if fname in allowed_artifact_names and isinstance(content, str):
                    src_art = staged_struct / fname
                    src_art.write_text(content, encoding="utf-8")
                    staged_pairs.append((src_art, struct_dir / fname))
                    rel_key = f"structure/{fname}"
                    staged_rel_paths.append(rel_key)
                    file_sha256[rel_key] = _sha256_file(src_art)

        _stage_json(staged_data, data_dir, "synthesis.json", synthesis_doc)
        _stage_json(staged_data, data_dir, "em_sim.json", em_sim_doc)
        _stage_json(staged_data, data_dir, "bench_cat_cme.json", bench_doc)
        _stage_json(staged_data, data_dir, "reliability.json", reliability_doc)

        # Commit all staged files into live structure/ and data/ directories with rollback backup
        backup_dir = staging_dir / "_backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        committed: list[tuple[Path, Path | None]] = []
        try:
            for idx, (src_p, dst_p) in enumerate(staged_pairs):
                bak_p: Path | None = None
                if dst_p.is_file():
                    bak_p = backup_dir / staged_rel_paths[idx]
                    bak_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst_p, bak_p)
                _replace_with_retry(src_p, dst_p)
                committed.append((dst_p, bak_p))

            # 3. Manifest with live summary badges & monotonic generation counter (written LAST!)
            raw_sm = em_sim_doc.get("em_space_mapping")
            sm_obj = raw_sm if isinstance(raw_sm, dict) else {}
            raw_pl_asm = em_sim_doc.get("planar_asm_converged")
            pl_asm_obj = raw_pl_asm if isinstance(raw_pl_asm, dict) else {}
            raw_cat = bench_doc.get("cat_session")
            cat_obj = raw_cat if isinstance(raw_cat, dict) else {}
            raw_cav = cavity_doc.get("cavity_config")
            cav_cfg = raw_cav if isinstance(raw_cav, dict) else {}
            manifest = {
                "schema_version": 5,
                "generation": next_gen,
                "project_id": pid,
                "name": name,
                "updated_at": now_iso,
                "file_sha256": dict(file_sha256),
                "summary": {
                    "order": spec.get("order"),
                    "center_freq_mhz": spec.get("center_freq_mhz"),
                    "bandwidth_mhz": spec.get("bandwidth_mhz"),
                    "topology": spec.get("topology"),
                    "channel_mode": cav_cfg.get("channelMode") or "iris_septum",
                    "has_asm": bool(sm_obj) or bool(pl_asm_obj),
                    "asm_rl_db": sm_obj.get("final_rl_db")
                    if sm_obj.get("final_rl_db") is not None
                    else _pl_asm_rl(pl_asm_obj),
                    "has_cat": bool(cat_obj),
                    "cat_converged": bool(cat_obj.get("converged")) if isinstance(cat_obj, dict) else False,
                    "has_cme": bool(bench_doc.get("cme_result")),
                    "has_cnc_tol": bool(em_sim_doc.get("em_cnc_tol")),
                },
                "structure_files": sorted(
                    f.name
                    for f in struct_dir.iterdir()
                    if f.is_file() and not _is_auxiliary_file(f.name)
                ),
                "data_files": sorted(
                    f.name
                    for f in data_dir.iterdir()
                    if f.is_file() and not _is_auxiliary_file(f.name)
                ),
            }
            _write_json_atomic(manifest_path, manifest)
        except Exception:
            # Roll back any already-replaced live files so structure/, data/, and project.json stay consistent!
            for dst_p, bak_p in reversed(committed):
                try:
                    if bak_p is not None and bak_p.is_file():
                        _replace_with_retry(bak_p, dst_p)
                    else:
                        dst_p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        # Commit succeeded: promote previous-generation live files to sibling `.bak` files.
        # Backup promotion is best-effort and must never invalidate the committed generation.
        for dst_p, bak_p in committed:
            if bak_p is None or not bak_p.is_file():
                continue
            try:
                old_bytes = bak_p.read_bytes()
                if dst_p.suffix.lower() == ".json":
                    parsed_old = json.loads(old_bytes.decode("utf-8"))
                    if not isinstance(parsed_old, dict):
                        continue
                _backup_bytes_atomic(dst_p, old_bytes)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
        if old_manifest_bytes is not None:
            _backup_bytes_atomic(manifest_path, old_manifest_bytes)
        return manifest
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def list_managed_projects() -> list[dict[str, Any]]:
    """Return manifests of all managed projects sorted by updated_at descending."""
    root = get_projects_root()
    items: list[dict[str, Any]] = []
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        manifest_path = child / _MANIFEST_FILENAME
        if not manifest_path.is_file():
            continue
        try:
            mf = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict):
                struct_dir = child / "structure"
                data_dir = child / "data"
                mf["project_id"] = child.name
                mf["structure_files"] = (
                    sorted(
                        f.name
                        for f in struct_dir.iterdir()
                        if f.is_file() and not _is_auxiliary_file(f.name)
                    )
                    if struct_dir.is_dir()
                    else []
                )
                mf["data_files"] = (
                    sorted(
                        f.name
                        for f in data_dir.iterdir()
                        if f.is_file() and not _is_auxiliary_file(f.name)
                    )
                    if data_dir.is_dir()
                    else []
                )
                items.append(mf)
        except Exception:
            continue
    items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
    return items


def _parse_manifest_bytes(raw: bytes) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _load_manifest_with_recovery(pdir: Path) -> tuple[dict[str, Any], bool]:
    """Load `project.json`, recovering from `project.json.bak` when the live file is corrupt."""
    manifest_path = pdir / _MANIFEST_FILENAME
    bak_path = _backup_path(manifest_path)
    if manifest_path.is_file():
        try:
            raw = manifest_path.read_bytes()
        except OSError as exc:
            raw = None
            live_error = f"读取失败: {exc}"
        else:
            live_error = ""
        if raw is not None:
            parsed = _parse_manifest_bytes(raw)
            if parsed is not None:
                return parsed, False
            live_error = "JSON 语法错误或清单不是对象"
    else:
        live_error = "清单文件缺失"
    if bak_path.is_file():
        try:
            bak_raw = bak_path.read_bytes()
        except OSError:
            bak_raw = None
        if bak_raw is not None:
            bak_parsed = _parse_manifest_bytes(bak_raw)
            if bak_parsed is not None:
                try:
                    _write_bytes_atomic(manifest_path, bak_raw)
                except OSError:
                    pass
                return bak_parsed, True
    if not manifest_path.is_file() and not bak_path.is_file():
        raise FileNotFoundError(f"Project '{pdir.name}' not found.")
    raise ProjectDataCorruptionError(
        f"工程清单文件已损坏且无法从 .bak 恢复：{_MANIFEST_FILENAME}（{live_error}）",
        damaged_files=[_MANIFEST_FILENAME],
    )


def _load_shard_json_integrity(
    pdir: Path,
    rel_key: str,
    manifest_hashes: dict[str, Any],
    backup_manifest_hashes: dict[str, Any],
    backup_manifest_available: bool,
) -> tuple[dict[str, Any], bool, str | None]:
    """Load one JSON shard, recovering from its sibling `.bak` if corrupt.

    Returns ``(doc, recovered_from_backup, restored_sha256)``.
    """
    target = pdir / rel_key
    bak = _backup_path(target)
    expected_raw = manifest_hashes.get(rel_key)
    expected_hash = str(expected_raw).strip().lower() if isinstance(expected_raw, str) else ""
    live_bytes: bytes | None = None
    live_error: str | None = None
    if target.is_file():
        try:
            live_bytes = target.read_bytes()
        except OSError as exc:
            live_error = f"读取失败: {exc}"
        if live_bytes is not None:
            try:
                parsed = json.loads(live_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                live_error = f"JSON 语法错误: {exc}"
            else:
                if not isinstance(parsed, dict):
                    live_error = "JSON 内容不是对象"
                elif expected_hash and _sha256_bytes(live_bytes) != expected_hash:
                    live_error = "SHA-256 校验值与清单不一致"
                else:
                    return parsed, False, None
    elif expected_hash:
        live_error = "文件缺失（清单中记录了校验值）"
    else:
        # Legacy manifests without checksums tolerate a missing optional shard.
        return {}, False, None

    # Live shard is damaged: try sibling `.bak` validated against `.bak` manifest checksums.
    if bak.is_file():
        try:
            bak_bytes = bak.read_bytes()
            bak_doc = json.loads(bak_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            bak_bytes = None
            bak_doc = None
        if bak_bytes is not None and isinstance(bak_doc, dict):
            bak_expected_raw = backup_manifest_hashes.get(rel_key)
            bak_expected = (
                str(bak_expected_raw).strip().lower() if isinstance(bak_expected_raw, str) else ""
            )
            bak_hash_ok = (not bak_expected) or (_sha256_bytes(bak_bytes) == bak_expected)
            if bak_hash_ok:
                try:
                    _write_bytes_atomic(target, bak_bytes)
                except OSError:
                    pass
                return bak_doc, True, _sha256_bytes(bak_bytes)
            live_error = f"{live_error or '受损'}；备份文件校验失败"
        elif backup_manifest_available:
            live_error = f"{live_error or '受损'}；备份文件不可读或已损坏"
    raise ProjectDataCorruptionError(
        f"工程分片文件已损坏且无法从 .bak 恢复：{rel_key}（{live_error or '未知原因'}）",
        damaged_files=[rel_key],
    )


def load_managed_project(project_id: str) -> dict[str, Any]:
    """Load a managed project from disk and assemble a complete v5 bundle (structure + data)."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        return _load_managed_project_locked(pid)


def _load_managed_project_locked(project_id: str) -> dict[str, Any]:
    pdir = _resolve_project_dir(project_id, strict=True)
    manifest, manifest_recovered = _load_manifest_with_recovery(pdir)
    manifest_hashes = (
        manifest.get("file_sha256") if isinstance(manifest.get("file_sha256"), dict) else {}
    )
    bak_manifest_path = _backup_path(pdir / _MANIFEST_FILENAME)
    backup_manifest = (
        _read_json_dict_safe(bak_manifest_path, allow_corrupt=True)
        if bak_manifest_path.is_file()
        else {}
    )
    backup_manifest_available = bool(backup_manifest)
    backup_hashes = (
        backup_manifest.get("file_sha256")
        if isinstance(backup_manifest.get("file_sha256"), dict)
        else {}
    )

    shard_docs: dict[str, dict[str, Any]] = {}
    recovered_shards: list[str] = []
    updated_hashes = dict(manifest_hashes)
    for rel_key in _STANDARD_SHARD_FILES:
        doc, recovered, restored_sha = _load_shard_json_integrity(
            pdir,
            rel_key,
            manifest_hashes,
            backup_hashes,
            backup_manifest_available,
        )
        shard_docs[rel_key] = doc
        if recovered:
            recovered_shards.append(rel_key)
            if restored_sha:
                updated_hashes[rel_key] = restored_sha
    if recovered_shards or manifest_recovered:
        if recovered_shards:
            manifest = dict(manifest)
            manifest["file_sha256"] = updated_hashes
            previous_recovered = manifest.get("recovered_from_backup")
            recovered_list = (
                list(previous_recovered) if isinstance(previous_recovered, list) else []
            )
            for rel_key in recovered_shards:
                if rel_key not in recovered_list:
                    recovered_list.append(rel_key)
            manifest["recovered_from_backup"] = recovered_list
            try:
                _write_json_atomic(pdir / _MANIFEST_FILENAME, manifest)
            except OSError:
                pass

    spec_doc = shard_docs["structure/spec.json"]
    matrix_doc = shard_docs["structure/matrix.json"]
    cavity_doc = shard_docs["structure/cavity_config.json"]
    synthesis_doc = shard_docs["data/synthesis.json"]
    em_sim_doc = shard_docs["data/em_sim.json"]
    bench_doc = shard_docs["data/bench_cat_cme.json"]
    reliability_doc = shard_docs["data/reliability.json"]

    cached_results = {
        "synthesized_baseline": synthesis_doc.get("synthesized_baseline"),
        "golden_result": synthesis_doc.get("golden_result"),
        "polynomials": synthesis_doc.get("polynomials"),
        "response": synthesis_doc.get("response"),
        "diagnostics": synthesis_doc.get("diagnostics"),
        "time_domain": reliability_doc.get("time_domain"),
        "monte_carlo": reliability_doc.get("monte_carlo"),
        "power_handling": reliability_doc.get("power_handling"),
        "thermal_drift": reliability_doc.get("thermal_drift"),
        "spurious_analysis": reliability_doc.get("spurious_analysis"),
        "sensitivity_tornado": reliability_doc.get("sensitivity_tornado"),
        "pcb_reliability": reliability_doc.get("pcb_reliability"),
        "em_unit_sim": em_sim_doc.get("em_unit_sim"),
        "em_tap_sweep": em_sim_doc.get("em_tap_sweep"),
        "em_calibration": em_sim_doc.get("em_calibration"),
        "em_space_mapping": em_sim_doc.get("em_space_mapping"),
        "coax_auto_asm_summary": em_sim_doc.get("coax_auto_asm_summary"),
        "planar_asm_converged": em_sim_doc.get("planar_asm_converged"),
        "em_scene_data": em_sim_doc.get("em_scene_data"),
        "em_cnc_tol": em_sim_doc.get("em_cnc_tol"),
        "wave3_family_data": em_sim_doc.get("wave3_family_data"),
        "cat_session": bench_doc.get("cat_session"),
        "cme_s2p_text": bench_doc.get("cme_s2p_text"),
        "cme_source_label": bench_doc.get("cme_source_label"),
        "cme_result": bench_doc.get("cme_result"),
        "cme_applied_indices": bench_doc.get("cme_applied_indices"),
        "cme_recommended_depths": bench_doc.get("cme_recommended_depths"),
    }

    structure_obj = {
        "spec": spec_doc.get("spec"),
        "masks": spec_doc.get("masks", []),
        "span_factor": spec_doc.get("span_factor"),
        "num_points": spec_doc.get("num_points"),
        "predistort_qu": spec_doc.get("predistort_qu", cavity_doc.get("predistort_qu")),
        "synthesis_stale": matrix_doc.get("synthesis_stale") is True,
        "active_matrix": matrix_doc.get("active_matrix"),
        "topology_node_positions": matrix_doc.get("topology_node_positions", {}),
        "geometry_builder_version": cavity_doc.get("geometry_builder_version"),
        "cavity_config": cavity_doc.get("cavity_config"),
        "diplexer_config": cavity_doc.get("diplexer_config", spec_doc.get("diplexer_config")),
        "em_live_tune_overrides": cavity_doc.get("em_live_tune_overrides"),
        "tuning_timeline": cavity_doc.get("tuning_timeline", []),
        "active_timeline_id": cavity_doc.get("active_timeline_id"),
        "sym_tune_lock": cavity_doc.get("sym_tune_lock"),
        "hfss_half_symmetry": cavity_doc.get("hfss_half_symmetry"),
        "em_wizard_step": cavity_doc.get("em_wizard_step"),
        "em_target_rl": cavity_doc.get("em_target_rl"),
        "em_max_iters": cavity_doc.get("em_max_iters"),
        "active_stage": cavity_doc.get("active_stage"),
        "active_tab": cavity_doc.get("active_tab"),
        "reliability_sub_mode": cavity_doc.get("reliability_sub_mode"),
    }

    return {
        "schema_version": 5,
        "project_id": pdir.name,
        "name": manifest.get("name", pdir.name),
        "saved_at": manifest.get("updated_at"),
        "manifest": manifest,
        "structure": structure_obj,
        "data": cached_results,
        # Flat top-level aliases so validateProjectFile & legacy consumers work identically
        "spec": structure_obj["spec"],
        "masks": structure_obj["masks"],
        "span_factor": structure_obj["span_factor"],
        "num_points": structure_obj["num_points"],
        "predistort_qu": structure_obj["predistort_qu"],
        "synthesis_stale": structure_obj["synthesis_stale"],
        "active_matrix": structure_obj["active_matrix"],
        "topology_node_positions": structure_obj["topology_node_positions"],
        "geometry_builder_version": structure_obj["geometry_builder_version"],
        "cavity_config": structure_obj["cavity_config"],
        "diplexer_config": structure_obj["diplexer_config"],
        "em_live_tune_overrides": structure_obj["em_live_tune_overrides"],
        "tuning_timeline": structure_obj["tuning_timeline"],
        "active_timeline_id": structure_obj["active_timeline_id"],
        "sym_tune_lock": structure_obj["sym_tune_lock"],
        "hfss_half_symmetry": structure_obj["hfss_half_symmetry"],
        "em_wizard_step": structure_obj["em_wizard_step"],
        "em_target_rl": structure_obj["em_target_rl"],
        "em_max_iters": structure_obj["em_max_iters"],
        "active_stage": structure_obj["active_stage"],
        "active_tab": structure_obj["active_tab"],
        "reliability_sub_mode": structure_obj["reliability_sub_mode"],
        "snapshots": synthesis_doc.get("snapshots", []),
        "plot_markers": synthesis_doc.get("plot_markers", []),
        "cached_results": cached_results,
    }


def delete_managed_project(project_id: str) -> None:
    """Remove a managed project directory after verifying ownership and acquiring its lock."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        pdir = _resolve_project_dir(pid, strict=True)
        if pdir.is_symlink():
            raise ValueError(f"Refusing to delete symlinked project directory '{pid}'.")
        if not pdir.is_dir():
            raise FileNotFoundError(f"Project '{pid}' not found.")
        if not (pdir / "project.json").is_file():
            raise ValueError(
                f"Directory '{pid}' is missing project.json manifest; refusing arbitrary deletion."
            )
        shutil.rmtree(pdir)


def _resolve_revisions_root(pdir: Path, *, create: bool = False) -> Path:
    """Return a validated ``revisions/`` directory strictly contained inside ``pdir`` (no symlink escape)."""
    pdir_res = pdir.resolve()
    revs_raw = pdir / "revisions"
    if revs_raw.is_symlink():
        raise ValueError(f"Symlinked revisions directory is not allowed under {pdir.name!r}.")
    if create:
        revs_raw.mkdir(parents=True, exist_ok=True)
    revs_res = revs_raw.resolve()
    if revs_res.parent != pdir_res:
        raise ValueError(f"Unsafe revisions directory outside project {pdir.name!r}.")
    return revs_res


def _copytree_no_symlinks(src: Path, dst: Path) -> None:
    """Copy directory tree strictly rejecting any symlinks to prevent workspace escape."""
    src_res = src.resolve()
    if src.is_symlink():
        raise ValueError(f"Refusing to copy symlink directory: {src.name!r}")
    for root, dirs, files in os.walk(src_res, followlinks=False):
        root_p = Path(root)
        for name in dirs + files:
            candidate = root_p / name
            if candidate.is_symlink():
                raise ValueError(f"Refusing to copy symlink entry: {candidate.name!r}")
    shutil.copytree(src_res, dst, symlinks=False)


def _rebuild_manifest_from_disk(
    pdir: Path,
    pid: str,
    *,
    now_iso: str,
    last_rollback_from: str | None = None,
) -> dict[str, Any]:
    """Recompute ``project.json`` manifest directly from live ``structure/`` and ``data/`` folders."""
    struct_dir = pdir / "structure"
    data_dir = pdir / "data"
    spec_doc = _read_json_dict_safe(struct_dir / "spec.json", allow_corrupt=True)
    cavity_doc = _read_json_dict_safe(struct_dir / "cavity_config.json", allow_corrupt=True)
    em_sim_doc = _read_json_dict_safe(data_dir / "em_sim.json", allow_corrupt=True)
    bench_doc = _read_json_dict_safe(data_dir / "bench_cat_cme.json", allow_corrupt=True)

    spec = spec_doc.get("spec") if isinstance(spec_doc.get("spec"), dict) else {}
    sm_obj = em_sim_doc.get("em_space_mapping") if isinstance(em_sim_doc.get("em_space_mapping"), dict) else {}
    pl_asm_obj = em_sim_doc.get("planar_asm_converged") if isinstance(em_sim_doc.get("planar_asm_converged"), dict) else {}
    cat_obj = bench_doc.get("cat_session") if isinstance(bench_doc.get("cat_session"), dict) else {}
    cav_cfg = cavity_doc.get("cavity_config") if isinstance(cavity_doc.get("cavity_config"), dict) else {}

    existing = _read_json_dict_safe(pdir / "project.json", allow_corrupt=True)
    prev_gen = (
        int(existing.get("generation", 0))
        if isinstance(existing.get("generation"), int) and not isinstance(existing.get("generation"), bool)
        else 0
    )
    fallback_name = existing.get("name") or pid
    name = str(spec.get("name") or fallback_name or pid)
    file_sha256: dict[str, str] = {}
    for sub, directory in (("structure", struct_dir), ("data", data_dir)):
        if not directory.is_dir():
            continue
        for fpath in sorted(directory.iterdir()):
            if not fpath.is_file() or fpath.is_symlink() or _is_auxiliary_file(fpath.name):
                continue
            try:
                file_sha256[f"{sub}/{fpath.name}"] = _sha256_file(fpath)
            except OSError:
                continue
    manifest: dict[str, Any] = {
        "schema_version": 5,
        "generation": prev_gen + 1,
        "project_id": pid,
        "name": name,
        "updated_at": now_iso,
        "file_sha256": file_sha256,
        "summary": {
            "order": spec.get("order"),
            "center_freq_mhz": spec.get("center_freq_mhz"),
            "bandwidth_mhz": spec.get("bandwidth_mhz"),
            "topology": spec.get("topology"),
            "channel_mode": cav_cfg.get("channelMode") or "iris_septum",
            "has_asm": bool(sm_obj) or bool(pl_asm_obj),
            "asm_rl_db": sm_obj.get("final_rl_db")
            if sm_obj.get("final_rl_db") is not None
            else (
                sm_obj.get("final_return_loss_db")
                if sm_obj.get("final_return_loss_db") is not None
                else _pl_asm_rl(pl_asm_obj)
            ),
            "has_cat": bool(cat_obj),
            "cat_converged": bool(cat_obj.get("converged")) if isinstance(cat_obj, dict) else False,
            "has_cme": bool(bench_doc.get("cme_result")),
            "has_cnc_tol": bool(em_sim_doc.get("em_cnc_tol")),
        },
        "structure_files": sorted(
            f.name
            for f in struct_dir.iterdir()
            if f.is_file() and not _is_auxiliary_file(f.name)
        )
        if struct_dir.is_dir()
        else [],
        "data_files": sorted(
            f.name
            for f in data_dir.iterdir()
            if f.is_file() and not _is_auxiliary_file(f.name)
        )
        if data_dir.is_dir()
        else [],
    }
    if last_rollback_from:
        manifest["last_rollback_from"] = last_rollback_from
    return manifest


def _snapshot_project_revision_locked(
    pid: str,
    revision_tag: str,
    *,
    note: str = "",
) -> dict[str, Any]:
    pdir = _resolve_project_dir(pid, strict=True)
    if not pdir.is_dir():
        raise FileNotFoundError(f"Project '{pid}' not found.")
    base_tag = sanitize_project_id(revision_tag, strict=True)
    revs_parent = _resolve_revisions_root(pdir, create=True)
    clean_tag = base_tag
    suffix_n = 2
    while (revs_parent / clean_tag).exists():
        candidate = f"{base_tag[:72]}_{suffix_n}"
        clean_tag = sanitize_project_id(candidate, strict=True)
        suffix_n += 1
    rev_root = (revs_parent / clean_tag).resolve()
    if rev_root.parent != revs_parent:
        raise ValueError(f"Unsafe revision path for tag {revision_tag!r}")
    rev_root.mkdir(parents=True, exist_ok=False)
    try:
        for sub in ("structure", "data"):
            src = pdir / sub
            dst = rev_root / sub
            if src.is_dir():
                _copytree_no_symlinks(src, dst)
        now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        rev_meta = {
            "revision_tag": clean_tag,
            "created_at": now_iso,
            "note": note,
            "structure_files": sorted(
                f.name
                for f in (rev_root / "structure").iterdir()
                if f.is_file() and not _is_auxiliary_file(f.name)
            )
            if (rev_root / "structure").is_dir()
            else [],
        }
        _write_json_atomic(rev_root / "revision.json", rev_meta)
    except Exception:
        shutil.rmtree(rev_root, ignore_errors=True)
        raise
    return rev_meta


def snapshot_project_revision(
    project_id: str,
    revision_tag: str,
    *,
    note: str = "",
) -> dict[str, Any]:
    """Copy current structure/ and data/ into a strictly immutable ``revisions/<rev_tag>/`` archive.

    Never overwrites an existing revision directory; appends ``_2``, ``_3``, ... if ``revision_tag``
    already exists.
    """
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        return _snapshot_project_revision_locked(pid, revision_tag, note=note)


def list_project_revisions(project_id: str) -> list[dict[str, Any]]:
    """List saved immutable revision snapshots for a managed project."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        pdir = _resolve_project_dir(pid, strict=True)
        revs_raw = pdir / "revisions"
        if not revs_raw.exists():
            return []
        rev_dir = _resolve_revisions_root(pdir, create=False)
        if not rev_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for child in rev_dir.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            meta = _read_json_dict_safe(child / "revision.json", allow_corrupt=True)
            if meta:
                out.append(meta)
        out.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return out


def _resolve_revision_dir(project_id: str, revision_tag: str) -> Path:
    pdir = _resolve_project_dir(project_id, strict=True)
    clean_tag = sanitize_project_id(revision_tag, strict=True)
    revs_root = _resolve_revisions_root(pdir, create=False)
    rev_raw = revs_root / clean_tag
    if rev_raw.is_symlink():
        raise ValueError(f"Symlinked revision '{revision_tag}' is not allowed.")
    rev_dir = rev_raw.resolve()
    if rev_dir.parent != revs_root or not rev_dir.is_dir():
        raise FileNotFoundError(f"Revision '{revision_tag}' not found for project '{project_id}'.")
    return rev_dir


def _extract_consistent_curves(
    em_sm: dict[str, Any],
    resp: dict[str, Any],
) -> tuple[list[float], list[float], list[float]]:
    """Return ``(freq_mhz, s11_db, s21_db)`` from a single consistent source (never mixing grids)."""
    candidates: list[tuple[Any, Any, Any]] = []
    s_params = em_sm.get("s_params")
    if isinstance(s_params, dict):
        candidates.append(
            (
                s_params.get("freq_mhz") or em_sm.get("freq_mhz"),
                s_params.get("s11_db"),
                s_params.get("s21_db"),
            )
        )
    hist = em_sm.get("history")
    if isinstance(hist, list) and hist:
        last = hist[-1]
        if isinstance(last, dict):
            candidates.append(
                (
                    last.get("freq_mhz") or em_sm.get("freq_mhz"),
                    last.get("s11_db"),
                    last.get("s21_db"),
                )
            )
    candidates.append(
        (
            em_sm.get("freq_mhz"),
            em_sm.get("fine_s11_db") or em_sm.get("s11_db"),
            em_sm.get("fine_s21_db") or em_sm.get("s21_db"),
        )
    )
    candidates.append((resp.get("freq_mhz"), resp.get("s11_db"), resp.get("s21_db")))

    for f_raw, s11_raw, s21_raw in candidates:
        if (
            isinstance(f_raw, list)
            and isinstance(s11_raw, list)
            and isinstance(s21_raw, list)
            and len(f_raw) >= 2
            and len(f_raw) == len(s11_raw) == len(s21_raw)
        ):
            return (
                [float(v) for v in f_raw],
                [float(v) for v in s11_raw],
                [float(v) for v in s21_raw],
            )
    return [], [], []


def _compute_passband_rl_il(
    freq_mhz: list[float],
    s11_db: list[float],
    s21_db: list[float],
    spec: dict[str, Any],
) -> tuple[float | None, float | None]:
    """Compute passband worst-case RL and IL (positive dB) when explicit ASM scalars are absent."""
    if len(freq_mhz) < 2:
        return None, None
    f0 = spec.get("center_freq_mhz")
    bw = spec.get("bandwidth_mhz")
    if not isinstance(bw, (int, float)) or bw <= 0:
        return None, None
    is_lpf = str(spec.get("filter_type") or "").lower() == "lowpass"
    if is_lpf:
        lo, hi = 0.0, float(bw)
    else:
        if not isinstance(f0, (int, float)) or float(f0) <= 0:
            return None, None
        from app.core.band_metrics import bandpass_edges_mhz

        lo, hi = bandpass_edges_mhz(float(f0), float(bw), edge_omega=1.0)
    tol = max(1e-6, 1e-9 * max(abs(hi), 1.0))
    pb_idx = [i for i, f in enumerate(freq_mhz) if (lo - tol) <= f <= (hi + tol)]
    if not pb_idx:
        return None, None
    rl_db = round(float(-max(s11_db[i] for i in pb_idx)), 3)
    il_db = round(float(-min(s21_db[i] for i in pb_idx)), 3)
    return rl_db, il_db


def _extract_revision_metrics(rev_dir: Path) -> dict[str, Any]:
    """Extract normalized S11/S21 curves, engineering KPIs, and geometry scalars from a revision folder."""
    struct_dir = rev_dir / "structure"
    data_dir = rev_dir / "data"
    spec_doc = _read_json_dict_safe(struct_dir / "spec.json", allow_corrupt=True)
    matrix_doc = _read_json_dict_safe(struct_dir / "matrix.json", allow_corrupt=True)
    cavity_doc = _read_json_dict_safe(struct_dir / "cavity_config.json", allow_corrupt=True)
    synth_doc = _read_json_dict_safe(data_dir / "synthesis.json", allow_corrupt=True)
    em_doc = _read_json_dict_safe(data_dir / "em_sim.json", allow_corrupt=True)
    bench_doc = _read_json_dict_safe(data_dir / "bench_cat_cme.json", allow_corrupt=True)
    rel_doc = _read_json_dict_safe(data_dir / "reliability.json", allow_corrupt=True)

    em_sm = em_doc.get("em_space_mapping") if isinstance(em_doc.get("em_space_mapping"), dict) else {}
    pl_asm = em_doc.get("planar_asm_converged") if isinstance(em_doc.get("planar_asm_converged"), dict) else {}
    resp = synth_doc.get("response") if isinstance(synth_doc.get("response"), dict) else {}
    spec_obj = spec_doc.get("spec") if isinstance(spec_doc.get("spec"), dict) else {}

    freq_mhz, s11_db, s21_db = _extract_consistent_curves(em_sm, resp)

    cav_cfg = cavity_doc.get("cavity_config") if isinstance(cavity_doc.get("cavity_config"), dict) else {}
    final_design = em_sm.get("final_design") if isinstance(em_sm.get("final_design"), dict) else {}
    filter_kind = str(cav_cfg.get("filterKind") or _pl_asm_filter_kind(pl_asm) or final_design.get("filter_kind") or "coaxial_cavity")
    is_coax = filter_kind == "coaxial_cavity"

    # Extract concise numeric geometry, spec, and bench map for diffing across ALL filter families
    geom_flat: dict[str, float] = {}
    for sk, pref in (
        ("order", "spec:order"),
        ("center_freq_mhz", "spec:f0_MHz"),
        ("bandwidth_mhz", "spec:BW_MHz"),
        ("return_loss_db", "spec:RL_dB"),
    ):
        sv = spec_obj.get(sk)
        if isinstance(sv, (int, float)):
            geom_flat[pref] = round(float(sv), 4)

    scalar_keys = (
        ("cavityWidthMm", "cavityHeightMm", "rodDiameterMm", "rodLengthMm", "tuningScrewDepthMm")
        if is_coax
        else ("substrateEr", "substrateHeightMm", "siwViaDiameterMm", "siwViaPitchMm")
    )
    for k in scalar_keys:
        v = cav_cfg.get(k)
        if isinstance(v, (int, float)):
            geom_flat[k] = round(float(v), 4)

    for map_source in (cav_cfg.get("converged_vars_mm"), em_sm.get("best_vars_mm"), _pl_asm_vars(pl_asm)):
        if isinstance(map_source, dict):
            for vk, vv in map_source.items():
                if isinstance(vv, (int, float)):
                    geom_flat[f"var:{vk}"] = round(float(vv), 4)

    # Wave 3 extended families & Diplexer parameters
    w3_data = em_doc.get("wave3_family_data")
    if isinstance(w3_data, dict):
        for wk, wv in w3_data.items():
            if isinstance(wv, (int, float)):
                geom_flat[f"ext:{wk}"] = round(float(wv), 4)
    dpx_cfg = cavity_doc.get("diplexer_config")
    if isinstance(dpx_cfg, dict):
        for dk, dv in dpx_cfg.items():
            if isinstance(dv, (int, float)):
                geom_flat[f"dpx:{dk}"] = round(float(dv), 4)

    # Bench CME/CAT metrics
    cme_res = bench_doc.get("cme_result")
    if isinstance(cme_res, dict) and isinstance(cme_res.get("complex_rmse"), (int, float)):
        geom_flat["bench:cme_rmse"] = round(float(cme_res["complex_rmse"]), 5)
    cat_s = bench_doc.get("cat_session")
    if isinstance(cat_s, dict) and isinstance(cat_s.get("best_rl_db"), (int, float)):
        geom_flat["bench:cat_best_rl_dB"] = round(float(cat_s["best_rl_db"]), 3)

    # Active coupling matrix Frobenius fingerprint for quick matrix-level change visibility
    act_mat = matrix_doc.get("active_matrix")
    mat_rows = act_mat.get("matrix") if isinstance(act_mat, dict) else (act_mat if isinstance(act_mat, list) else None)
    if isinstance(mat_rows, list) and mat_rows and isinstance(mat_rows[0], list):
        try:
            frob = sum(float(x) ** 2 for row in mat_rows for x in row) ** 0.5
            geom_flat["matrix:frobenius_norm"] = round(frob, 5)
        except (TypeError, ValueError):
            pass

    design_list_keys = (
        (("resonator_lengths_mm", "rod_L"), ("coupling_dims_mm", "iris_W"), ("port_dims_mm", "tap_H"))
        if is_coax
        else (("resonator_lengths_mm", "res_L"), ("coupling_dims_mm", "cpl_dim"), ("strip_lengths_mm", "strip_L"), ("gaps_mm", "gap"))
    )
    for list_key, prefix in design_list_keys:
        arr = final_design.get(list_key)
        if isinstance(arr, list):
            for idx, val in enumerate(arr, start=1):
                if isinstance(val, (int, float)):
                    geom_flat[f"{prefix}{idx}"] = round(float(val), 4)

    overrides = cavity_doc.get("em_live_tune_overrides")
    if isinstance(overrides, dict):
        for o_key, prefix in (
            ("perRodLengths", "ovr_L"),
            ("perIrisWidths", "ovr_W"),
            ("perScrewDepths", "ovr_S"),
            ("overrideTapHeights", "ovr_Tap"),
        ):
            arr = overrides.get(o_key)
            if isinstance(arr, list):
                for idx, val in enumerate(arr, start=1):
                    if isinstance(val, (int, float)):
                        geom_flat[f"{prefix}{idx}"] = round(float(val), 4)
        cross_pens = overrides.get("perCrossPens")
        if isinstance(cross_pens, dict):
            for ck, cv in cross_pens.items():
                if isinstance(cv, (int, float)):
                    geom_flat[f"ovr_Cross_{ck}"] = round(float(cv), 4)

    raw_rl = em_sm.get("final_rl_db")
    if raw_rl is None:
        raw_rl = em_sm.get("final_return_loss_db")
    if raw_rl is None:
        raw_rl = _pl_asm_rl(pl_asm)
    raw_il = em_sm.get("final_il_db")
    if raw_il is None:
        raw_il = em_sm.get("final_insertion_loss_db")
    if raw_il is None:
        raw_il = _pl_asm_il(pl_asm)
    if raw_rl is None or raw_il is None:
        calc_rl, calc_il = _compute_passband_rl_il(freq_mhz, s11_db, s21_db, spec_obj)
        if raw_rl is None:
            raw_rl = calc_rl
        if raw_il is None:
            raw_il = calc_il

    # --- Extended multi-revision comparison KPIs ---
    gd_ripple_ns: float | None = None
    stopband_rej_db: float | None = None
    f0_v = spec_obj.get("center_freq_mhz")
    bw_v = spec_obj.get("bandwidth_mhz")
    is_lpf = str(spec_obj.get("filter_type") or "").lower() == "lowpass"
    if isinstance(bw_v, (int, float)) and float(bw_v) > 0:
        from app.core.band_metrics import bandpass_edges_mhz

        if is_lpf:
            pb_lo, pb_hi = 0.0, float(bw_v)
            sb_lo, sb_hi = -1.0, float(bw_v) * 1.8
        elif isinstance(f0_v, (int, float)) and float(f0_v) > 0:
            pb_lo, pb_hi = bandpass_edges_mhz(float(f0_v), float(bw_v), edge_omega=1.0)
            sb_lo, sb_hi = bandpass_edges_mhz(float(f0_v), float(bw_v), edge_omega=1.8)
        else:
            pb_lo = pb_hi = sb_lo = sb_hi = -1.0

        if pb_hi > pb_lo >= 0.0:
            # Group delay ripple inside passband (from synthesis response if aligned)
            r_freq = resp.get("freq_mhz")
            r_gd = resp.get("group_delay_ns")
            if (
                isinstance(r_freq, list)
                and isinstance(r_gd, list)
                and len(r_freq) >= 2
                and len(r_freq) == len(r_gd)
            ):
                tol_gd = max(1e-6, 1e-9 * max(abs(pb_hi), 1.0))
                pb_gds = [
                    float(g)
                    for f_i, g in zip(r_freq, r_gd, strict=True)
                    if isinstance(f_i, (int, float))
                    and isinstance(g, (int, float))
                    and (pb_lo - tol_gd) <= float(f_i) <= (pb_hi + tol_gd)
                ]
                if len(pb_gds) >= 2:
                    gd_ripple_ns = round(float(max(pb_gds) - min(pb_gds)), 3)

            # Worst-case stopband rejection outside |Omega| >= 1.8
            if len(freq_mhz) >= 2 and len(freq_mhz) == len(s21_db):
                sb_s21 = [
                    float(v)
                    for f_i, v in zip(freq_mhz, s21_db, strict=True)
                    if (f_i >= sb_hi) or (not is_lpf and sb_lo > 0.0 and f_i <= sb_lo)
                ]
                if sb_s21:
                    stopband_rej_db = round(float(-max(sb_s21)), 2)

    # 3D envelope volume (cm^3) from saved scene bounding box
    envelope_size_mm: list[float] | None = None
    volume_cm3: float | None = None
    scene_obj = em_doc.get("em_scene_data")
    if isinstance(scene_obj, dict):
        bbox = scene_obj.get("bounding_box_mm")
        if isinstance(bbox, dict) and isinstance(bbox.get("size"), list) and len(bbox["size"]) == 3:
            try:
                sz = [round(float(x), 2) for x in bbox["size"]]
                if all(v > 0.0 for v in sz):
                    envelope_size_mm = sz
                    volume_cm3 = round((sz[0] * sz[1] * sz[2]) / 1000.0, 2)
            except (TypeError, ValueError):
                pass

    # Minimum positive coupling gap / iris width (key manufacturability feature)
    feature_candidates: list[float] = []
    for k_feat, v_feat in geom_flat.items():
        if v_feat <= 1e-4:
            continue
        k_low = k_feat.lower()
        if (
            k_low.startswith(("iris_w", "gap", "ovr_w", "cpl_dim"))
            or "gap" in k_low
            or "iris_w" in k_low
            or "cross_w" in k_low
        ):
            feature_candidates.append(float(v_feat))
    min_feature_mm = round(min(feature_candidates), 3) if feature_candidates else None

    # Yield (%) from CNC tolerance, Monte Carlo, or PCB reliability
    yield_pct: float | None = None
    cnc_obj = em_doc.get("em_cnc_tol")
    mc_obj = rel_doc.get("monte_carlo")
    pcb_rel = rel_doc.get("pcb_reliability")
    for src_obj, keys in (
        (cnc_obj, ("pass_rate_pct", "yield_pct")),
        (mc_obj, ("yield_pct", "pass_rate_pct")),
        (pcb_rel, ("yield_pct", "pass_rate_pct")),
    ):
        if yield_pct is not None:
            break
        if isinstance(src_obj, dict):
            for yk in keys:
                yv = src_obj.get(yk)
                if isinstance(yv, (int, float)) and not isinstance(yv, bool):
                    yield_pct = round(float(yv), 2)
                    break

    # EM / ASM iteration count
    em_iterations: int | None = None
    coax_asm = em_doc.get("coax_auto_asm_summary")
    if isinstance(em_sm.get("iterations_used"), int):
        em_iterations = int(em_sm["iterations_used"])
    elif isinstance(em_sm.get("history"), list) and len(em_sm["history"]) > 0:
        em_iterations = len(em_sm["history"])
    elif isinstance(coax_asm, dict) and isinstance(coax_asm.get("iterations"), int):
        em_iterations = int(coax_asm["iterations"])
    elif isinstance(pl_asm.get("iterations"), int):
        em_iterations = int(pl_asm["iterations"])

    return {
        "spec": spec_obj,
        "filter_kind": filter_kind,
        "topology": str(spec_obj.get("topology") or ""),
        "order": int(spec_obj["order"]) if isinstance(spec_obj.get("order"), int) else None,
        "center_freq_mhz": round(float(f0_v), 3) if isinstance(f0_v, (int, float)) else None,
        "bandwidth_mhz": round(float(bw_v), 3) if isinstance(bw_v, (int, float)) else None,
        "converged": bool(em_sm.get("converged", False)) or _pl_asm_converged(pl_asm),
        "final_rl_db": round(float(raw_rl), 3) if isinstance(raw_rl, (int, float)) else None,
        "final_il_db": round(float(raw_il), 3) if isinstance(raw_il, (int, float)) else None,
        "gd_ripple_ns": gd_ripple_ns,
        "stopband_rej_db": stopband_rej_db,
        "envelope_size_mm": envelope_size_mm,
        "volume_cm3": volume_cm3,
        "min_feature_mm": min_feature_mm,
        "yield_pct": yield_pct,
        "em_iterations": em_iterations,
        "freq_mhz": freq_mhz,
        "s11_db": s11_db,
        "s21_db": s21_db,
        "geometry_vars_mm": geom_flat,
    }


def _load_project_revision_locked(pid: str, revision_tag: str) -> dict[str, Any]:
    rev_dir = _resolve_revision_dir(pid, revision_tag)
    meta = _read_json_dict_safe(rev_dir / "revision.json", allow_corrupt=True) or {"revision_tag": rev_dir.name}
    metrics = _extract_revision_metrics(rev_dir)
    return {
        **meta,
        "project_id": pid,
        **metrics,
    }


def load_project_revision(project_id: str, revision_tag: str) -> dict[str, Any]:
    """Load metadata, artifacts list, S-curves, and geometry summary for one immutable revision."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        return _load_project_revision_locked(pid, revision_tag)


def diff_project_revisions(project_id: str, rev_a: str, rev_b: str) -> dict[str, Any]:
    """Compare two immutable revisions (``rev_a`` baseline vs ``rev_b`` candidate) across metrics & geometry."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        a_data = _load_project_revision_locked(pid, rev_a)
        b_data = _load_project_revision_locked(pid, rev_b)
    ga = dict(a_data.get("geometry_vars_mm") or {})
    gb = dict(b_data.get("geometry_vars_mm") or {})
    all_keys = sorted(set(ga.keys()) | set(gb.keys()))
    param_diffs: list[dict[str, Any]] = []
    for k in all_keys:
        va = ga.get(k)
        vb = gb.get(k)
        delta = round(float(vb) - float(va), 4) if (va is not None and vb is not None) else None
        changed = (va != vb) and (delta is None or abs(delta) > 1e-4)
        param_diffs.append({"param": k, "rev_a": va, "rev_b": vb, "delta": delta, "changed": changed})
    param_diffs.sort(key=lambda r: (not r["changed"], -(abs(r["delta"]) if r["delta"] is not None else 0.0)))

    rl_a, rl_b = a_data.get("final_rl_db"), b_data.get("final_rl_db")
    il_a, il_b = a_data.get("final_il_db"), b_data.get("final_il_db")
    return {
        "project_id": sanitize_project_id(project_id, strict=True),
        "rev_a": a_data,
        "rev_b": b_data,
        "delta_rl_db": round(float(rl_b) - float(rl_a), 3) if (rl_a is not None and rl_b is not None) else None,
        "delta_il_db": round(float(il_b) - float(il_a), 3) if (il_a is not None and il_b is not None) else None,
        "changed_count": sum(1 for r in param_diffs if r["changed"]),
        "param_diffs": param_diffs,
    }


def compare_project_revisions(project_id: str, rev_tags: list[str]) -> dict[str, Any]:
    """Compare 2 to 4 immutable revisions side-by-side across RF, CAD, DFM, yield, and EM KPIs."""
    pid = sanitize_project_id(project_id, strict=True)
    unique_tags: list[str] = []
    seen: set[str] = set()
    for raw in rev_tags:
        tag = (raw or "").strip()
        if tag and tag not in seen:
            seen.add(tag)
            unique_tags.append(tag)
    if len(unique_tags) < 2 or len(unique_tags) > 4:
        raise ValueError(f"Multi-revision comparison requires 2 to 4 distinct revision tags, got {len(unique_tags)}.")

    with _get_project_lock(pid):
        revs = [_load_project_revision_locked(pid, tag) for tag in unique_tags]

    # Identify winning revision tag per KPI (higher or lower is better)
    metric_directions: tuple[tuple[str, bool], ...] = (
        ("final_rl_db", True),
        ("final_il_db", False),
        ("gd_ripple_ns", False),
        ("stopband_rej_db", True),
        ("volume_cm3", False),
        ("min_feature_mm", True),
        ("yield_pct", True),
        ("em_iterations", False),
    )
    best_by_metric: dict[str, str | None] = {}
    for metric_key, higher_is_better in metric_directions:
        scored: list[tuple[float, str]] = []
        for r in revs:
            val = r.get(metric_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scored.append((float(val), str(r["revision_tag"])))
        if len(scored) >= 2:
            vals = [v for v, _ in scored]
            if max(vals) - min(vals) > 1e-6:
                best_pair = max(scored, key=lambda t: t[0]) if higher_is_better else min(scored, key=lambda t: t[0])
                best_by_metric[metric_key] = best_pair[1]
            else:
                best_by_metric[metric_key] = None
        else:
            best_by_metric[metric_key] = None

    # Build union parameter matrix across all selected revisions
    all_keys = sorted({k for r in revs for k in (r.get("geometry_vars_mm") or {}).keys()})
    param_matrix: list[dict[str, Any]] = []
    for k in all_keys:
        values: dict[str, float | None] = {}
        present_vals: list[float] = []
        for r in revs:
            tag = str(r["revision_tag"])
            v = (r.get("geometry_vars_mm") or {}).get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                values[tag] = fv
                present_vals.append(fv)
            else:
                values[tag] = None
        spread = round(max(present_vals) - min(present_vals), 4) if len(present_vals) >= 2 else None
        changed = (len(present_vals) != len(revs)) or (spread is not None and spread > 1e-4)
        param_matrix.append(
            {
                "param": k,
                "values": values,
                "spread": spread,
                "changed": changed,
            }
        )
    param_matrix.sort(
        key=lambda row: (
            not row["changed"],
            -(row["spread"] if row["spread"] is not None else float("inf")),
            row["param"],
        )
    )

    return {
        "project_id": pid,
        "revisions": revs,
        "best_by_metric": best_by_metric,
        "changed_count": sum(1 for row in param_matrix if row["changed"]),
        "param_matrix": param_matrix,
    }


def rollback_project_revision(
    project_id: str,
    revision_tag: str,
    *,
    auto_backup: bool = True,
) -> dict[str, Any]:
    """Atomically restore a project's live ``structure/`` and ``data/`` from an immutable revision snapshot."""
    pid = sanitize_project_id(project_id, strict=True)
    with _get_project_lock(pid):
        pdir = _resolve_project_dir(pid, strict=True)
        rev_dir = _resolve_revision_dir(pid, revision_tag)

        backup_meta: dict[str, Any] | None = None
        if auto_backup:
            ts_tag = datetime.now(UTC).strftime("pre_rollback_%Y%m%d_%H%M%S")
            backup_meta = snapshot_project_revision(
                pid, ts_tag, note=f"Auto backup before rollback to {revision_tag}"
            )

        # Stage snapshot contents first so copy errors never damage live directories
        stage_id = f"{datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:6]}"
        stage_dir = pdir / f".rollback_stage_{stage_id}"
        prev_dir = pdir / f".rollback_prev_{stage_id}"
        stage_dir.mkdir(parents=True, exist_ok=False)
        moved_prev: list[str] = []
        placed_new: list[str] = []
        cleanup_prev = False
        try:
            for sub in ("structure", "data"):
                src = rev_dir / sub
                dst_stage = stage_dir / sub
                if src.is_dir():
                    _copytree_no_symlinks(src, dst_stage)
                else:
                    dst_stage.mkdir(parents=True, exist_ok=True)

            prev_dir.mkdir(parents=True, exist_ok=False)
            for sub in ("structure", "data"):
                live_dst = pdir / sub
                if live_dst.exists():
                    _replace_with_retry(live_dst, prev_dir / sub)
                    moved_prev.append(sub)
            for sub in ("structure", "data"):
                _replace_with_retry(stage_dir / sub, pdir / sub)
                placed_new.append(sub)

            now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            manifest = _rebuild_manifest_from_disk(
                pdir,
                pid,
                now_iso=now_iso,
                last_rollback_from=rev_dir.name,
            )
            _write_json_atomic(pdir / "project.json", manifest)
            cleanup_prev = True
        except Exception:
            all_restored = True
            for sub in placed_new:
                live_p = pdir / sub
                if live_p.exists():
                    try:
                        shutil.rmtree(live_p)
                    except OSError:
                        all_restored = False
            for sub in moved_prev:
                prev_p = prev_dir / sub
                if prev_p.exists():
                    if not (pdir / sub).exists():
                        try:
                            _replace_with_retry(prev_p, pdir / sub)
                        except OSError:
                            all_restored = False
                    else:
                        all_restored = False
                else:
                    all_restored = False
            cleanup_prev = all_restored
            raise
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
            if cleanup_prev:
                shutil.rmtree(prev_dir, ignore_errors=True)

        restored = load_managed_project(pid)
        return {
            "project_id": pid,
            "rolled_back_to": rev_dir.name,
            "backup_revision": backup_meta,
            "restored_bundle": restored,
        }
