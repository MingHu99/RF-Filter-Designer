"""Wave A regressions: External-ASM design fingerprints and release-pack sign-off gate."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from app.core.synth import synthesize_coupling_matrix
from app.services.external_asm_session import ExternalAsmSessionManager
from app.services.release_pack import (
    build_design_signoff_report_html,
    build_release_pack_zip,
    evaluate_release_gate,
)


def _base_payload(matrix: list[list[float]]) -> dict:
    return {
        "filter_kind": "microstrip_hairpin",
        "center_freq_mhz": 2400.0,
        "bandwidth_mhz": 100.0,
        "order": 4,
        "matrix": matrix,
    }


def test_external_asm_session_persists_and_exposes_design_fingerprints(tmp_path: Path) -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    mat = cm.matrix.tolist()
    mgr = ExternalAsmSessionManager(storage_dir=tmp_path)
    started = mgr.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=mat,
        base_payload=_base_payload(mat),
        target_rl_db=20.0,
    )
    sid = started["session_id"]
    matrix_hash = started["matrix_hash"]
    design_signature = started["design_signature"]
    assert isinstance(matrix_hash, str) and len(matrix_hash) == 16
    assert isinstance(design_signature, str) and len(design_signature) == 16
    assert matrix_hash != design_signature

    checkpoint_doc = json.loads((tmp_path / f"{sid}.json").read_text(encoding="utf-8"))
    assert checkpoint_doc["matrix_hash"] == matrix_hash
    assert checkpoint_doc["design_signature"] == design_signature

    listed = mgr.list_sessions(filter_kind="microstrip_hairpin")
    summary = next(item for item in listed if item["session_id"] == sid)
    assert summary["matrix_hash"] == matrix_hash
    assert summary["design_signature"] == design_signature
    assert summary["topology"] == "folded"

    fetched = mgr.get_session(sid)
    assert fetched["matrix_hash"] == matrix_hash
    assert fetched["design_signature"] == design_signature

    # Same params but different matrix -> both fingerprints must change.
    detuned = [row[:] for row in mat]
    detuned[1][1] += 0.05
    detuned[4][4] += 0.05
    detuned_sess = mgr.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=detuned,
        base_payload=_base_payload(detuned),
        target_rl_db=20.0,
    )
    assert detuned_sess["matrix_hash"] != matrix_hash
    assert detuned_sess["design_signature"] != design_signature

    # Same matrix but different target RL -> matrix_hash stable, design_signature changes.
    rl_sess = mgr.start_session(
        filter_kind="microstrip_hairpin",
        center_freq_mhz=2400.0,
        bandwidth_mhz=100.0,
        topology="folded",
        target_matrix=mat,
        base_payload=_base_payload(mat),
        target_rl_db=25.0,
    )
    assert rl_sess["matrix_hash"] == matrix_hash
    assert rl_sess["design_signature"] != design_signature

    # Legacy checkpoint missing both fields must be recomputed dynamically to the same stable values.
    legacy_doc = dict(checkpoint_doc)
    legacy_doc.pop("matrix_hash")
    legacy_doc.pop("design_signature")
    (tmp_path / f"{sid}.json").write_text(json.dumps(legacy_doc), encoding="utf-8")
    mgr_legacy = ExternalAsmSessionManager(storage_dir=tmp_path)
    restored = mgr_legacy.get_session(sid)
    assert restored["matrix_hash"] == matrix_hash
    assert restored["design_signature"] == design_signature
    legacy_summary = next(
        item for item in mgr_legacy.list_sessions(filter_kind="microstrip_hairpin") if item["session_id"] == sid
    )
    assert legacy_summary["matrix_hash"] == matrix_hash
    assert legacy_summary["design_signature"] == design_signature


def test_release_pack_gate_blocks_and_marks_draft_risk_report_on_failed_checks() -> None:
    cm = synthesize_coupling_matrix(order=4, return_loss_db=20.0, topology="folded").matrix
    mat = cm.matrix.tolist()
    checks = [
        {"label": "预检-通过项", "ok": True, "detail": "ok"},
        {"label": "预检-未通过项 <script>alert(1)</script>", "ok": False, "detail": "fail"},
        {"label": "预检-待确认项", "ok": None, "detail": "pending"},
    ]
    zip_bytes, manifest = build_release_pack_zip(
        project_name="GateRiskTest",
        filter_kind="microstrip_hairpin",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        matrix=mat,
        extra_checks=checks,
    )
    assert manifest["gate_ok"] is False
    assert manifest["failed_checks"] == ["预检-未通过项 <script>alert(1)</script>"]
    assert manifest["pending_checks"] == ["预检-待确认项"]
    assert manifest["schema_version"] == 2
    assert manifest["consistency_checks"]["gate_ok"] is False

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        parsed_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert parsed_manifest["gate_ok"] is False
        assert parsed_manifest["failed_checks"] == ["预检-未通过项 <script>alert(1)</script>"]
        assert parsed_manifest["pending_checks"] == ["预检-待确认项"]
        report_html = zf.read("01_Design_Report.html").decode("utf-8")
    assert "含未通过预检项（草稿/风险包）" in report_html
    assert "预检-未通过项 &lt;script&gt;alert(1)&lt;/script&gt;" in report_html
    assert "<script>alert(1)</script>" not in report_html
    assert report_html.index("含未通过预检项（草稿/风险包）") < report_html.index("<h1>")

    pass_zip, pass_manifest = build_release_pack_zip(
        project_name="GatePassTest",
        filter_kind="microstrip_hairpin",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0, "return_loss_db": 20.0},
        matrix=mat,
        extra_checks=[{"label": "预检-通过项", "ok": True, "detail": "ok"}],
    )
    assert pass_manifest["gate_ok"] is True
    assert pass_manifest["failed_checks"] == []
    assert pass_manifest["pending_checks"] == []
    with zipfile.ZipFile(io.BytesIO(pass_zip), "r") as zf:
        pass_html = zf.read("01_Design_Report.html").decode("utf-8")
    assert "含未通过预检项（草稿/风险包）" not in pass_html
    assert "release-gate-alert" not in pass_html


def test_release_gate_helper_and_html_warning_direct_call() -> None:
    assert evaluate_release_gate([]) == {
        "gate_ok": True,
        "failed_checks": [],
        "pending_checks": [],
    }
    gate = evaluate_release_gate(
        [
            {"label": "A", "status": "failed"},
            {"label": "B", "status": "pending"},
            {"label": "C", "status": "pass"},
        ]
    )
    assert gate == {
        "gate_ok": False,
        "failed_checks": ["A"],
        "pending_checks": ["B"],
    }
    html = build_design_signoff_report_html(
        project_name="DirectHtmlRisk",
        filter_kind="coaxial_cavity",
        spec={"order": 4, "center_freq_mhz": 2400.0, "bandwidth_mhz": 100.0},
        matrix=None,
        freq_mhz=[2300.0, 2400.0, 2500.0],
        s11_db=[-1.0, -20.0, -1.0],
        s21_db=[-20.0, -0.5, -20.0],
        checklist=[{"label": "DirectFail", "ok": False, "detail": "bad"}],
        artifacts_included=["01_Design_Report.html"],
        generated_at="2026-01-01T00:00:00Z",
    )
    assert "含未通过预检项（草稿/风险包）" in html
    assert "DirectFail" in html
