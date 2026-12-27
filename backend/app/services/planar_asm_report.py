"""Standalone report builder for Planar / SIW HFSS Auto-ASM jobs."""

from __future__ import annotations

import html
from typing import Any


def build_planar_asm_report(st_dict: dict[str, Any]) -> dict[str, Any]:
    """Generate standalone offline Markdown + HTML verification report for a Planar/SIW Auto-ASM job."""
    job_id = st_dict["job_id"]
    rows_md = [
        "| Iter | Stage | RL (dB) | IL (dB) | CME Residual | Step (mm) | Time (s) | Note |",
        "|---:|:---|---:|---:|---:|---:|---:|:---|",
    ]
    rows_html = []
    for h in st_dict.get("history") or []:
        rows_md.append(
            f"| {h['iteration']} | {h['stage']} | {h['inband_rl_db']:.2f} | {h['inband_il_db']:.2f} | "
            f"{h['cme_residual']:.4f} | {h['step_norm_mm']:.3f} | {h['elapsed_s']:.1f} | {h['note']} |"
        )
        rows_html.append(
            "<tr>"
            f"<td>{h['iteration']}</td><td>{html.escape(str(h['stage']))}</td>"
            f"<td>{h['inband_rl_db']:.2f}</td><td>{h['inband_il_db']:.2f}</td>"
            f"<td>{h['cme_residual']:.4f}</td><td>{h['step_norm_mm']:.3f}</td>"
            f"<td>{h['elapsed_s']:.1f}</td><td>{html.escape(str(h['note']))}</td>"
            "</tr>"
        )
    var_lines = [f"- `{k}` = **{v:.4f} mm**" for k, v in (st_dict.get("best_vars_mm") or {}).items()]
    md = "\n".join(
        [
            f"# Planar / SIW HFSS Auto-ASM Report ({st_dict['job_id']})",
            "",
            f"- **Filter Kind**: `{st_dict['filter_kind']}` (Order N={st_dict['order']})",
            f"- **Status**: `{st_dict['status']}` — {st_dict['message']}",
            f"- **Best In-Band RL**: `{st_dict['best_rl_db']} dB` (Target `{st_dict['target_rl_db']} dB`)",
            f"- **Best In-Band IL**: `{st_dict['best_il_db']} dB`",
            f"- **Manufacturing Snap Grid**: `{st_dict['snap_grid_mm']} mm`",
            "",
            "## Converged Dimensions (mm)",
            *var_lines,
            "",
            "## Iteration History",
            *rows_md,
        ]
    )
    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/>
<title>Planar/SIW Auto-ASM Report {html.escape(st_dict['job_id'])}</title>
<style>body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:920px;margin:24px auto;padding:0 16px;color:#0f172a}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}}
th{{background:#f1f5f9}}code{{background:#f1f5f9;padding:1px 4px;border-radius:3px}}</style></head>
<body><h1>Planar / SIW HFSS Auto-ASM Verification Report</h1>
<p><strong>Job:</strong> <code>{html.escape(st_dict['job_id'])}</code> · <strong>Kind:</strong> <code>{html.escape(st_dict['filter_kind'])}</code> · <strong>Best RL:</strong> {st_dict['best_rl_db']} dB · <strong>Best IL:</strong> {st_dict['best_il_db']} dB</p>
<table><thead><tr><th>Iter</th><th>Stage</th><th>RL (dB)</th><th>IL (dB)</th><th>Residual</th><th>Step (mm)</th><th>Time (s)</th><th>Note</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></body></html>"""
    return {"job_id": job_id, "markdown": md, "html": html_doc}
