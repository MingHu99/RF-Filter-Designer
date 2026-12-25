"""Open, self-generated coupling topology library (JSON index + float64 .npz storage).

All entries are generated purely from our own synthesis engine (zero third-party data).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.core.synth import synthesize_coupling_matrix
from app.runtime_paths import get_topology_library_dir

DEFAULT_LIBRARY_DIR = get_topology_library_dir()

CATALOG_SPECS: list[dict[str, Any]] = [
    {"id": "inline_4_0", "family": "inline", "order": 4, "rl": 20.0, "tzs": []},
    {"id": "inline_6_0", "family": "inline", "order": 6, "rl": 20.0, "tzs": []},
    {"id": "inline_8_0", "family": "inline", "order": 8, "rl": 20.0, "tzs": []},
    {"id": "ct_3_1", "family": "ct", "order": 3, "rl": 20.0, "tzs": [(0.0, 1.6)]},
    {"id": "ct_4_1", "family": "ct", "order": 4, "rl": 20.0, "tzs": [(0.0, 1.5)]},
    {"id": "ct_6_2", "family": "ct", "order": 6, "rl": 20.0, "tzs": [(0.0, 1.35), (0.0, 1.85)]},
    {"id": "cq_4_2", "family": "cq", "order": 4, "rl": 20.0, "tzs": [(0.0, -1.5), (0.0, 1.5)]},
    {"id": "cq_6_2", "family": "cq", "order": 6, "rl": 20.0, "tzs": [(0.0, -1.5), (0.0, 1.5)]},
    {"id": "cul_de_sac_4_2", "family": "cul_de_sac", "order": 4, "rl": 20.0, "tzs": [(0.0, -1.5), (0.0, 1.5)]},
    {"id": "box_4_1", "family": "box", "order": 4, "rl": 20.0, "tzs": [(0.0, 1.6)]},
    {"id": "box_6_2", "family": "box", "order": 6, "rl": 20.0, "tzs": [(0.0, -1.5), (0.0, 1.6)]},
    {"id": "extended_box_8_2", "family": "extended_box", "order": 8, "rl": 20.0, "tzs": [(0.0, -1.45), (0.0, 1.55)]},
    {"id": "folded_6_2_asym", "family": "folded", "order": 6, "rl": 20.0, "tzs": [(0.0, 1.3), (0.0, 1.8)]},
    {"id": "folded_8_4_sym", "family": "folded", "order": 8, "rl": 20.0, "tzs": [(0.0, -1.6), (0.0, -1.25), (0.0, 1.25), (0.0, 1.6)]},
]


def build_topology_library(library_dir: Path | None = None) -> dict[str, Any]:
    """Synthesize and persist the open JSON + NPZ topology catalog."""
    library_dir = library_dir if library_dir is not None else get_topology_library_dir()
    library_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    matrices_npz: dict[str, np.ndarray] = {}

    for item in CATALOG_SPECS:
        tzs = [complex(r, im) for r, im in item["tzs"]]
        out = synthesize_coupling_matrix(
            order=item["order"],
            return_loss_db=item["rl"],
            transmission_zeros=tzs,
            topology=item["family"],
        )
        cm = out.matrix
        sig = cm.signature()
        mat_bytes = np.round(cm.matrix, 10).tobytes()
        sha = hashlib.sha256(mat_bytes).hexdigest()[:16]
        matrices_npz[item["id"]] = cm.matrix

        entries.append(
            {
                "id": item["id"],
                "family": item["family"],
                "realized_topology": cm.topology,
                "order": cm.order,
                "return_loss_db": item["rl"],
                "transmission_zeros": [{"real": r, "imag": im} for r, im in item["tzs"]],
                "graph_hash": sig.graph_hash,
                "sha256": sha,
                "matrix_shape": list(cm.matrix.shape),
            }
        )

    np.savez_compressed(library_dir / "matrices.npz", **matrices_npz)
    index = {"schema_version": 2, "count": len(entries), "entries": entries}
    (library_dir / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return index


def load_topology_library(library_dir: Path = DEFAULT_LIBRARY_DIR) -> dict[str, Any]:
    """Load the open topology library index (building it once on demand if missing)."""
    index_path = library_dir / "index.json"
    if not index_path.exists():
        return build_topology_library(library_dir)
    return json.loads(index_path.read_text(encoding="utf-8"))
