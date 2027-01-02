"""General tests for .429 merge-unrefined TetGen fallback mode."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh


def test_meshing_worker_merge_unrefined_mode_on_box(tmp_path):
    box = trimesh.creation.box(extents=(5.0, 4.0, 3.0))
    np.savez(tmp_path / "input.npz", vertices=box.vertices, faces=box.faces, holes=np.empty((0, 3)))
    worker = Path(__file__).resolve().parents[1] / "sn_slicer" / "meshing_worker.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(worker), str(tmp_path), "50000", "10000", "merge-unrefined"],
        capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    resp = json.loads((tmp_path / "response.json").read_text(encoding="utf-8"))
    assert resp["status"] == "ok"
    with np.load(tmp_path / "output.npz", allow_pickle=False) as out:
        pts, cells = out["points"], out["cells"]
    edges = pts[cells[:, 1:]] - pts[cells[:, 0, None]]
    vols = np.abs(np.linalg.det(edges)) / 6.0
    assert len(cells) > 0
    assert abs(vols.sum() - box.volume) <= 1e-6
