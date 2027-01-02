"""Regression test verifying .429 merge-unrefined recovers the recorded 14.stl mesh."""
from pathlib import Path

import numpy as np
import trimesh

from sn_slicer.config import Settings
from sn_slicer.field import _check_source_inverse
from sn_slicer.meshing import tetrahedralize


class _Audit:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.events = []

    def checkpoint(self):
        pass

    def emit(self, stage, message, level="INFO", data=None, **kwargs):
        self.events.append((stage, message, level, data))


def test_stress14_coplanar_boundary_recovers_via_merge_unrefined(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "stress14_7fe35212d4_v429.npz"
    with np.load(fixture, allow_pickle=False) as data:
        mesh = trimesh.Trimesh(data["vertices"], data["faces"], process=False)

    audit = _Audit(tmp_path)
    settings = Settings(field_meshing_time_limit=30.0)
    points, cells = tetrahedralize(mesh, settings, audit)

    edges = points[cells[:, 1:]] - points[cells[:, 0, None]]
    dets = np.linalg.det(edges) / 6.0
    assert len(cells) > 0
    assert np.all(dets > 0.0)
    assert abs(dets.sum() - mesh.volume) <= max(1e-6, abs(mesh.volume) * 1e-6)
    _check_source_inverse(edges)
