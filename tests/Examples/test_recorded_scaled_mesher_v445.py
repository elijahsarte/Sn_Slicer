"""Regression tests for centered 10x scaled-unrefined TetGen fallback (.445)."""
from pathlib import Path
import subprocess

import numpy as np
import trimesh

from sn_slicer.config import Settings
from sn_slicer.meshing import tetrahedralize
from sn_slicer.proximity import ray_membership


FIXTURE = Path(__file__).parent / "fixtures" / "tetgen_coplanar_14_v445.npz"


class _DummyAudit:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.events = []

    def checkpoint(self):
        return None

    def emit(self, stage, message, level="INFO", data=None):
        self.events.append((stage, message, level, data))


def test_scaled_unrefined_meshes_recorded_coplanar_boundary(tmp_path):
    """Exact wave-5 stress_15/14.stl boundary (tetgen-failure-1e37ce8802.npz).

    Zero strict self-intersections, 18 coplanar vertex-on-nonadjacent-face
    touches. Centered 10x scaled-unrefined recovers exact volume with zero
    degenerate cells.
    """
    data = np.load(FIXTURE, allow_pickle=False)
    mesh = trimesh.Trimesh(vertices=data["vertices"], faces=data["faces"], process=False)
    audit = _DummyAudit(tmp_path)
    settings = Settings(field_max_cells=50000, field_max_steiner_points=10000, field_meshing_time_limit=30.0)
    points, cells = tetrahedralize(mesh, settings, audit, _scaled_unrefined=True)
    edges = points[cells[:, 1:]] - points[cells[:, 0, None]]
    volumes = np.abs(np.linalg.det(edges)) / 6.0
    assert len(cells) > 0
    assert int(np.count_nonzero(volumes == 0)) == 0
    assert abs(float(volumes.sum()) - float(mesh.volume)) <= max(1e-6, abs(float(mesh.volume)) * 1e-6)


def test_merge_unrefined_crash_dispatches_scaled_unrefined(tmp_path, monkeypatch):
    """A recoverable crash in merge-unrefined dispatches scaled-unrefined."""
    data = np.load(FIXTURE, allow_pickle=False)
    mesh = trimesh.Trimesh(vertices=data["vertices"], faces=data["faces"], process=False)
    audit = _DummyAudit(tmp_path)
    settings = Settings(field_max_cells=50000, field_max_steiner_points=10000, field_meshing_time_limit=30.0)
    real_popen = subprocess.Popen
    dispatched = []

    class _FakeCrash:
        returncode = -11

        def poll(self):
            return -11

        def wait(self, timeout=None):
            return -11

        def kill(self):
            return None

    def _popen(cmd, *args, **kwargs):
        mode = cmd[6] if len(cmd) > 6 else "quality"
        dispatched.append(mode)
        if mode == "merge-unrefined":
            return _FakeCrash()
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _popen)
    points, cells = tetrahedralize(mesh, settings, audit, _merge_unrefined=True)
    edges = points[cells[:, 1:]] - points[cells[:, 0, None]]
    volumes = np.abs(np.linalg.det(edges)) / 6.0
    assert dispatched == ["merge-unrefined", "scaled-unrefined"]
    assert int(np.count_nonzero(volumes == 0)) == 0
    assert abs(float(volumes.sum()) - float(mesh.volume)) <= max(1e-6, abs(float(mesh.volume)) * 1e-6)
    assert any("10x scaled" in msg for _, msg, _, _ in audit.events)


def test_ray_membership_allows_none_audit():
    box = trimesh.creation.box(extents=(2.0, 4.0, 6.0))
    pts = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    flags = ray_membership(box, pts, None)
    assert flags.tolist() == [True, False]
