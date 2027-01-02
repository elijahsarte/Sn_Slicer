"""Replay model 16's exact chunk-002 boundary at the recorded and raised cell caps.

The boundary was captured from revision 2027-01-01.442, source
88106f59ca99aa453d2cd74c5c554b8c689dda0e, run
20270102T042724-a1514e26. Its whole-model stop was a geometry-preparation
time limit; this focused test is not a full printability or job-completion test.
"""
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings
from sn_slicer.meshing import tetrahedralize


FIXTURE = Path(__file__).parent / "fixtures" / "stress25_chunk002_cell_boundary_v442.npz"


def _tetrahedralize(mesh, cap, directory):
    settings = Settings(
        record_state=False,
        field_max_cells=cap,
        field_max_steiner_points=10_000,
        field_meshing_time_limit=120,
    )
    audit = Audit(settings, directory)
    try:
        return tetrahedralize(mesh, settings, audit)
    finally:
        audit.close()


def test_recorded_cell_limit_is_not_a_geometry_impossibility(tmp_path):
    with np.load(FIXTURE, allow_pickle=False) as data:
        mesh = trimesh.Trimesh(
            vertices=data["vertices"],
            faces=data["faces"],
            process=False,
        )

    assert mesh.is_watertight
    with pytest.raises(PlanningError) as failure:
        _tetrahedralize(mesh, 50_000, tmp_path / "cap-50000")
    assert failure.value.code == "FIELD_CELL_LIMIT"
    assert failure.value.details["limit"] == 50_000
    assert failure.value.details["count"] > 50_000
    assert failure.value.details["machine_printability"] == "undetermined"

    points, cells = _tetrahedralize(mesh, 150_000, tmp_path / "cap-150000")
    cell_volumes = np.abs(
        np.linalg.det(points[cells[:, 1:]] - points[cells[:, 0, None]])
    ) / 6
    assert len(cells) <= 150_000
    assert np.all(cell_volumes > 0)
    assert cell_volumes.sum() == pytest.approx(mesh.volume, rel=1e-6, abs=1e-6)
