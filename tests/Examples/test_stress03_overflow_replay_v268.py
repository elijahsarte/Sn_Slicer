"""Stress 03 chunk 002 layout 5, .267 v286 first boundary, replayed in v287."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.meshing import tetrahedralize_variant


def test_native_overflow_retains_dispatched_boundary(tmp_path):
    pytest.importorskip("tetgen")
    with np.load(Path(__file__).parent / "fixtures/stress03_boundary_v268.npz") as data:
        mesh = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
        audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None,
                                emit=lambda *args, **kwargs: None)
        settings = Settings()
        with pytest.raises(PlanningError) as failure:
            tetrahedralize_variant(mesh, settings, audit, (0, 1, 2), [90.])
        assert failure.value.code == "FIELD_CELL_LIMIT"
        details = failure.value.details
        assert [a["mode"] for a in details["meshing_attempts"]] == ["quality", "unrefined"]
        assert details["count"] > details["limit"] == 50000
        assert details["steiner_limit"] == settings.field_max_steiner_points
        with np.load(details["input_mesh"]) as retained:
            for key in ("vertices", "faces", "holes"):
                np.testing.assert_array_equal(retained[key], data[key])
