"""Replay evidence must preserve the original geometry failure."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


@pytest.mark.parametrize("save", [True, False])
def test_overflow_permutation_and_void_witness(tmp_path, monkeypatch, save):
    mesh = trimesh.util.concatenate([trimesh.creation.box([4, 4, 4]),
                                     trimesh.creation.box().apply_translation([.4, .2, .1])])
    mesh.faces[12:] = mesh.faces[12:, ::-1]
    dispatched = []

    def worker(command, **kwargs):
        folder = Path(kwargs["cwd"])
        dispatched.append((folder / "input.npz").read_bytes())
        (folder / "response.json").write_text(json.dumps(
            dict(status="cell_limit", count=50001, limit=50000)))
        return SimpleNamespace(returncode=0, poll=lambda: 0)

    def deny(self, destination):
        raise PermissionError("cannot move evidence")

    monkeypatch.setattr(meshing.subprocess, "Popen", worker)
    if not save:
        monkeypatch.setattr(Path, "replace", deny)
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None,
                            emit=lambda *args, **kwargs: None)
    with pytest.raises(PlanningError) as failure:
        meshing.tetrahedralize_variant(mesh, Settings(), audit, (1, 2, 0), [60.])
    assert failure.value.code == "FIELD_CELL_LIMIT"
    details = failure.value.details
    report = json.loads(Path(details["diagnostic"]).read_text())
    assert len(dispatched) == 2
    assert report["mode"] == "unrefined"
    if save:
        path = Path(details["input_mesh"])
        assert path.read_bytes() == dispatched[-1]
        with np.load(path) as data:
            np.testing.assert_array_equal(data["vertices"], mesh.vertices[:, [1, 2, 0]])
            assert data["holes"].shape == (1, 3)
            assert np.all(np.abs(data["holes"][0] - [.2, .1, .4]) < .5)
    else:
        assert "input_mesh" not in details
        assert report["input_save_error"] == details["input_save_error"] == "cannot move evidence"
