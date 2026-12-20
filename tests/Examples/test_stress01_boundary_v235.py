"""Stress 01 .232 run 20261219T073120-2710b892 chunk-002 preflight.

The quality worker reported recoversubfaces and the unrefined worker
aborted with exit -6. Both reproduced natively on the same PLC. Trap
dispatch in this test to avoid relying on a particular native crash.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


def test_nonmanifold_geometric_edges_decline_before_dispatch(monkeypatch,tmp_path):
    with np.load(Path(__file__).parent/'fixtures/stress01_boundary_v235.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
        settings = Settings(field_max_cells=int(data['field_max_cells']),
                            field_max_steiner_points=int(data['field_max_steiner_points']))
        assert data['holes'].shape == (0,3)
    assert mesh.is_volume
    monkeypatch.setattr(meshing.subprocess, 'Popen', lambda *a, **kw: pytest.fail('unsafe dispatch'))
    audit = SimpleNamespace(directory=tmp_path, checkpoint=lambda: None)
    with pytest.raises(PlanningError) as error:
        meshing.tetrahedralize_variant(mesh, settings, audit, (0,1,2), [120.])
    assert error.value.code == 'FIELD_DOMAIN_INTERSECTION'
    assert error.value.details['overloaded_edges'] == 6
    assert error.value.details['maximum_incidence'] == 4
    assert error.value.details['machine_printability'] == 'undetermined'
