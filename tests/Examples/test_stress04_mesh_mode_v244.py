"""Native dispatch for the tighter .243 shell repair on Stress 04."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_repaired_slivers_offer_boundary_mode_and_keep_quality(monkeypatch):
    with np.load(Path(__file__).parent/'fixtures/stress04_layout_v241.npz') as data:
        source = trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    audit = SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    calls = []
    class Captured(Exception):
        pass
    def probe(mesh, settings, audit, **kwargs):
        calls.append((kwargs.get('_unrefined',False),kwargs['_deadline'],mesh))
        if len(calls)==1:
            raise PlanningError('FIELD_DOMAIN_VOLUME','Rejected boundary-only proposal')
        raise Captured()
    monkeypatch.setattr(meshing,'tetrahedralize',probe)
    with pytest.raises(Captured):
        RotationField(source,Settings(),audit)
    assert [row[0] for row in calls] == [True,False]
    assert calls[0][1] == calls[1][1]
    assert calls[0][2] is calls[1][2]
