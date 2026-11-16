import numpy as np
import pytest
import trimesh
from sn_slicer.audit import Audit,PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_failed_shared_normals_do_not_spend_time_scanning_layer_order(tmp_path,monkeypatch):
    def reversed_normals(vertices,cells,normals,weights):
        return np.tile([0.,0.,-1.],(len(vertices),1)),{'minimum_forward_normal_cosine':-1.,'unresolved_vertices':[0]}
    monkeypatch.setattr('sn_slicer.field_normals.coherent_vertex_normals',reversed_normals)
    def forbidden(*args,**kwargs):raise AssertionError('An already rejected chart must not run layer ordering')
    monkeypatch.setattr('sn_slicer.chunks._support_transition',forbidden)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:RotationField(trimesh.creation.box(),audit.settings,audit)
        assert failure.value.code=='FIELD_NORMAL_CHART'
        rejected=[r for r in failure.value.details['candidates'] if not r.get('normal_coherent',True)]
        assert rejected and all(r['supported_order'] is None and not r['layer_order_evaluated'] for r in rejected)
    finally:audit.close()


def test_normal_coherent_candidate_still_requires_layer_order(tmp_path,monkeypatch):
    calls=[]
    def unsupported(*args,**kwargs):calls.append(1);return (0.,None)
    monkeypatch.setattr('sn_slicer.chunks._support_transition',unsupported)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:RotationField(trimesh.creation.box(),audit.settings,audit)
        assert failure.value.code=='FIELD_REQUIRES_SUPPORT' and calls
        evaluated=[r for r in failure.value.details['candidates'] if r.get('layer_order_evaluated')]
        assert evaluated and all(r['supported_order'] is False for r in evaluated)
    finally:audit.close()
