"""A terminal native failure must preserve previous cyclic attempts."""
from types import SimpleNamespace

import pytest
import trimesh

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_process_failure_after_scoped_retry_preserves_both_attempts(monkeypatch):
    timeout = {'mode':'normalized-quality','input_mesh':'timeout.npz'}
    crash = {'mode':'quality','input_mesh':'crash.npz','exit_code':-6}
    def initialize(self,mesh,settings,audit,support,substrate,radial,fixed,permutation,remaining):
        if permutation == (0,1,2):
            raise PlanningError('FIELD_MESHER_TIME_LIMIT','Retry expired',
                                variant_retry_timeout=True,seconds=3.,meshing_attempts=[timeout])
        raise PlanningError('FIELD_MESHER_PROCESS','Worker exited',exit_code=-6,
                            meshing_attempts=[crash])
    monkeypatch.setattr(RotationField,'_initialize',initialize)
    with pytest.raises(PlanningError) as caught:
        RotationField(trimesh.creation.box(),Settings(),SimpleNamespace(checkpoint=lambda:None))
    assert caught.value.code == 'FIELD_MESHER_PROCESS'
    assert caught.value.details['exit_code'] == -6
    assert caught.value.details['mesh_variants'] == [
        dict(permutation=(0,1,2),code='FIELD_MESHER_TIME_LIMIT',retry_limit_s=3.,meshing_attempts=[timeout]),
        dict(permutation=(1,2,0),code='FIELD_MESHER_PROCESS',meshing_attempts=[crash])]


def test_terminal_worker_exit_retains_original_chart(monkeypatch):
    import numpy as np
    from sn_slicer import field_charts

    mesh = trimesh.creation.box()
    chunk = SimpleNamespace(id='part',mesh=mesh,substrate=mesh.copy(),support_points=mesh.vertices[:3])
    audit = SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    settings = Settings(instruction_shortcut_version=5,allow_planar_fallback=False)
    monkeypatch.setattr(field_charts,'chart_frames',lambda chunk:[(np.eye(4),0.)])
    def field(*args,**kwargs):
        if '_chart_to_source' not in kwargs:
            raise PlanningError('FIELD_FOLD','Chart folded')
        raise PlanningError('FIELD_MESHER_PROCESS','Worker exited',exit_code=-6,
                            meshing_attempts=[{'input_mesh':'crash.npz'}])
    monkeypatch.setattr(field_charts,'RotationField',field)
    with pytest.raises(PlanningError) as caught:
        field_charts._search_field_chart(chunk,settings,audit)
    assert caught.value.code == 'FIELD_MESHER_PROCESS'
    assert caught.value.details['rigid_chart_attempts'] == [
        dict(frame='original',code='FIELD_FOLD'),
        dict(frame=0,code='FIELD_MESHER_PROCESS',meshing_attempts=[{'input_mesh':'crash.npz'}])]
