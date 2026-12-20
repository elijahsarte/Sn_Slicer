"""An enclosing chart deadline can interrupt a live native mesher."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import field_charts, meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


@pytest.mark.parametrize('save_error',[False,True])
def test_chart_expiry_preserves_native_input_and_scope(tmp_path,monkeypatch,save_error):
    mesh = trimesh.creation.box(extents=(1.,2.,3.))
    clock = [0.]
    monkeypatch.setattr(field_charts,'monotonic',lambda:clock[0])
    audit = field_charts._ChartAudit(SimpleNamespace(directory=tmp_path,checkpoint=lambda:None),5.)
    worker = SimpleNamespace(returncode=None)
    worker.poll = lambda:worker.returncode
    worker.kill = lambda:setattr(worker,'returncode',-9)
    worker.wait = lambda timeout:worker.returncode
    def start(*args,**kwargs):
        clock[0] = 6.
        return worker
    monkeypatch.setattr(meshing.subprocess,'Popen',start)
    if save_error:
        def no_space(*args):
            raise OSError('storage unavailable')
        monkeypatch.setattr(meshing.shutil,'copyfile',no_space)
    with pytest.raises(PlanningError) as caught:
        meshing.tetrahedralize_variant(mesh,Settings(),audit,(1,2,0),[100.])
    assert worker.returncode == -9
    assert caught.value.code == 'FIELD_SEARCH_TIME_LIMIT'
    details = caught.value.details
    assert details['active_frame']=='original' and details['rigid_chart_attempts']==[]
    assert details['limit_s']==5. and details['elapsed_s']==6.
    assert details['meshing_attempts'][0]['code']==caught.value.code
    assert details['worker_started']
    if save_error:
        assert 'input_mesh' not in details
        assert details['input_save_error']=='storage unavailable'
        assert details['meshing_attempts'][0]['input_save_error']=='storage unavailable'
        return
    assert details['meshing_attempts'][0]['input_mesh']==details['input_mesh']
    with np.load(details['input_mesh']) as sent:
        np.testing.assert_array_equal(sent['vertices'],mesh.vertices[:,[1,2,0]])
        np.testing.assert_array_equal(sent['faces'],mesh.faces)
