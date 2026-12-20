"""Native deadline and evidence at dispatch and worker completion."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings


@pytest.mark.parametrize('phase',['input','returned','running'])
def test_no_dispatch_or_acceptance_after_native_deadline(tmp_path,monkeypatch,phase):
    now = [0.]
    calls = []
    mesh = trimesh.creation.box()
    audit = SimpleNamespace(directory=tmp_path,checkpoint=lambda:None)
    settings = Settings(field_meshing_time_limit=120)
    monkeypatch.setattr(meshing,'time',SimpleNamespace(monotonic=lambda:now[0],
        sleep=lambda delay:now.__setitem__(0,now[0]+delay)))
    def holes(*args):
        if phase == 'input':
            now[0] = 4.
        return np.empty((0,3))
    monkeypatch.setattr(meshing,'closed_void_points',holes)
    class Worker:
        def __init__(self,cmd,**kwargs):
            calls.append(self)
            folder = Path(kwargs['cwd'])
            now[0] = 4.
            self.returncode = None if phase == 'running' else 0
            if self.returncode == 0:
                from scipy.spatial import Delaunay
                np.savez(folder/'output.npz',points=mesh.vertices,cells=Delaunay(mesh.vertices).simplices)
                (folder/'response.json').write_text(json.dumps({'status':'ok'}))
        def poll(self):
            return self.returncode
        def kill(self):
            self.returncode=-9
        def wait(self,timeout):
            return self.returncode
    monkeypatch.setattr(meshing.subprocess,'Popen',Worker)
    with pytest.raises(PlanningError) as caught:
        meshing.tetrahedralize_variant(mesh,settings,audit,(0,1,2),[3.])
    assert caught.value.code == 'FIELD_MESHER_TIME_LIMIT'
    assert len(calls) == (phase != 'input')
    assert all(worker.returncode is not None for worker in calls)
    details = caught.value.details
    assert details['seconds'] == 3. and details['elapsed_s'] == 4.
    assert details['machine_printability'] == 'undetermined'
    with np.load(details['input_mesh']) as sent:
        np.testing.assert_array_equal(sent['vertices'],mesh.vertices)
        np.testing.assert_array_equal(sent['faces'],mesh.faces)
        assert sent['holes'].shape == (0,3)
    assert details['meshing_attempts'][0]['input_mesh'] == details['input_mesh']
