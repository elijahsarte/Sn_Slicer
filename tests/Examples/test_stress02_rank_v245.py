"""Stress 02 .239 run 20261219T200844-514a7dee, chunk-002 preflight.

Use the same worker input and the two native unrefined outputs reproduced
in the .242 sweep. Simulate the observed normalized-quality stall.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import meshing
from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.field import RotationField


def test_normalized_retry_leaves_time_for_valid_cyclic_domain(tmp_path,monkeypatch):
    with np.load(Path(__file__).parent/'fixtures/stress02_rank_v245.npz') as src:
        data = dict(src)
    mesh = trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    audit = SimpleNamespace(directory=tmp_path,checkpoint=lambda:None,emit=lambda *a,**k:None)
    clock = [0.]
    calls = []
    class Worker:
        def __init__(self,command,**kwargs):
            folder = Path(kwargs['cwd'])
            mode = command[-1] if len(command)>6 else 'quality'
            calls.append(mode)
            self.returncode = None if mode == 'normalized-quality' else 0
            if self.returncode is None:
                return
            if mode == 'quality':
                response = dict(status='error',message='Internal TetGen error within `recoversubfaces`.')
            else:
                with np.load(folder/'input.npz') as submitted:
                    prefix = '' if len(calls)==2 else 'retry_'
                    expected = mesh.vertices if not prefix else mesh.vertices[:,[1,2,0]]
                    np.testing.assert_array_equal(submitted['vertices'],expected)
                np.savez(folder/'output.npz',points=data[prefix+'points'],cells=data[prefix+'cells'])
                response = dict(status='ok')
            (folder/'response.json').write_text(json.dumps(response))
        def poll(self):
            return self.returncode
        def kill(self):
            self.returncode = -9
        def wait(self,timeout):
            return self.returncode
    monkeypatch.setattr(meshing.subprocess,'Popen',Worker)
    monkeypatch.setattr(meshing,'time',SimpleNamespace(monotonic=lambda:clock[0],
        sleep=lambda seconds:clock.__setitem__(0,clock[0]+1.)))
    def initialize(self,mesh,settings,audit,support,substrate,radial,fixed,permutation,remaining):
        self.points,self.cells = meshing.tetrahedralize_variant(mesh,settings,audit,permutation,remaining)
    monkeypatch.setattr(RotationField,'_initialize',initialize)
    remaining = meshing.MeshingAllowance(120.)
    result = RotationField(mesh,Settings(),audit,_meshing_remaining=remaining)
    assert calls == ['quality','unrefined','normalized-quality','quality','unrefined']
    assert 0 < remaining[0] < 120
    assert len(result.cells)==2024
    edges = result.points[result.cells[:,1:]]-result.points[result.cells[:,0,None]]
    assert np.abs(np.linalg.det(edges)).sum()/6 == pytest.approx(mesh.volume,abs=1e-9)
