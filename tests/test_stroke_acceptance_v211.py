"""Isolate the publication decision after a private wall stroke returns."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sn_slicer import independent_wall
from test_independent_profiled_wall_v187 import setup_case


class ProbePlanner(NS):
    def travel_to(self, point, normal, tangent, rotary):
        self.q = point.copy()

    def _actual_point(self):
        return self.q.copy()


@pytest.mark.parametrize('fault', ['low', 'high', 'nan', 'missing', 'obstructed', 'none'])
def test_each_stroke_is_verified_before_publication(monkeypatch, fault):
    pts = np.array([[0.,0.,0.], [1.,0.,0.], [1.,0.,1.], [0.,0.,1.], [0.,0.,0.]])
    base,path,mapped,normals,ends = setup_case(pts)
    owner = ProbePlanner(**vars(base))
    owner.world.check_pose = lambda pose, target: NS(clear=not (
        fault == 'obstructed' and np.array_equal(target,pts[2])))
    calls = []

    def simulate(p,start,end,n0,n1,tangent,rotary,amount,*rest):
        # Simulate only the inner executor. The real private suffix,
        # geometric seam proof and publication checks remain in use.
        calls.append(end.copy())
        p.q = p.current_point = end.copy()
        center = (start+end)*.5 - n0*.1
        axes = np.column_stack((tangent,np.cross(n0,tangent),n0))
        half = np.array([.5,.2,.1])
        p.support.index.insert(len(p.support.beads),tuple(center-1)+tuple(center+1))
        p.support.beads.append((center,axes,half))
        if fault=='missing' and len(calls)==2:
            return
        if len(calls)==2:
            amount = {'low':.94, 'high':1.06, 'nan':float('nan')}.get(fault,amount)
        p.plan.instructions.append(NS(kind='extrude',extrusion=amount))

    monkeypatch.setattr(independent_wall,'print_height_profile',simulate)
    result = independent_wall.try_independent_wall(owner,path,mapped,pts,normals,ends,
                                                   np.zeros(4,bool),np.ones(4),.2)
    assert result is (fault=='none')
    assert len(calls)==(4 if result else 2)
    assert len(owner.plan.instructions)==len(owner.support.beads)==(5 if result else 1)
