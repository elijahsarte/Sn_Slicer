"""Recorded v138 worker orientation seed and exact kinematic witness.

The test uses the existing eight-axis machine fixture matching the logged
axis names/limits. It is NOT a replay of the missing main material history.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import json
import numpy as np
from sn_slicer.config import Machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import angle, unit, transform_points

HERE=Path(__file__).parent
DATA=json.loads((HERE/'fixtures/recorded_gear_upright_v139.json').read_text())

def fixture():
    k=Kinematics(Machine.model_validate_json((HERE.parent/'fixtures/recorded_eight_axis_machine_v23.json').read_text()))
    assert [a.name for a in k.machine.axes]==DATA['axis_names']
    np.testing.assert_array_equal(np.column_stack((k.minimum,k.maximum)),DATA['axis_limits'])
    s=Settings.model_validate(DATA['settings'])
    q,p,n,t=map(lambda key:np.array(DATA[key]),('current_q','point','normal','tangent'))
    audit=NS(checkpoint=lambda:None,emit=lambda *a,**kw:None,optional_search_deadline=lambda *a:nullcontext())
    return k,s,q,p,n,t,audit

def test_recorded_independent_bed_seed_reaches_ideal_endpoint():
    k,s,q,p,n,t,a=fixture();ik=k.generic_ik
    assert angle(k.forward(q).up,[0,0,1])>6.
    # This was the only upright seed at a non-coherent v138 arrival.
    assert ik.rotary_orientation_continuation(p,n,t,q,s,rotary=True,upright=True) is None
    cs=list(ik.upright_arrival_candidates(p,n,t,q,s,a,rotary=True))
    assert cs
    c=cs[0];assert c.score[:3]==(0.,0.,0.)
    np.testing.assert_allclose(c.pose.up,[0,0,1],atol=1e-12)
    np.testing.assert_allclose(c.pose.tip,transform_points(c.pose.frames[k.machine.bed],p),atol=1e-9)
    assert c.orientation_error<=1e-5 and c.tangent_error<=1e-5
    assert CollisionWorld(k,s,a).check_pose(c.pose,p).clear  # machine only; no material prefix


def test_recorded_arrival_considers_independent_seed_before_fallback(monkeypatch):
    from sn_slicer.planner import Planner
    k,s,q,p,n,t,a=fixture()
    pl=Planner.__new__(Planner);pl.kinematics=k;pl.machine=k.machine;pl.settings=s;pl.audit=a
    pl.q=q;pl.current_point=np.asarray(DATA['start']);pl._curve=None
    w=CollisionWorld(k,s,a);pl.world=w
    checked=[];committed=[]
    # Routing oracle isolates dispatch; no claim of full chronological clearance.
    def route(q,*args):
        checked.append(q.copy());return [q]
    pl._travel_routes=route
    pl._commit_arrival=lambda c,r,n:committed.append(c)
    pl._candidates=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Preferred independent seed was skipped'))
    # No coherent lookahead in this case: old code tried only the current seed.
    assert pl.travel_to(p,n,t,True,lookahead=None)=='rotary'
    assert len(checked)==len(committed)==1
    assert committed[0].score[:3]==(0.,0.,0.)
