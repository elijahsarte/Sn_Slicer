"""Hypothetical deposition preflight and golden-cost ranking, using real FK.

The collision oracle is explicitly injected in these focused tests; they do
not certify a whole model or replace the native collision regression suite.
"""
from types import SimpleNamespace
import numpy as np
from sn_slicer.quality import candidate_quality, pose_quality
from sn_slicer.math3d import transform_points
from test_v27_run_grounded_field_rotary import setup_field


def test_upright_rotary_can_beat_held_without_tilting_head():
    p, end, normal, tangent = setup_field(.015)
    ik=p.kinematics.generic_ik
    mixed=ik.rotary_orientation_continuation(end,normal,tangent,p.q,p.settings,rotary=False)
    held=ik.affine_continuation(end,normal,tangent,p.q,p.settings)
    chosen,mode=next(p._deposition_candidate_groups(end,normal,tangent,False))
    chosen=chosen[0]
    assert mode=='rotary'
    assert chosen.score[:3]==held.score[:3]==(0.,0.,0.)
    assert mixed.score[1]>0
    assert candidate_quality(chosen)<candidate_quality(held)<candidate_quality(mixed)
    np.testing.assert_allclose(chosen.pose.up,[0,0,1],atol=1e-10)


def test_worse_rotary_is_not_preferred_when_upright_family_unavailable(monkeypatch):
    p,end,n,t=setup_field(.015)
    ik=p.kinematics.generic_ik;real=ik.rotary_orientation_continuation
    monkeypatch.setattr(ik,'rotary_orientation_continuation',lambda *a,**kw: None if kw.get('upright') else real(*a,**kw))
    groups=p._deposition_candidate_groups(end,n,t,False)
    a,mode=next(groups);b,second=next(groups)
    assert mode=='conventional' and second=='rotary'
    assert candidate_quality(a[0])<candidate_quality(b[0])


def aligned_fixture(monkeypatch):
    p,end,n,t=setup_field(.1)
    # Undo v27 fixture's interpolation test double to exercise real FK.
    del p._candidate_direct_interpolation_ok
    k=p.kinematics;candidate=k.generic_ik.rotary_orientation_continuation(end,n,t,p.q,p.settings,rotary=False,upright=True)
    assert candidate is not None
    calls=[]
    p.world=SimpleNamespace(check_pose=lambda *a:SimpleNamespace(clear=True))
    def route(*args):calls.append('travel');return None
    p._travel_routes=route
    p._retract=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('No state commit allowed'))
    return p,end,n,t,candidate,calls


def test_hypothetical_aligned_bead_collision_prevents_travel_search(monkeypatch):
    p,end,n,t,c,calls=aligned_fixture(monkeypatch)
    def sweep(a,b,contact):
        calls.append('deposition')
        np.testing.assert_allclose(contact,[p.current_point,end])
        np.testing.assert_allclose(b,c.pose.q)
        assert not np.array_equal(a,p.q)
        return SimpleNamespace(clear=False)
    p.world.sweep=sweep
    assert not p._align_clearance_pose(c,p.current_point,n,180.,end)
    assert calls==['deposition']


def test_clear_aligned_bead_still_requires_travel_search(monkeypatch):
    p,end,n,t,c,calls=aligned_fixture(monkeypatch)
    def sweep(*a):calls.append('deposition');return SimpleNamespace(clear=True)
    p.world.sweep=sweep
    assert not p._align_clearance_pose(c,p.current_point,n,180.,end)
    assert calls==['deposition','travel']


def test_nominal_source_endpoint_defines_aligned_length_not_shifted_tip(monkeypatch):
    p,end,n,t,c,calls=aligned_fixture(monkeypatch)
    # A distinct nominal endpoint much closer to the start: the same
    # hypothetical physical chord cannot be justified by its shifted target.
    nominal=p.current_point+(end-p.current_point)*.1
    p.world.sweep=lambda *a:(_ for _ in ()).throw(AssertionError('Invalid source chord must be rejected first'))
    assert not p._align_clearance_pose(c,p.current_point,n,180.,nominal)
    assert calls==[]


def test_recorded_remote_endpoint_admits_direct_small_reorientation():
    import json
    from pathlib import Path
    from sn_slicer.config import Machine, Settings
    from sn_slicer.kinematics import Kinematics, Candidate
    from sn_slicer.planner import Planner
    from test_v27_run_grounded_field_rotary import Audit
    fixture=json.loads((Path(__file__).parent/'fixtures'/'recorded_short_field_failure_v28.json').read_text())
    p=Planner.__new__(Planner)
    p.kinematics=Kinematics(Machine.model_validate(fixture['machine']))
    p.machine=p.kinematics.machine;p.settings=Settings.model_validate(fixture['settings']);p.audit=Audit()
    p.q=np.array(fixture['q_start']);p.current_point=np.array(fixture['start']);p._curve=None
    point=np.array(fixture['point']);normal=np.array(fixture['normal']);tangent=np.array(fixture['tangent'])
    remote=p.kinematics.forward(np.array(fixture['q_remote']))
    target=transform_points(remote.frames[p.machine.bed],point)
    c=Candidate(remote,pose_quality(p.kinematics,remote,target,p.q),float(np.linalg.norm(remote.tip-target)),0.,0.,True)
    assert not p._candidate_direct_interpolation_ok(c,point)
    choices=p._short_field_candidates(c,point,normal,tangent,True)
    assert choices and all(p._candidate_direct_interpolation_ok(q,point) for q,_ in choices)
    assert all(np.max(np.abs(q.pose.q-p.q))<np.max(np.abs(remote.q-p.q)) for q,_ in choices)
    assert all(q.position_error<=p.settings.position_tolerance for q,_ in choices)
    assert [candidate_quality(q) for q,_ in choices]==sorted(candidate_quality(q) for q,_ in choices)
    # Heading relaxation is permitted only by the existing fallback setting.
    p.settings.allow_planar_fallback=False
    assert all(q.tangent_error<=p.settings.orientation_tolerance+1e-7 for q,_ in p._short_field_candidates(c,point,normal,tangent,True))
