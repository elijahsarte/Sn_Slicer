from types import SimpleNamespace

import numpy as np

from sn_slicer.audit import Audit
from sn_slicer.config import Settings
from sn_slicer.routing import find_route
import pytest


def test_bidirectional_travel_search_avoids_obstacle(tmp_path):
    class World:
        def sweep(self, a, b, *args, **kwargs):
            points = np.linspace(a, b, 129)
            obstructed = (abs(points[:, 0]) < .4) & (abs(points[:, 1]) < .6)
            return SimpleNamespace(clear=not np.any(obstructed))
    kinematics = SimpleNamespace(minimum=np.array([-2.,-2]), maximum=np.array([2.,2]), rotary=np.array([False,False]))
    start, goal = np.array([-1.,0]), np.array([1.,0])
    world = World(); audit = Audit(Settings(), tmp_path)
    try:
        assert not world.sweep(start, goal).clear
        route = find_route(kinematics, world, start, goal, None, 160, audit)
    finally:
        audit.close()
    assert route is not None and np.allclose(route[-1], goal)
    previous = start
    for point in route:
        assert world.sweep(previous, point).clear
        assert np.all(point >= kinematics.minimum) and np.all(point <= kinematics.maximum)
        previous = point


def test_zero_search_budget_does_not_claim_a_route(tmp_path):
    audit = Audit(Settings(), tmp_path)
    try:
        assert find_route(None, None, [0], [1], None, 0, audit) is None
    finally:
        audit.close()


@pytest.mark.parametrize('translation',[0.,1.])
def test_fixed_tcp_rotation_avoids_material_hit_from_linear_carriage_motion(tmp_path,translation):
    import trimesh
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    from test_geometric_priorities import wrist_machine
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'fixed-tcp','fixed-tcp',np.zeros(3)),wrist_machine(),settings,audit)
        point=np.array([10.,0.,30.]);start=p.kinematics.home.copy();start[:3]=point
        goal=start.copy();goal[4]=-42.5
        destination_point=point+np.array([0.,translation,0.])
        goal[:3]=p.kinematics.forward(goal).frames['bed'][:3,:3]@destination_point
        bad=p.kinematics.part_poses(((start+goal)*.5)[None,:])[0][0]
        # Actual material is below the held contact point, where interpolating
        # the endpoint carriage coordinates makes the nozzle bow into it.
        p.world.centers.append(bad);p.world.radii.append(.2);p.world.maximum_bead_radius=.2
        contact=np.array([point,destination_point])
        assert p.world.check_pose(p.kinematics.forward(start),point).clear
        assert p.world.check_pose(p.kinematics.forward(goal),point).clear
        sweep=lambda a,b:p.world.sweep(a,b,contact,travel=True)
        assert not sweep(start,goal).clear
        p.q=start.copy();p.current_point=point.copy()
        route=p._travel_routes(goal,destination_point,np.array([0.,0.,1.]))
        assert route is not None
        previous=start
        for q in route:
            assert sweep(previous,q).clear
            samples=previous+np.array([.25,.5,.75])[:,None]*(q-previous)
            actual,_=p.kinematics.part_poses(samples)
            endpoints,_=p.kinematics.part_poses(np.array([previous,q]))
            expected=endpoints[0]+np.array([.25,.5,.75])[:,None]*(endpoints[1]-endpoints[0])
            assert np.max(np.linalg.norm(actual-expected,axis=1))<=min(settings.position_tolerance,settings.chord_tolerance)
            previous=q
        np.testing.assert_array_equal(route[-1],goal)
        assert not p.plan.instructions and len(p.world.centers)==1
    finally:audit.close()


@pytest.mark.parametrize('block_approach',[False,True])
def test_planner_composes_distinct_withdrawal_and_approach_through_remote_park(tmp_path,monkeypatch,block_approach):
    import trimesh
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    from test_geometric_priorities import wrist_machine
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'corridor','corridor',np.zeros(3)),wrist_machine(),settings,audit)
        p.q[:3]=[0.,0.,40.];p.current_point=np.array([0.,0.,40.]);start=p.q.copy()
        goal=start.copy();goal[5]=42.5
        outward=start.copy();outward[:3]=[6.,0.,40.]
        inward=goal.copy();inward[:3]=p.kinematics.forward(goal).frames['bed'][:3,:3]@np.array([0.,6.,40.])
        height=float(np.linalg.norm(p.document.mesh.vertices,axis=1).max())+45+settings.travel_lift
        park0=start.copy();park0[:3]=[0.,0.,height]
        park1=goal.copy();park1[:3]=park0[:3]
        allowed=[(start,outward),(outward,park0),(park0,park1),(inward,goal)]
        if not block_approach:allowed.append((park1,inward))
        calls={}
        def clear(a,b):
            if np.array_equal(a,b):return True
            return any(np.allclose(a,x,atol=1e-9,rtol=0) and np.allclose(b,y,atol=1e-9,rtol=0) for x,y in allowed)
        def sweep(a,b,*args,**kwargs):
            p.kinematics.check_limits(a);p.kinematics.check_limits(b)
            key=(a.tobytes(),b.tobytes());calls[key]=calls.get(key,0)+1
            return SimpleNamespace(clear=clear(a,b))
        def world_pose(point,up,seed):
            q=seed.copy();q[:3]=point
            return q if np.all(q>=p.kinematics.minimum) and np.all(q<=p.kinematics.maximum) else None
        monkeypatch.setattr(p.world,'sweep',sweep);monkeypatch.setattr(p,'_world_pose',world_pose)
        monkeypatch.setattr('sn_slicer.planner.find_route',lambda *args:None)
        route=p._travel_routes(goal,np.array([0.,0.,40.]),np.array([0.,0.,1.]))
        assert max(calls.values())==1,'Repeated immutable legs should reuse exact ordered sweep results'
        if block_approach:
            assert route is None
        else:
            assert route is not None
            previous=start
            for q in route:assert clear(previous,q);previous=q
            np.testing.assert_array_equal(route[-1],goal)
            assert any(np.array_equal(q,outward) for q in route)
            assert any(np.array_equal(q,inward) for q in route)
        assert not p.plan.instructions
    finally:audit.close()


@pytest.mark.parametrize('accept_new_family',[False,True])
def test_arrival_routes_distinct_family_before_aliases_but_retains_aliases(tmp_path,monkeypatch,accept_new_family):
    import trimesh
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    from sn_slicer.wrist import upright_wrist
    from test_geometric_priorities import wrist_machine
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'families','families',np.zeros(3)),wrist_machine(),settings,audit)
        point=np.array([0.,0.,40.]);normal=np.array([0.,0.,1.]);tangent=np.array([0.,1.,0.])
        aliases=upright_wrist(p.kinematics,point,normal,tangent,p.q,settings,audit,False,0.)[:2]
        alternative=upright_wrist(p.kinematics,point,normal,tangent,p.q,settings,audit,False,42.5)[0]
        assert len(aliases)==2 and aliases[0].endpoint_key==aliases[1].endpoint_key
        monkeypatch.setattr(p,'_candidates',lambda *args,**kwargs:aliases)
        monkeypatch.setattr(p,'_preferred_clearance_candidates',lambda *args,**kwargs:[(alternative,'conventional')])
        monkeypatch.setattr(p,'_normal_clearance_groups',lambda *args,**kwargs:iter(()))
        monkeypatch.setattr(p,'_optional_numerical_candidates',lambda *args,**kwargs:[])
        attempts=[]
        def route(q,*args):
            attempts.append(q.copy())
            target=alternative if accept_new_family else aliases[1]
            return [q] if np.array_equal(q,target.pose.q) else None
        monkeypatch.setattr(p,'_travel_routes',route)
        p.travel_to(point,normal,tangent,False)
        np.testing.assert_array_equal(attempts[0],aliases[0].pose.q)
        np.testing.assert_array_equal(attempts[1],alternative.pose.q)
        if not accept_new_family:np.testing.assert_array_equal(attempts[-1],aliases[1].pose.q)
    finally:audit.close()
