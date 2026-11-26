"""Counterexamples to fidelity-bin / held-wrist preference, using real FK/IK."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sn_slicer.audit import Audit
from sn_slicer.config import Axis, Settings, Transform, default_machine
from sn_slicer.geometry import Document
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Planner
from sn_slicer.quality import batch_pose_quality, pose_quality,candidate_quality,canonical_normal_preference


def wrist_machine():
    machine=default_machine()
    next(c for c in machine.components if c.name=='nozzle').parent='arm'
    for letter in 'XYZ':
        vector=['0']*3;vector['XYZ'.index(letter)]='1'
        machine.axes.append(Axis(name='Head'+letter,component='arm',speed=1000,
                                 transforms=[Transform(vector=tuple(vector))]))
    # Deliberately make bed rotation much slower than turning the head.
    for axis in machine.axes[3:6]:axis.speed=.1
    return machine


@pytest.mark.parametrize('slope', [42.5,90.])
def test_upright_bed_rotation_beats_faster_sideways_nozzle(tmp_path,slope):
    kin=Kinematics(wrist_machine())
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        normal=Rotation.from_euler('Y',slope,degrees=True).apply([0.,0.,1.])
        candidates=kin.solve([0.,0.,40.],normal,[0.,1.,0.],kin.home,settings,audit,broad=True)
        assert candidates and any(c.score[1]>.1 for c in candidates)
        best=candidates[0]
        np.testing.assert_allclose(best.pose.up,[0,0,1],atol=1e-9)
        assert best.pose.q[4]==pytest.approx(-slope,abs=1e-8)
        assert best.score[:3]==(0.,0.,0.)
        assert best.score[3]>min(c.score[3] for c in candidates)
    finally:audit.close()


def test_held_wrist_inside_tolerance_cannot_bypass_better_bed_angle(tmp_path):
    machine=wrist_machine();settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        planner=Planner(Document(trimesh.creation.box(),'test','test',np.zeros(3)),machine,settings,audit)
        planner.q[2]=40.;planner.q[7]=1.
        groups=planner._deposition_candidate_groups(np.array([1.,0.,40.]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),False)
        options,_=next(groups)
        assert options and options[0].score[:3]==(0.,0.,0.)
        np.testing.assert_allclose(options[0].pose.up,[0,0,1],atol=1e-9)
        # The old held-pose shortcut would keep this head tilted by one degree.
        assert np.linalg.norm(options[0].pose.q[6:]-planner.q[6:])>.1
    finally:audit.close()


@pytest.mark.parametrize('yaw',[0.,90.,180.,270.])
def test_angle_is_quadrant_independent_and_tip_distance_can_be_zero(yaw):
    kin=Kinematics(wrist_machine());q=kin.home.copy();q[2]=40.
    head=Rotation.from_euler('ZY',[yaw,42.5],degrees=True)
    q[6:]=head.as_euler('XYZ',degrees=True)
    pose=kin.forward(q)
    score=pose_quality(kin,pose,pose.tip,q)
    assert score[0]==0. and score[1]==pytest.approx(np.deg2rad(42.5)) and score[2]==0.


def test_being_below_target_precedes_angle_and_time():
    kin=Kinematics(wrist_machine());q=kin.home.copy();q[2]=40.;q[6]=180.
    pose=kin.forward(q)
    score=pose_quality(kin,pose,pose.tip,q)
    assert score[0]>0 and score[1]==pytest.approx(np.pi/2) and score[2]==0.


def test_batch_ranking_matches_scalar_with_acceleration_setup_and_missing_speeds():
    machine=wrist_machine();machine.axes[0].acceleration=35.;machine.axes[2].setup_seconds=.7
    machine.axes[5].speed=None
    kin=Kinematics(machine);rng=np.random.default_rng(345)
    joints=rng.uniform(kin.minimum*.8,kin.maximum*.8,(50,len(kin.home)))
    poses=[kin.forward(q) for q in joints]
    targets=np.array([p.tip for p in poses])+rng.normal(scale=.001,size=(len(poses),3))
    batch=batch_pose_quality(kin,joints,np.array([p.tip for p in poses]),np.array([p.up for p in poses]),targets,kin.home)
    scalar=np.array([pose_quality(kin,p,t,kin.home) for p,t in zip(poses,targets)])
    np.testing.assert_allclose(batch,scalar,rtol=2e-14,atol=2e-12)


def test_equivalent_windings_use_same_soft_normal_preference_before_time(tmp_path):
    from sn_slicer.wrist import upright_wrist
    machine=wrist_machine()
    for axis in machine.axes[3:]:axis.minimum=-360.;axis.maximum=360.
    kin=Kinematics(machine);settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        target_normal=Rotation.from_euler('Y',42.5,degrees=True).apply([0.,0.,1.])
        source_normal=Rotation.from_euler('Y',125.,degrees=True).apply([0.,0.,1.])
        options=upright_wrist(kin,np.array([1.,0.,40.]),target_normal,np.array([0.,1.,0.]),kin.home,settings,audit,False,42.5)
        groups={}
        for c in options:
            c.orientation_error=float(np.degrees(np.arccos(np.clip(c.pose.up@(c.pose.frames['bed'][:3,:3]@source_normal),-1.,1.))))
            c.orientation_preference=canonical_normal_preference(c,source_normal,c.orientation_error)
            groups.setdefault(c.endpoint_key,[]).append(c)
        family=max(groups.values(),key=len);assert len(family)>2
        assert len({c.orientation_preference for c in family})==1
        assert np.ptp([c.orientation_error for c in family])>0,'Fixture must exercise real FK alias roundoff'
        assert all(c.score[:3]==(0.,0.,0.) for c in family)
        chosen=min(family,key=candidate_quality)
        assert chosen.score[3:]==min(c.score[3:] for c in family)
    finally:audit.close()


def test_cached_wrist_keeps_branches_rejected_at_an_earlier_xyz(tmp_path):
    machine=wrist_machine();machine.tcp=(.3,-.2,.7)
    kin=Kinematics(machine);settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    normal=np.array([1.,0.,0.]);tangent=np.array([0.,1.,0.])
    try:
        kin.solve([170.,0.,150.],normal,tangent,kin.home,settings,audit,broad=True)
        cached=kin.solve([0.,0.,40.],normal,tangent,kin.home,settings,audit,broad=True)
        kin._wrist_cache.clear()
        fresh=kin.solve([0.,0.,40.],normal,tangent,kin.home,settings,audit,broad=True)
        assert cached and len(cached)==len(fresh)
        np.testing.assert_allclose([c.pose.q for c in cached],[c.pose.q for c in fresh],atol=1e-12,rtol=0)
        for candidate in cached:
            actual=kin.forward(candidate.pose.q)
            np.testing.assert_allclose(candidate.pose.tip,actual.tip,atol=1e-12,rtol=0)
            np.testing.assert_allclose(candidate.pose.up,actual.up,atol=1e-12,rtol=0)
    finally:audit.close()


@pytest.mark.parametrize('allow_free',[True,False])
def test_permitted_clear_heading_precedes_worse_pose_when_constrained_routes_fail(tmp_path,allow_free,monkeypatch):
    machine=wrist_machine()
    for axis in machine.axes[:6]:axis.speed=100. if axis.unit=='mm' else 40.
    for axis in machine.axes[6:]:axis.speed=None
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,allow_planar_fallback=allow_free)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'stress-heading','heading',np.zeros(3)),machine,settings,audit)
        p.q=np.array([.2386863902679034,-6.731969869435385,17.665965950153673,0.,0.,0.,
                      101.43650999199951,5.832605392967074,-90.66421476567777])
        p.current_point=p.q[:3].copy()
        point=np.array([.4588059661462747,-6.710289868900804,17.665965950153673])
        normal=np.array([.10162243900791078,-.9750708523950168,-.19725545036763617])
        tangent=point-p.current_point;tangent/=np.linalg.norm(tangent)
        real_route=p._travel_routes
        def constrained_barrier(q,point,normal):
            pose=p.kinematics.forward(q);bed=pose.frames[machine.bed][:3,:3]
            heading=bed.T@pose.frames[machine.tool][:3,:3]@p.kinematics.tool_tangent
            from sn_slicer.math3d import angle
            # A transit obstacle can reject the upright constrained approach
            # while a different permitted heading has another clear corridor.
            if angle(pose.up,[0.,0.,1.])<1e-5 and angle(heading,tangent)<4.:return None
            return real_route(q,point,normal)
        monkeypatch.setattr(p,'_travel_routes',constrained_barrier)
        with audit.deadline(20.):
            mode=p.travel_to(point,normal,tangent,True)
        pose=p.kinematics.forward(p.q)
        if allow_free:
            np.testing.assert_allclose(pose.up,[0.,0.,1.],atol=1e-9)
            assert mode=='planar_fallback'
        else:
            assert pose.up[2]<1.-1e-8 and mode=='rotary'
    finally:audit.close()


def test_below_and_inverted_postures_have_finite_costs_instead_of_exclusion():
    kin=Kinematics(wrist_machine());q=kin.home.copy();q[2]=150.
    upright=kin.forward(q);target=upright.tip.copy()
    q[7]=180.;inverted=kin.forward(q)
    # Compare at each actual TCP, isolating posture from positional error.
    upper=pose_quality(kin,upright,target,kin.home)
    lower=pose_quality(kin,inverted,inverted.tip,kin.home)
    assert np.isfinite(lower).all() and lower[0]>0 and lower[1]==np.pi/2
    assert upper<lower


@pytest.mark.parametrize('rotary',[False,True])
def test_direct_upright_yaw_family_matches_actual_fk_and_partial_bed_rotations(tmp_path,rotary):
    from sn_slicer.wrist import upright_wrist
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(wrist_machine())
        n=Rotation.from_euler('Y',42.5,degrees=True).apply([0.,0.,1.])
        point=np.array([1.,2.,40.]);tangent=np.array([0.,1.,0.])
        candidates=upright_wrist(kin,point,n,tangent,kin.home,settings,audit,rotary,22.5)
        assert candidates
        for candidate in candidates:
            actual=kin.forward(candidate.pose.q)
            np.testing.assert_allclose(actual.up,[0.,0.,1.],atol=1e-12)
            np.testing.assert_allclose(actual.frames[kin.machine.bed][:3,:3]@point,actual.tip,atol=1e-12)
            assert candidate.score[:3]==(0.,0.,0.)
            assert candidate.orientation_error<1e-5
        assert any(np.any(np.abs(c.pose.q[3:6]/90-np.round(c.pose.q[3:6]/90))>1e-3) for c in candidates)
    finally:audit.close()


def test_normal_aligned_bed_precedes_fast_perpendicular_held_but_worse_remains_permitted(tmp_path,monkeypatch):
    settings=Settings(record_state=False,allow_planar_fallback=True)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'pool','pool',np.zeros(3)),wrist_machine(),settings,audit)
        p.q[2]=40.;p.current_point=np.array([0.,0.,40.])
        normal=Rotation.from_euler('Y',25.,degrees=True).apply([0.,0.,1.])
        options,mode=next(p._deposition_candidate_groups(np.array([1.,0.,40.]),normal,np.array([0.,1.,0.]),True))
        best=options[0]
        assert not best.degraded and best.orientation_error<1e-5
        assert best.score[:3]==(0.,0.,0.) and np.any(abs(best.pose.q[3:6])>1.)
        monkeypatch.setattr(p,'_candidates',lambda *a,**k:[])
        monkeypatch.setattr(p,'_preferred_clearance_candidates',lambda *a,**k:[])
        options,mode=next(p._deposition_candidate_groups(np.array([1.,0.,40.]),normal,np.array([0.,1.,0.]),True))
        assert mode=='quality_fallback' and options[0].orientation_error==pytest.approx(25.)
        np.testing.assert_array_equal(options[0].pose.q[3:],p.q[3:])
        # No checked instruction or material may be created by proposing it.
        assert not p.plan.instructions and not p.world.centers
    finally:audit.close()


def test_unsupported_aligned_pose_is_rejected_before_any_air_motion(tmp_path,monkeypatch):
    from sn_slicer.audit import PlanningError
    from sn_slicer.kinematics import Candidate
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'screen','screen',np.zeros(3)),wrist_machine(),settings,audit)
        p.q[:3]=[1.,0.,40.];p.current_point=np.array([1.,0.,40.]);p._context['role']='wall'
        q=p.q.copy();q[:3]=[0.,2.,40.];q[5]=90.
        candidate=Candidate(p.kinematics.forward(q),(0.,0.,0.,1.,1),0.,0.,0.,False,True)
        monkeypatch.setattr(p,'_deposition_candidate_groups',lambda *a:iter([([candidate],'conventional')]))
        def forbidden(*a,**k):raise AssertionError('Unsupported proposed deposition must not trigger reorientation')
        monkeypatch.setattr(p,'_travel_routes',forbidden)
        ordinary=p._print_segment;children=[]
        class ProposedChild(Exception):pass
        def observe(point,normal,tangent,rotary,extrusion,depth,budget):
            if depth:
                children.append(normal.copy());raise ProposedChild()
            return ordinary(point,normal,tangent,rotary,extrusion,depth,budget)
        monkeypatch.setattr(p,'_print_segment',observe)
        # With no independently supported nominal path, subdividing this
        # unsupported aligned hypothesis is not a useful recovery.
        monkeypatch.setattr(p,'_preferred_clearance_candidates',lambda *a,**k:[])
        monkeypatch.setattr(p,'_spatial_contact_candidates',lambda *a,**k:[])
        with pytest.raises(PlanningError):p.print_segment(np.array([2.,0.,40.]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),False,.1)
        assert not children
        assert not p.plan.instructions and not p.world.centers
    finally:audit.close()


def test_colliding_euler_aliases_share_only_an_endpoint_rejection(tmp_path,monkeypatch):
    from collections import defaultdict
    from sn_slicer.audit import PlanningError
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'aliases','aliases',np.zeros(3)),wrist_machine(),settings,audit)
        point=np.array([0.,0.,1.]);normal=np.array([1.,0.,0.]);tangent=np.array([0.,1.,0.])
        groups=defaultdict(list)
        for c in p._candidates(point,normal,tangent,False,broad=True):groups[c.endpoint_key].append(c)
        options=next(g for key,g in groups.items() if key is not None and len(g)>1 and not p.world.check_pose(g[0].pose,point).clear)
        first=options[0].pose.frames
        for candidate in options:
            for component,matrix in candidate.pose.frames.items():np.testing.assert_allclose(matrix,first[component],atol=1e-12)
        real=p.world.check_pose;calls=[]
        def checked(*a,**k):calls.append(1);return real(*a,**k)
        monkeypatch.setattr(p.world,'check_pose',checked)
        monkeypatch.setattr(p,'_deposition_candidate_groups',lambda *a:iter([(options,'conventional')]))
        # Isolate endpoint-alias rejection from independent recovery families.
        monkeypatch.setattr(p,'_preferred_clearance_candidates',lambda *a,**k:[])
        monkeypatch.setattr(p,'_spatial_contact_candidates',lambda *a,**k:[])
        with pytest.raises(PlanningError):p.print_segment(point,normal,tangent,False,.1)
        assert len(calls)==1 and p.plan.stats['equivalent_collision_rejections']==len(options)-1
        assert not p.plan.instructions
    finally:audit.close()


@pytest.mark.parametrize('length',[2.,.02])
def test_contact_access_adjustment_preserves_source_and_position_bound(tmp_path,length):
    settings=Settings(record_state=False,record_replay=False,position_tolerance=.08)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'position','position',np.zeros(3)),wrist_machine(),settings,audit)
        a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4]);normal=np.array([0.,0.,1.])
        p.support.add(a,b,normal,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[-1.,0.,.8];p.current_point=p.q[:3].copy();p._target_start_normal=normal.copy();p._context['role']='wall'
        target=np.array([-1.+length,0.,.8]);before=len(p.world.centers)
        options=p._spatial_contact_candidates(target,normal,np.array([1.,0.,0.]),normal)
        assert options and not p.plan.instructions and len(p.world.centers)==before
        for c in options:
            assert 0<c.position_error<=settings.position_tolerance+1e-8
            pose=c.pose;actual=pose.frames[p.machine.bed][:3,:3].T@pose.tip
            assert np.linalg.norm(actual-p._actual_point())<=1.05*length+1e-10
        area=np.pi*(p.machine.filament_diameter/2)**2
        with audit.deadline(20.):
            p._print_segment(target,normal,np.array([1.,0.,0.]),False,length*.4*.45/area,0,
                             {'remaining':96,'forced_options':options,'spatial_attempted':True})
        command=p.plan.instructions[-1]
        assert command.kind=='extrude'
        np.testing.assert_array_equal(command.point,target)
        pose=p.kinematics.forward(command.joints)
        error=np.linalg.norm(pose.tip-pose.frames[p.machine.bed][:3,:3]@target)
        assert 0<error<=settings.position_tolerance+1e-8
    finally:audit.close()


def test_alignment_support_screens_actual_compensated_goal(tmp_path,monkeypatch):
    from sn_slicer.kinematics import Candidate
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'actual-goal','actual-goal',np.zeros(3)),wrist_machine(),settings,audit)
        p.q[:3]=[1.,0.,40.];p.current_point=p.q[:3].copy();p._target_start_normal=np.array([0.,0.,1.])
        target=np.array([2.,0.,40.]);actual=target+[.01,0.,0.]
        q=p.q.copy();q[5]=90.;q[:3]=p.kinematics.forward(q).frames[p.machine.bed][:3,:3]@actual
        c=Candidate(p.kinematics.forward(q),(0.,0.,.01,1.,1),.01,0.,0.,False)
        monkeypatch.setattr(p,'_deposition_candidate_groups',lambda *a:iter([([c],'quality_fallback')]))
        class ObservedActualGoal(Exception):pass
        def screen(points,normals,height,role,audit,context):
            assert context['assessment']=='hypothetical_aligned_motion'
            np.testing.assert_allclose(points[-1],actual,atol=1e-12)
            np.testing.assert_array_equal(normals[0],[0.,0.,1.])
            raise ObservedActualGoal()
        monkeypatch.setattr(p.support,'check_path',screen)
        with pytest.raises(ObservedActualGoal):p.print_segment(target,np.array([0.,0.,1.]),np.array([1.,0.,0.]),False,.1)
        assert not p.plan.instructions
    finally:audit.close()


def test_checked_alignment_retains_its_supported_endpoint(tmp_path,monkeypatch):
    from sn_slicer.kinematics import Candidate
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'retain-goal','retain-goal',np.zeros(3)),wrist_machine(),settings,audit)
        normal=np.array([0.,0.,1.]);a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4])
        p.support.add(a,b,normal,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[-1.,0.,.8];p.current_point=p.q[:3].copy();p._target_start_normal=normal;p._context['role']='wall';p._supported_path=None
        target=np.array([1.,0.,.8]);q=p.q.copy();q[5]=90.;q[:3]=p.kinematics.forward(q).frames[p.machine.bed][:3,:3]@target
        c=Candidate(p.kinematics.forward(q),(0.,0.,0.,1.,1),0.,0.,0.,False);calls=[]
        def groups(*a,**k):
            calls.append(1)
            assert len(calls)==1,'A checked approach must not discard its selected endpoint'
            return iter([([c],'conventional')])
        monkeypatch.setattr(p,'_deposition_candidate_groups',groups)
        amount=2*.4*.45/(np.pi*(p.machine.filament_diameter/2)**2)
        p.print_segment(target,normal,np.array([1.,0.,0.]),False,amount)
        assert len(calls)==1 and p.plan.instructions[-1].kind=='extrude'
        assert p.plan.instructions[-1].extrusion==pytest.approx(amount,rel=1e-8)
        np.testing.assert_array_equal(p.plan.instructions[-1].joints,q)
    finally:audit.close()


def test_preferred_alias_support_screen_reuses_only_exact_normals_per_search(tmp_path,monkeypatch):
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'alias-contact','alias-contact',np.zeros(3)),wrist_machine(),settings,audit)
        n=np.array([0.,0.,1.]);a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4])
        p.support.add(a,b,n,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[0.,0.,.8];p.current_point=p.q[:3].copy()
        p._target_start_normal=n;p._context['role']='wall';p._supported_path=None
        original=p._aligned_support;seen=set();calls=[]
        def screen(candidate,*args):
            key=(candidate.pose.frames[p.machine.bed][:3,:3].T@candidate.pose.up).tobytes()
            assert key not in seen,'Same numerical support inputs were recomputed'
            seen.add(key);calls.append(key);return original(candidate,*args)
        monkeypatch.setattr(p,'_aligned_support',screen)
        target=np.array([.1,0.,.8]);t=np.array([1.,0.,0.])
        options=p._preferred_clearance_candidates(target,n,t,False,'rotary',deposition=True)
        assert options and calls
        assert len(calls)<len(options)
        assert p.plan.stats['identical_aligned_support_reuses']>0
        # Even at identical targets, a later search must consult current
        # material again instead of retaining the previous read-only screen.
        first=len(calls);seen.clear();p.support.add([0.,0.,.4],[.1,0.,.4],n,.4)
        assert p._preferred_clearance_candidates(target,n,t,False,'rotary',deposition=True)
        assert len(calls)>first
        assert not p.plan.instructions
    finally:audit.close()


def test_supported_adjusted_field_continues_at_zero_geometric_cost_before_discovery(tmp_path,monkeypatch):
    from sn_slicer.quality import deposition_height
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,layer_height=.25)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'continue-field','continue-field',np.zeros(3)),wrist_machine(),settings,audit)
        n=Rotation.from_euler('Y',50.,degrees=True).apply([0.,0.,1.])
        actual=np.array([0.,0.,1.]);height=deposition_height(.25,50.)
        a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4])
        p.support.add(a,b,actual,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[0.,0.,.4+height];p.current_point=p.q[:3].copy();p._target_start_normal=n
        p._field_active=True;p._context['role']='wall';p._supported_path=None
        rotations=p.q[3:].copy();target=p.current_point+[.1,0.,0.]
        def unused(*args,**kwargs):pytest.fail('A checked geometric-minimum continuation should precede optional posture discovery')
        monkeypatch.setattr(p,'_preferred_clearance_candidates',unused);monkeypatch.setattr(p,'_candidates',unused)
        amount=.1*.25*.45/(np.pi*(p.machine.filament_diameter/2)**2)
        p.print_segment(target,n,np.array([1.,0.,0.]),True,amount)
        assert len(p.plan.instructions)==1
        command=p.plan.instructions[0];assert command.kind=='extrude'
        np.testing.assert_array_equal(command.joints[3:],rotations)
        pose=p.kinematics.forward(command.joints)
        assert pose_quality(p.kinematics,pose,pose.frames[p.machine.bed][:3,:3]@target,p.q)[:3]==(0.,0.,0.)
        assert command.extrusion==pytest.approx(amount)
        assert command.bead_height==pytest.approx(height)
    finally:audit.close()


def test_tiny_coherent_offset_move_has_no_phantom_length_or_filament(tmp_path):
    from sn_slicer.kinematics import Candidate
    from sn_slicer.quality import pose_quality
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'tiny-offset','tiny-offset',np.zeros(3)),wrist_machine(),settings,audit)
        a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4]);normal=np.array([0.,0.,1.])
        p.support.add(a,b,normal,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[0.,0.,.79];p.current_point=np.array([0.,0.,.8]);p._target_start_normal=normal;p._context['role']='wall'
        target=np.array([1e-5,0.,.8]);q=p.q.copy();q[0]=target[0];pose=p.kinematics.forward(q)
        c=Candidate(pose,pose_quality(p.kinematics,pose,target,p.q),.01,0.,0.,False)
        amount=1e-5*.4*.45/(np.pi*(p.machine.filament_diameter/2)**2)
        with audit.deadline(10.):p._print_segment(target,normal,np.array([1.,0.,0.]),False,amount,0,
                                                 {'remaining':96,'forced_options':[c],'spatial_attempted':True})
        assert len(p.plan.instructions)==1 and p.plan.instructions[0].kind=='extrude'
        assert p.plan.instructions[0].extrusion==pytest.approx(amount,rel=1e-8)
        np.testing.assert_array_equal(p.plan.instructions[0].point,target)
        assert np.linalg.norm(p._actual_point()-target)<=settings.position_tolerance
    finally:audit.close()


def test_endpoint_chord_bound_skips_futile_alignment_and_executes_checked_offset(tmp_path,monkeypatch):
    from sn_slicer.kinematics import Candidate
    from sn_slicer.quality import pose_quality
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'chord-bound','chord-bound',np.zeros(3)),wrist_machine(),settings,audit)
        normal=np.array([0.,0.,1.]);a=np.array([-2.,0.,.4]);b=np.array([2.,0.,.4])
        p.support.add(a,b,normal,.4);p.world.deposit_many([a],[b],height=.4,width=.45)
        p.q[:3]=[-.013,0.,.8];p.current_point=np.array([0.,0.,.8]);p._target_start_normal=normal;p._context['role']='wall'
        target=np.array([.064,0.,.8]);nominal=p.q.copy();nominal[5]=30.
        bed=p.kinematics.forward(nominal).frames[p.machine.bed]
        nominal[:3]=bed[:3,:3]@target
        compensated=p.q.copy();compensated[0]=target[0]-.013
        def candidate(q):
            pose=p.kinematics.forward(q);bed=pose.frames[p.machine.bed]
            return Candidate(pose,pose_quality(p.kinematics,pose,bed[:3,:3]@target,p.q),0.,0.,0.,False)
        monkeypatch.setattr(p,'_deposition_candidate_groups',lambda *a:iter([([candidate(nominal),candidate(compensated)],'conventional')]))
        def forbidden(*a,**k):raise AssertionError('No reorientation can shorten the fixed-endpoint chord')
        monkeypatch.setattr(p,'_align_clearance_pose',forbidden)
        amount=.064*.4*.45/(np.pi*(p.machine.filament_diameter/2)**2)
        p.print_segment(target,normal,np.array([1.,0.,0.]),False,amount)
        assert p.plan.stats['endpoint_length_rejections']==1
        assert len(p.plan.instructions)==1 and p.plan.instructions[0].kind=='extrude'
        np.testing.assert_array_equal(p.plan.instructions[0].point,target)
        assert p.plan.instructions[0].extrusion==pytest.approx(amount,rel=1e-8)
        assert np.linalg.norm(p._actual_point()-target)<=settings.position_tolerance
    finally:audit.close()
