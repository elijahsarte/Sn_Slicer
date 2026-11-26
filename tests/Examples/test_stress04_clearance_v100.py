"""Reconstructed failure witnesses from recorded .97 replay; no model-name paths in production."""
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.clearance_recovery import local_clearance_candidates
from sn_slicer.isolated_motion import MotionReuseDeclined,check_speculative_budget,check_ordered_motion

FIX=Path(__file__).parent/'fixtures'
F=json.loads((FIX/'stress04_failure_v100.json').read_text())

class ExactAABB:
    """Test-only exhaustive AABB query; same overlap semantics as native Rtree."""
    def __init__(self,centers,axes,halves):
        extent=halves[:,0,None]*abs(axes[:,:,0])+halves[:,1,None]*np.sqrt(axes[:,:,0]**2+axes[:,:,1]**2)+halves[:,2,None]*abs(axes[:,:,2])
        self.lo=centers-extent;self.hi=centers+extent
    def intersection(self,box):
        return iter(np.flatnonzero(np.all((self.lo<=box[3:])&(self.hi>=box[:3]),axis=1)))

@pytest.fixture(scope='module')
def actual():
    k=Kinematics(Machine.model_validate(F['machine']));s=Settings.model_validate(F['settings']);a=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kw:None)
    with np.load(FIX/'stress04_prefix_v100.npz') as x: d={n:x[n] for n in x.files}
    w=CollisionWorld(k,s,a)
    w.centers.extend(d['sphere_centers']);w.radii.extend(d['sphere_radii']);w._include_material(d['sphere_centers'],d['sphere_radii']);w._index_pending()
    c,r,h=d['centers'],d['axes'],d['halves']
    w.register_material_geometry(SimpleNamespace(_bead_limit=None,bulk_loading=False,index=ExactAABB(c,r,h),geometry_arrays=lambda ids:(c[ids],r[ids],h[ids])))
    return k,s,a,w,d

def test_recorded_arm_bed_rejection(actual):
    k,s,a,w,d=actual
    result=w.check_pose(k.forward(F['last_solver_q']),np.array(F['segment']['point']))
    assert not result.clear and set(result.pair)=={'bed','arm'}


def test_local_collision_recovery_proposes_real_prefix_endpoint(actual):
    k,s,a,w,d=actual;seg=F['segment'];point=np.array(seg['point']);start=np.array(seg['start'])
    candidates=local_clearance_candidates(k,w,s,a,d['q'],point,seg['normal'],seg['tangent'],start=start)
    assert candidates, 'No collision-clear endpoint in reconstructed material'
    for c in candidates:
        assert c.position_error<=s.position_tolerance
        assert w.check_pose(c.pose,point).clear
    # A clear endpoint alone is NOT a valid deposition. Require at least one
    # collision-clear joint interpolation; support is a separate predicate.
    assert any(clear_trace(k,s,w,d['q'],c,start,point) is not None for c in candidates)


def clear_trace(k,s,w,q,c,start,point):
    """Direct or separate clear alignment then a source-faithful deposition."""
    bed=c.pose.frames[k.machine.bed][:3,:3];up=bed.T@c.pose.up
    tangent=bed.T@c.pose.frames[k.machine.tool][:3,:3]@k.tool_tangent
    aligned=k.generic_ik.affine_continuation(start,up,tangent,c.pose.q,s)
    for base in [q]+([aligned.pose.q] if aligned is not None else []):
        count=max(5,int(np.ceil(np.max(abs(c.pose.q-base)/np.where(k.rotary,min(2.,s.collision_step_deg),min(s.line_width,s.layer_height)/2))))+1,int(np.ceil(np.linalg.norm(point-start)/(min(s.line_width,s.layer_height)/2)))+1)
        u=np.linspace(0,1,count)[:,None];p,n=k.part_poses(base+(c.pose.q-base)*u)
        if np.linalg.norm(p-(start+(point-start)*u),axis=1).max()>s.chord_tolerance+s.position_tolerance:continue
        if np.linalg.norm(np.diff(p,axis=0),axis=1).sum()>1.05*np.linalg.norm(point-start):continue
        if not np.array_equal(base,q) and not w.sweep(q,base,start).clear:continue
        if w.sweep(base,c.pose.q,np.array([start,point])).clear:return p,n
    return None


def test_reconstructed_frozen_support(actual):
    # Exercise the real support predicates with an independent exhaustive
    # index. Native R-tree insertion/rebuild is not part of this fixture.
    from sn_slicer.support import MaterialSupport
    from sn_slicer.quality import deposition_height
    k,s,a,w,d=actual;seg=F['segment'];point=np.array(seg['point']);start=np.array(seg['start'])
    sel=d['ids']<21652;c,r,h=d['centers'][sel],d['axes'][sel],d['halves'][sel]
    mat=MaterialSupport(s,None,bead_index=ExactAABB(c,r,h));mat.beads=list(zip(c,r,h));mat._bead_limit=len(c)
    candidates=local_clearance_candidates(k,w,s,a,d['q'],point,seg['normal'],seg['tangent'],start=start)
    from sn_slicer.audit import PlanningError
    for candidate in candidates:
        trace=clear_trace(k,s,w,d['q'],candidate,start,point)
        if trace is None:continue
        p,n=trace;u=np.linspace(0,1,len(p))[:,None]
        ref=np.array(F['last_instruction']['normal'])*(1-u)+np.array(seg['normal'])*u;ref/=np.linalg.norm(ref,axis=1)[:,None]
        angle=np.degrees(np.arccos(np.clip(np.sum(n*ref,axis=1),-1,1))).max();height=deposition_height(s.layer_height,angle)
        try:
            checked=mat.check_path(p,n,height,'wall',a);mat.check_motion(p,n,height,checked,role='wall')
        except PlanningError:continue
        return
    pytest.fail('No collision- and support-checked local trace from reconstructed prefix')

@pytest.mark.parametrize('worker',F['worker_failures'],ids=[w['context']['chunk']+'-'+w['run'] for w in F['worker_failures']])
def test_speculative_failure_is_declined_not_unknown(worker):
    if 'ordered planner' in worker['error']:
        event=Event();check_ordered_motion(event);event.set()
        with pytest.raises(MotionReuseDeclined,match='ordered planner') as e:check_ordered_motion(event)
    else:
        check_speculative_budget(lambda:None,180.,lambda:179.999)
        with pytest.raises(MotionReuseDeclined,match='180-second') as e:check_speculative_budget(lambda:None,180.,lambda:180.)
    assert e.value.code=='MOTION_REUSE_DECLINED'


def test_recorded_nominal_family_provably_collides_before_any_ik(actual):
    """Actual .97 failure: every nominal heading and allowed TCP error is blocked."""
    from sn_slicer.normal_clearance import rigid_tool_normal_obstruction
    k,s,a,w,d=actual;seg=F['segment'];point=np.array(seg['point']);normal=np.array(seg['normal']);tangent=np.array(seg['tangent'])
    certificate=rigid_tool_normal_obstruction(k,w,point,normal,s.orientation_tolerance)
    assert certificate and set(certificate['pair'])=={'bed','arm'}
    # Compare the certificate against the complete previous numerical search,
    # not just the last reported colliding candidate. These are fixture tests,
    # not test-specific branches in production.
    solved=k.solve(point,normal,tangent,d['q'],s,a,broad=True,force_numeric=True)
    assert solved
    assert all(not w.check_pose(c.pose,point).clear for c in solved)
    assert rigid_tool_normal_obstruction(k,w,point,normal,180.) is None
    recovered=local_clearance_candidates(k,w,s,a,d['q'],point,normal,tangent,start=np.array(seg['start']))
    assert recovered
    for c in recovered:
        relative=c.pose.frames[k.machine.bed][:3,:3].T@c.pose.up
        assert rigid_tool_normal_obstruction(k,w,point,relative,0.) is None


def test_recorded_sector_pruning_keeps_clearance_directions_in_original_order(actual):
    from sn_slicer.normal_clearance import rigid_tool_normal_obstruction
    from sn_slicer.search_frontier import certified_direction_stream
    from sn_slicer.deposition_routes import TargetRouteSpace
    k,s,a,w,d=actual;seg=F['segment'];point=np.array(seg['point']);space=TargetRouteSpace.at(point,np.array(seg['normal']),np.array(seg['tangent']))
    # Use the actual run's candidate direction count, including free-heading
    # aliases that previously launched an independent IK for every heading.
    frames=[(n,t,False) for n,t in space.samples(s.route_samples,near_spacing=np.deg2rad(s.orientation_tolerance))]
    rolls=[(*space.frame(0.,0.,np.pi*(3-np.sqrt(5))*i),True) for i in range(s.route_samples)]
    stats={};out=list(certified_direction_stream(rolls+frames,k,w,point,s.orientation_tolerance,a,stats))
    assert len(out)==len(rolls+frames)
    assert all(v is None for v in out[:len(rolls)])
    assert any(v is not None for v in out)
    for before,after in zip(rolls+frames,out):
        assert (after is None)==bool(rigid_tool_normal_obstruction(k,w,point,before[0],s.orientation_tolerance))
        if after is not None:assert after is before
    assert stats['certified_direction_proposals_skipped']==sum(v is None for v in out)
