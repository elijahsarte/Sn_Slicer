"""Recorded .105 arrival at chunk-003/layer-5/contour-36; actual prepared wall."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.audit import PlanningError
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.math3d import transform_points
from sn_slicer.path_arrival import plan_with_arrival_recovery, held_arrival_candidate

F=json.loads((Path(__file__).parent/'fixtures/stress04_arrival_v106.json').read_text())

def inputs():
    a={k:np.asarray(v) for k,v in F['arrays'].items()};m=F['meta']
    return (PathSegment(a['source'],m['layer'],m['role'],m['height'],thickness=m['thickness'],widths=a['widths']),
            MappedPath(a['points'],a['normals'],a['scales'],a['mapped_source'],a['thickness_scales']))

@pytest.mark.parametrize('commit',[False,True])
def test_recorded_direction_failure_tries_other_endpoint_only_before_commit(commit):
    path,mapped=inputs();failure=F['failure'];frame=np.array(failure['context']['chunk_frame']);calls=[]
    original=PlanningError(failure['code'],failure['error'],**failure['details'])
    plan=SimpleNamespace(instructions=[])
    def attempt(chunk,p,m,area,index,*,arrival_limit=None):
        calls.append((p,m))
        if len(calls)==1:
            np.testing.assert_allclose(transform_points(frame,m.points[0]),failure['details']['point'],atol=1e-12)
            if commit:plan.instructions.append(object())
            raise original
        np.testing.assert_array_equal(m.points,mapped.points[::-1]);np.testing.assert_array_equal(p.widths,path.widths[::-1]);return True
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    planner=SimpleNamespace(plan=plan,settings=Settings.model_validate(F['settings']),audit=audit,_plan_path_impl=attempt)
    if commit:
        with pytest.raises(PlanningError) as err:plan_with_arrival_recovery(planner,None,path,mapped,1.,36)
        assert err.value is original and len(calls)==1
    else:
        assert plan_with_arrival_recovery(planner,None,path,mapped,1.,36)
        assert len(calls)==2


def test_recorded_last_accepted_posture_gives_machine_clear_arrival():
    """Machine-only witness; replay material and full deposition are separate gates."""
    kin=Kinematics(Machine.model_validate(F['machine']));settings=Settings.model_validate(F['settings'])
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    world=CollisionWorld(kin,settings,audit)
    previous=F['last']['instruction'];q=np.asarray(previous['joints']);p=np.asarray(F['failure']['details']['point']);n=np.asarray(F['failure']['details']['normal'])
    pose=kin.forward(q);bed=pose.frames[kin.machine.bed][:3,:3]
    t=bed.T@pose.frames[kin.machine.tool][:3,:3]@kin.tool_tangent
    assert kin.generic_ik.affine_continuation(p,n,t,q,settings) is None
    candidate=held_arrival_candidate(kin,p,n,q,settings)
    assert candidate is not None and candidate.degraded and candidate.orientation_error>settings.orientation_tolerance
    assert candidate.position_error<=settings.position_tolerance
    np.testing.assert_array_equal(candidate.pose.q[kin.rotary],q[kin.rotary])
    assert world.check_pose(candidate.pose,p).clear
    assert world.sweep(q,candidate.pose.q,np.array([previous['point'],p]),travel=True).clear

@pytest.mark.parametrize('other_endpoint',[False,True])
def test_recorded_prefix_allows_held_arrival_with_actual_material(other_endpoint):
    from sn_slicer.support import bead_extent,MaterialSupport
    # All 21,357 indexed commands and all 12,291 recorded extrusion dimensions
    # recovered from partial.snreplay. FK reconstruction uses the production
    # sample-count and occupancy rules; only the native R-tree is substituted.
    class ExhaustiveIndex:
        def __init__(self,c,axes,h):
            ext=bead_extent(axes,h);self.lo=c-ext;self.hi=c+ext
        def intersection(self,box):
            return iter(np.flatnonzero(np.all((self.lo<=box[3:])&(self.hi>=box[:3]),axis=1)))
    kin=Kinematics(Machine.model_validate(F['machine']));settings=Settings.model_validate(F['settings'])
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    world=CollisionWorld(kin,settings,audit)
    with np.load(Path(__file__).parent/'fixtures/stress04_arrival_prefix_v106.npz') as a:
        spheres,radii,c,axes,h=(a[n] for n in ('sphere_centers','sphere_radii','centers','axes','halves'))
    assert len(spheres)==133447 and len(c)==17519
    world.centers.extend(spheres);world.radii.extend(radii);world._include_material(spheres,radii);world._index_pending()
    material=MaterialSupport(settings,None,bead_index=ExhaustiveIndex(c,axes,h));material.beads.extend(zip(c,axes,h));world.register_material_geometry(material)
    frame=np.asarray(F['failure']['context']['chunk_frame']);path,mapped=inputs();i=-1 if other_endpoint else 0
    point=transform_points(frame,mapped.points[i]);normal=frame[:3,:3]@mapped.normals[i]
    previous=F['last']['instruction'];q=np.asarray(previous['joints']);contact=np.array([previous['point'],point]);candidate=held_arrival_candidate(kin,point,normal,q,settings)
    assert candidate is not None
    assert world.check_pose(candidate.pose,world.travel_contact(candidate.pose,contact)).clear
    assert world.sweep(q,candidate.pose.q,contact,travel=True).clear
