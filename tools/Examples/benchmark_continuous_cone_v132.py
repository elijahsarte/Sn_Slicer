"""Recorded horn: compare legacy enclosing staircase with exact cone math.
All geometry comes from the existing actual failure fixture. The broad phase
is an exhaustive AABB filter here, not a native R-tree performance estimate.
"""
from pathlib import Path
import gzip,json,time,statistics
import numpy as np
from sn_slicer.config import Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points
from sn_slicer.collision import cone_distance,cone_contact_cut,_within_bounds,_shape_collisions
from sn_slicer.support import bead_extent

FIX=Path(__file__).resolve().parents[2]/'tests'/'Examples'/'fixtures'

def recorded():
    w=json.load(gzip.open(FIX/'stress15_06_deadend_v129.json.gz','rt'))
    x=np.load(FIX/'stress15_06_deadend_v129.npz')
    machine=Machine.model_validate(w['manifest']['machine']);kin=Kinematics(machine)
    g=kin.components[machine.tool].geometry
    bounds=np.asarray(g.offset)+np.array([[-g.radius,-g.radius,-g.height],[g.radius,g.radius,0.]])
    return w,x,machine,kin,g,bounds


def staircase(points,g,threshold):
    # Exact v131 sparse predicate, copied for a historical comparator only.
    local=points-np.asarray(g.offset);z=local[:,2]+g.height
    planes=np.linspace(0.,g.height,25);r=g.radius*planes[1:]/g.height;mid=(planes[:-1]+planes[1:])/2;half=np.diff(planes)/2
    axial=np.abs(z[:,None]-mid)-half
    radial=np.linalg.norm(local[:,:2],axis=1)
    eligible=axial<threshold[:,None]
    if np.count_nonzero(eligible)*3<=eligible.size:
        rows,cols=np.nonzero(eligible);hits=np.zeros(len(points),dtype=bool)
        rd=radial[rows]-r[cols];ad=axial[rows,cols]
        d=np.hypot(np.maximum(rd,0),np.maximum(ad,0))+np.minimum(np.maximum(rd,ad),0)
        hits[rows[d<threshold[rows]]]=True;return hits
    rd=radial[:,None]-r
    return np.min(np.hypot(np.maximum(rd,0),np.maximum(axial,0))+np.minimum(np.maximum(rd,axial),0),axis=1)<threshold


def run(benchmark=True):
    w,x,machine,kin,g,bounds=recorded();a,r=x['centers'],x['radii'];c,axes,h=x['bead_centers'],x['bead_axes'],x['bead_halves'];e=bead_extent(axes,h)
    result=[];work=[]
    for event in w['instructions'][-2:]:
        ins=event['data']['instruction'];pose=kin.forward(np.asarray(ins['joints']));part=np.linalg.inv(pose.frames[machine.bed])@pose.frames[machine.tool];inv=np.linalg.inv(part)
        local=transform_points(inv,a);ok=_within_bounds(local,bounds,r+machine.clearance);p=local[ok];rr=r[ok];threshold=rr+machine.clearance
        contact=transform_points(inv,ins['point']);cut=cone_contact_cut(machine,g,contact)
        old=staircase(p,g,threshold);new=_shape_collisions(p,g,bounds,threshold);assert not np.any(new&~old)
        exempt=(np.linalg.norm(p-contact,axis=1)<=machine.contact_allowance+rr)&(p[:,2]-machine.tcp[2]<machine.contact_allowance)
        strict_body=cone_distance(p,g,tip_cut=cut)<threshold
        strict_solid=cone_distance(p,g)<rr
        center=transform_points(part,bounds.mean(axis=0));extent=abs(part[:3,:3])@((bounds[1]-bounds[0])/2)+machine.clearance
        ids=np.flatnonzero(np.all((c+e>=center-extent)&(c-e<=center+extent),axis=1));bc=c[ids];ba=axes[ids];bh=h[ids]
        # Witness points on real modeled capsules. Each point actually lies
        # in its bead. Witness counts are lower bounds, not an exact closest
        # pair solver or a claim about real printed surface imperfections.
        probes=[bc]
        for end in (-1,1):
            for angle in np.arange(8)*np.pi/4:
                for side in (-1,0,1):
                    probes.append(bc+ba[:,:,0]*(end*bh[:,0]+np.cos(angle)*bh[:,1])[:,None]+ba[:,:,1]*(np.sin(angle)*bh[:,1])[:,None]+ba[:,:,2]*(side*bh[:,2])[:,None])
        penetration=np.zeros(len(ids),bool);body_violation=penetration.copy();body_penetration=penetration.copy();minimum=float('inf')
        for probe in probes:
            pl=transform_points(inv,probe);d=cone_distance(pl,g);b=cone_distance(pl,g,tip_cut=cut)
            penetration|=d<-1e-8;body_violation|=b<machine.clearance-1e-8;body_penetration|=b<-1e-8
            minimum=min(minimum,float(b.min()))
        result.append(dict(instruction=event['data']['index'],candidate_spheres=int(len(p)),old_hits=int(old.sum()),exact_hits=int(new.sum()),removed_staircase_hits=int((old&~new).sum()),old_nonexempt=int((old&~exempt).sum()),exact_nonexempt=int((new&~exempt).sum()),strict_proxy_body_hits=int(strict_body.sum()),strict_proxy_penetrations=int(strict_solid.sum()),tip_cut_mm=cut,bead_candidates=len(ids),modeled_beads_with_sampled_penetration=int(penetration.sum()),modeled_beads_with_sampled_body_clearance_violation=int(body_violation.sum()),modeled_beads_with_sampled_protected_body_penetration=int(body_penetration.sum()),minimum_sampled_body_signed_distance_mm=minimum));work.append((p,threshold))
    if not benchmark:return {'poses':result}
    # Interleaved repeated workloads, identical input arrays.
    times={k:[] for k in ('staircase','continuous')}
    for i in range(11):
        for label in (('staircase','continuous') if i%2==0 else ('continuous','staircase')):
            start=time.perf_counter()
            for _ in range(100):
                for p,t in work:
                    if label=='staircase':staircase(p,g,t)
                    else:_shape_collisions(p,g,bounds,t)
            times[label].append((time.perf_counter()-start)*1000/100)
    return {'poses':result,'two_pose_narrow_phase_ms':{k:statistics.median(v) for k,v in times.items()},'samples_ms':times}

if __name__=='__main__':print(json.dumps(run(),indent=2))
