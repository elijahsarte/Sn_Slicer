"""Matched physical search benchmarks, no end-to-end slicing claim."""
import argparse,hashlib,json,statistics,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--repeats',type=int,default=3);a=ap.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    from sn_slicer.config import Machine,Settings
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.collision import CollisionWorld
    from sn_slicer.support import MaterialSupport
    from sn_slicer.deposition_routes import target_candidates,TargetRouteSpace
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.math3d import transform_points
    try:from sn_slicer.normal_clearance import rigid_tool_normal_obstruction
    except ImportError:rigid_tool_normal_obstruction=None
    f=json.loads((a.fixtures/'stress04_failure_v100.json').read_text());seg=f['segment'];qdata=np.load(a.fixtures/'stress04_prefix_v100.npz');d={x:qdata[x] for x in qdata.files};qdata.close()
    machine=Machine.model_validate(f['machine']);settings=Settings.model_validate(f['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_solver_iterations':False})
    point,normal,tangent=[np.array(seg[x]) for x in ('point','normal','tangent')]
    class ExactAABB:
        def __init__(self,c,r,h):
            e=h[:,0,None]*abs(r[:,:,0])+h[:,1,None]*np.sqrt(r[:,:,0]**2+r[:,:,1]**2)+h[:,2,None]*abs(r[:,:,2]);self.lo=c-e;self.hi=c+e
        def intersection(self,box):return iter(np.flatnonzero(np.all((self.lo<=box[3:])&(self.hi>=box[:3]),axis=1)))
    def build():
        counts={'ik_calls':0,'seeds':0,'evaluations':0,'contact_calls':0,'pose_checks':0};k=Kinematics(machine)
        def evaluate(_):counts['evaluations']+=1
        audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kwargs:None,record_solver_evaluation=evaluate)
        orig=k._solve_seed
        def seed(*args,**kwargs):counts['seeds']+=1;return orig(*args,**kwargs)
        k._solve_seed=seed
        origsolve=k.solve
        def solve(*args,**kwargs):counts['ik_calls']+=1;return origsolve(*args,**kwargs)
        k.solve=solve
        w=CollisionWorld(k,settings,audit);w.centers.extend(d['sphere_centers']);w.radii.extend(d['sphere_radii']);w._include_material(d['sphere_centers'],d['sphere_radii']);w._index_pending()
        c,r,h=d['centers'],d['axes'],d['halves'];w.register_material_geometry(SimpleNamespace(_bead_limit=None,bulk_loading=False,index=ExactAABB(c,r,h),geometry_arrays=lambda ids,c=c,r=r,h=h:(c[ids],r[ids],h[ids])))
        original_pose=w.check_pose
        def checked(*args,**kw):counts['pose_checks']+=1;return original_pose(*args,**kw)
        w.check_pose=checked
        sel=d['ids']<21652;c,r,h=c[sel],r[sel],h[sel];mat=MaterialSupport(settings,None,bead_index=ExactAABB(c,r,h));mat.beads=list(zip(c,r,h));mat._bead_limit=len(c)
        contact=mat.contacts
        def contacts(*args,**kw):counts['contact_calls']+=1;return contact(*args,**kw)
        mat.contacts=contacts
        return SimpleNamespace(machine=machine,kinematics=k,world=w,audit=audit,settings=settings,q=d['q'],deposition_support=mat,_layer_thickness=settings.layer_height,plan=SimpleNamespace(stats={})),counts
    def signature(candidates):return [np.round(c.pose.q,8).tolist() for c in candidates]
    results={}
    def bench(name,fn):
        samples=[];signature0=None;counts0=None
        for _ in range(a.repeats):
            pl,counts=build();start=time.perf_counter();out=fn(pl);elapsed=time.perf_counter()-start
            sig=hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest();samples.append(elapsed)
            if signature0 is not None and (signature0!=sig or counts0!=counts):raise RuntimeError('Unstable witness '+name)
            signature0=sig;counts0=counts.copy()
        results[name]={'median_s':statistics.median(samples),'samples_s':samples,'counts':counts0,'witness':signature0,'outputs':len(out),'planner_stats':pl.plan.stats}
        print(name,results[name],flush=True)
    def nominal(pl):
        # Same certified precondition as Planner._candidates. Test-only
        # harness excludes import/geometry initialization and native Rtree.
        if rigid_tool_normal_obstruction is not None and rigid_tool_normal_obstruction(pl.kinematics,pl.world,point,normal,settings.orientation_tolerance):return []
        return signature([c for c in pl.kinematics.solve(point,normal,tangent,pl.q,settings,pl.audit,broad=True,force_numeric=True) if pl.world.check_pose(c.pose,point).clear])
    bench('Recorded failed-edge nominal family, machine/material endpoint checks',nominal)
    def targets(pl):return signature([c for group,_ in target_candidates(pl,point,normal,tangent,False,deposition=True) for c in group])
    bench('Recorded failed-edge full contact-guided direction and heading family',targets)
    def route_arrival(pl):return signature([c for group,_ in target_candidates(pl,point,normal,tangent,False,deposition=False) for c in group])
    bench('Recorded failed-edge arrival-direction and heading family',route_arrival)
    def positive_control(pl):
        # Above the recorded model, with the same eight-axis machine and
        # material. Restrict sample count only for this separate positive control.
        pl.settings=pl.settings.model_copy(update={'route_samples':24})
        return signature([c for group,_ in target_candidates(pl,np.array([0.,0.,80.]),np.array([0.,0.,1.]),np.array([1.,0.,0.]),False,deposition=False) for c in group])
    bench('Reachable arrival-family positive control (24 samples)',positive_control)
    def probe(pl):
        # Construct a reachable neighbouring exact upright target from the
        # recorded machine home posture. Compare complete family generation
        # to finding the first ideal, checked candidate; fallback untouched.
        k=pl.kinematics;cur=k.home.copy();p=k.forward(cur);bed=p.frames[machine.bed];goal=transform_points(np.linalg.inv(bed),p.tip)+[1.,0.,0.];n=bed[:3,:3].T@p.up;t=bed[:3,:3].T@p.frames[machine.tool][:3,:3]@k.tool_tangent
        from sn_slicer.search_frontier import exact_nominal_lower_bound
        if hasattr(k,'prioritized_numeric_probes'):
            branch=cur.copy();branch[0]+=1.
            gen=k.prioritized_numeric_probes(goal,n,t,cur,settings,pl.audit,False,branch)
            c=next(gen,None);gen.close()
            return [] if c is None else [dict(cost=list(c.score[:3]),error=round(c.position_error,8),normal=round(c.orientation_error,8))]
        cs=k.solve(goal,n,t,cur,settings,pl.audit,broad=True,force_numeric=True)
        c=next((c for c in cs if exact_nominal_lower_bound(c)),None)
        return [] if c is None else [dict(cost=list(c.score[:3]),error=round(c.position_error,8),normal=round(c.orientation_error,8))]
    bench('Reachable neighbouring upright branch (geometric lower-bound proposals only)',probe)
    a.output.write_text(json.dumps({'revision':ALGORITHM_REVISION,'results':results},indent=2))

if __name__=='__main__':main()
