"""Matched non-profiled subsystem kernels; JSON witnesses and median timings.

Run once with --source pointing to each version. The collision and kinematics
workloads use the same recorded machine and reconstructed material prefix.
The support fixture's exact AABB adapter is explicitly not a native R-tree test.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics,sys,tempfile,time,platform
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fixtures',type=Path,required=True);args=parser.parse_args();sys.path.insert(0,str(args.source.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import Audit,json_value
    from sn_slicer.config import Machine,Settings
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.collision import CollisionWorld
    from sn_slicer.instruction_blocks import records
    from sn_slicer.field import MappedPath,compact_mapped_roundoff
    from sn_slicer.geometry import geometry_mesh,section
    from sn_slicer.routing import find_route
    from sn_slicer.local_motion import field_requires_turn
    from sn_slicer.proximity import surface_contacts
    from sn_slicer.performance import Performance
    f=json.loads((args.fixtures/'stress04_failure_v100.json').read_text());z=np.load(args.fixtures/'stress04_prefix_v100.npz');k=Kinematics(Machine.model_validate(f['machine']));s=Settings.model_validate(f['settings']);audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kw:None);rng=np.random.default_rng(100)
    q=z['q'];point=np.array(f['segment']['point']);normal=np.array(f['segment']['normal']);tangent=np.array(f['segment']['tangent']);span=k.maximum-k.minimum
    sample=np.clip(q+rng.normal(0,.01,(320,len(q)))*span,k.minimum,k.maximum)
    world=CollisionWorld(k,s,audit);world.centers.extend(z['sphere_centers']);world.radii.extend(z['sphere_radii']);world._include_material(z['sphere_centers'],z['sphere_radii']);world._index_pending()
    c,r,h=z['centers'],z['axes'],z['halves'];extent=h[:,0,None]*abs(r[:,:,0])+h[:,1,None]*np.sqrt(r[:,:,0]**2+r[:,:,1]**2)+h[:,2,None]*abs(r[:,:,2]);lo=c-extent;hi=c+extent
    class Index:
        def intersection(self,box):return iter(np.flatnonzero(np.all((lo<=box[3:])&(hi>=box[:3]),axis=1)))
    world.register_material_geometry(SimpleNamespace(_bead_limit=None,bulk_loading=False,index=Index(),geometry_arrays=lambda ids:(c[ids],r[ids],h[ids])))
    empty=CollisionWorld(k,s,audit);poses=[k.forward(v) for v in sample]
    def signature(value):
        # Quantize floating witnesses only to 10 decimals; separate existing
        # v99 full NPZ comparisons independently check numerical equivalence.
        if isinstance(value,np.ndarray):
            value=np.round(value,10) if value.dtype.kind=='f' else value
            if value.dtype.kind=='f':value[value==0]=0.
            return hashlib.sha256(value.tobytes()).hexdigest()
        return hashlib.sha256(json.dumps(json_value(value),sort_keys=True,allow_nan=False).encode()).hexdigest()
    results={};unavailable={}
    def bench(name,group,count,fn):
        try:
            reference=signature(fn());times=[]
            for _ in range(5):
                t=time.perf_counter();v=fn();times.append(time.perf_counter()-t)
                if signature(v)!=reference:raise RuntimeError('unstable witness')
            results[name]={'group':group,'quantity':count,'samples_s':times,'median_s':statistics.median(times),'witness':reference};print(name,results[name]['median_s'],flush=True)
        except Exception as e:unavailable[name]=type(e).__name__+': '+str(e);print(name,unavailable[name],flush=True)
    def jac():
        k.generic_ik._cached_derivative.cache_clear();return np.asarray([k.generic_ik.calculate(v,point,normal,tangent,q,rotary=True)[1] for v in sample])
    bench('Recorded-machine Jacobians','kinematics',len(sample),jac)
    bench('Recorded-machine empty collision','collision',len(poses)*20,lambda:[(x.clear,x.pair) for _ in range(20) for p in poses for x in [empty.check_pose(p,point)]])
    bench('Recorded-prefix material collision','collision',len(poses),lambda:[(x.clear,x.pair) for p in poses for x in [world.check_pose(p,point)]])
    with tempfile.TemporaryDirectory() as d:
        a=Audit(Settings(record_state=False,record_replay=False,log_steps=False),d)
        residual,jacobian,geo=k.generic_ik.calculate(q,point,normal,tangent,q,rotary=True)
        payload={**geo,'q':q,'residual':residual,'target_world':geo['target_world'],'point_part':point,'normal_part':normal,'tangent_part':tangent,'current_q':q,'axis_names':k._axis_names,'axis_limits':k._axis_limits,'weighted_position_residual':residual[:3],'weighted_normal_residual':residual[3:6],'weighted_tangent_residual':residual[6:9],'weighted_joint_regularizer':residual[9:],'seed_index':2,'iteration':3,'rotary':True,'sum_of_squared_residuals':float(residual@residual)}
        def ring():
            for _ in range(10000):a.record_solver_evaluation(payload)
            return json_value(list(a._recent_solver))
        bench('Solver history capture','logging',10000,ring)
        def audit_events():
            for i in range(3000):a.emit('deposition_endpoint_rejected','Rejected colliding endpoint',level='DEBUG',data={'point':point,'q':q,'reason':'example','pair':['bed','arm']})
            return a.last['data']
        bench('Audit event serialization','logging',3000,audit_events);a.close()
    path=np.column_stack((np.linspace(0,100,2000),np.zeros(2000),np.ones(2000)));path[1::2]=path[::2]+np.array([1e-9,0,0]);n=np.broadcast_to([0.,0.,1.],path.shape).copy();mapped=MappedPath(path,n,np.ones(len(path)),path,np.ones(len(path)))
    bench('Field roundoff compaction','field',len(path),lambda:compact_mapped_roundoff(mapped,.4,audit).points)
    bench('Field normal mode checks','deposition',2000,lambda:[field_requires_turn(n[:16],3.) for _ in range(2000)])
    bed=geometry_mesh(next(x for x in k.machine.components if x.name==k.machine.bed).geometry)
    bench('Mesh section contours','geometry',80,lambda:[section(bed,float(v)).area for v in np.linspace(-7.9,-.1,80)])
    block={'template':[f['last_instruction']]*100,'copies':100,'height':.4,'first_copy':0,'layer_step':1}
    bench('Instruction-block expansion','shortcut',10000,lambda:list(records(block)))
    # Real sweep predicate; the route starts from a clear pose and visits a
    # small local joint change. Route search is not an end-to-end slice.
    goal=q.copy();goal[0]+=.1
    bench('Arrival graph/sweeps','arrival',20,lambda:[find_route(k,empty,q,goal,None,30,audit) for _ in range(20)])
    # Scope the support benchmark to the unchanged pure slab kernel, not native
    # spatial-index overhead; allow prior versions with eager R-tree import.
    try:
        import rtree
    except ImportError:
        import types
        stub=types.ModuleType('rtree');stub.index=SimpleNamespace();sys.modules['rtree']=stub
    from sn_slicer.support import _slab_lateral_distances
    ids=np.argsort(np.linalg.norm(c-point,axis=1))[:256]
    bench('Support capsule/slab distances','support',len(ids),lambda:_slab_lateral_distances(c[ids],r[ids],h[ids],point,normal,.03,True))
    # Profile aggregation of independent completed workers; no claims about
    # process-pool speed or CPU parallelism from this bookkeeping kernel.
    def aggregate():
        p=Performance('.',write_files=False)
        for i in range(20000):p._add(p.worker_numeric,'kinematics.numeric_seed',1000+i,500+i)
        return p.worker_numeric
    bench('Worker statistics aggregation','parallel',20000,aggregate)
    args.output.write_text(json.dumps({'revision':ALGORITHM_REVISION,'platform':platform.platform(),'results':results,'unavailable':unavailable},indent=2))

if __name__=='__main__':main()
