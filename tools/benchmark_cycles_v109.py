"""Matched workloads with output witnesses; PYTHONPATH selects source revision."""
import sys,time,json,hashlib,statistics
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld,CollisionResult
# Geometry creation is outside these workloads. If unavailable, make
# accidental native Boolean calls fail explicitly rather than fake geometry.
import importlib.util,types
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**k):raise RuntimeError('Native Boolean engine unavailable')
    m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer.planner import Planner
from sn_slicer.material_collision import _batch_separated
from sn_slicer.support import MaterialSupport
F=Path(__file__).resolve().parents[1]/'tests/Examples/fixtures/stress04_failure_v100.json'
A=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
def workload(n):
    k=Kinematics(Machine.model_validate(json.loads(F.read_text())['machine']));s=Settings(record_state=False,record_replay=False);w=CollisionWorld(k,s,A);rng=np.random.default_rng(91);q=k.home.copy()
    if n==1:
        rows=[]
        def check(p,c):rows.append((p.q.tolist(),None if c is None else np.asarray(c).tolist()));return CollisionResult(True)
        w._check_swept_pose=check;end=q.copy();end[0]+=1.1;end[-1]+=3.1;contact=np.array([[1.,2.,3.],[3.,5.,7.]])
        def run():
            rows.clear()
            for _ in range(150):w.sweep(q,end,contact)
            return rows
    elif n==2:
        pts=rng.normal(size=(50000,3))*20;rr=rng.uniform(.1,.4,len(pts));w.centers.extend(pts);w.radii.extend(rr);w._include_material(pts,rr);w._index_pending();centers=rng.normal(size=(150,3))*12
        def run():return [(p.tolist(),r.tolist()) for c in centers for p,r in [w._component_nearby(c,np.eye(3),np.array([1.,1.,8.]))]]
    elif n==3:
        comp=next(c for c in w.components if c.name==k.machine.tool);matrix=np.eye(4);bounds=w.bounds[comp.name];middle=bounds.mean(axis=0);centers=rng.normal(size=(256,3))*3+middle;axes=np.broadcast_to(np.eye(3),(256,3,3));half=np.full((256,3),.2);mat=SimpleNamespace(geometry_arrays=lambda ids:(centers[ids],axes[ids],half[ids]));ids=list(range(256))
        def run():return [_batch_separated(comp,matrix,bounds,middle,.05,mat,ids) for _ in range(300)]
    elif n==4:
        qs=np.tile(q,(512,1));qs[:,0]+=np.linspace(-10,10,len(qs));qs[:,1]+=np.linspace(-5,8,len(qs));qs[:,-1]+=15
        def run():
            for _ in range(100):p,u=k.part_poses(qs)
            return (np.round(p,10).tolist(),np.round(u,10).tolist())
    elif n==5:
        states=[(k.minimum+k.maximum)/2+rng.uniform(-.01,.01,len(q)) for _ in range(128)]
        def run():
            out=[]
            for _ in range(15):
                for x in states:k.check_limits(x);out.append([v.tolist() for v in k.seed_states(x,12)])
            return out
    elif n==6:
        p=SimpleNamespace(q=q,current_point=np.array([0.,0.,0.]),kinematics=k,settings=s,support=SimpleNamespace(spacing=.2),audit=A);p._motion_sample_count=lambda *args:Planner._motion_sample_count(p,*args);end=q.copy();end[0]+=1.1;end[-1]+=3.1
        def run():
            for _ in range(400):a,b=Planner._motion_trace(p,end,np.array([1.,0.,0.]))
            return (np.round(a,10).tolist(),np.round(b,10).tolist())
    elif n==7:
        class Index:
            def insert(self,*args):pass
        pts=np.c_[np.arange(5)*.1,np.zeros(5),np.ones(5)];norm=np.tile([0.,0.,1.],(5,1));w.record_deposits=False
        def run():
            w.centers.clear();w.radii.clear();w._deposit_index=0;w.material_bounds=None;w.maximum_bead_radius=0.;mat=MaterialSupport(s,None,bead_index=Index());p=SimpleNamespace(world=w,support=mat);w.register_material_geometry(mat)
            for _ in range(300):Planner._deposit_trace(p,pts,norm,.2,.4,True)
            return (np.round(w.centers,12).tolist(),np.round(w.radii,12).tolist(),len(mat.beads),w._deposit_index)
    return run
if __name__=='__main__':
    n=int(sys.argv[1]);run=workload(n);digest=lambda x:hashlib.sha256(repr(x).encode()).hexdigest();expected=digest(run());times=[]
    for _ in range(3):
        t=time.perf_counter();result=run();times.append(time.perf_counter()-t);assert digest(result)==expected
    print(json.dumps({'cycle':n,'median_s':statistics.median(times),'samples_s':times,'digest':expected}))
