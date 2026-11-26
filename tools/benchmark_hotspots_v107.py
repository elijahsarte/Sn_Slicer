"""Matched hotspot comparisons using recorded machine and material; no full-run claims."""
import argparse,sys,time,statistics,json,tempfile,hashlib,zipfile,inspect
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('fixtures');p.add_argument('replay');p.add_argument('output');a=p.parse_args();sys.path.insert(0,a.source)
    from sn_slicer.config import Machine,Settings
    from sn_slicer.kinematics import Kinematics,DeferredPose
    from sn_slicer.collision import CollisionWorld
    from sn_slicer.audit import Audit,json_value
    from sn_slicer.performance import Performance,_active
    from sn_slicer.snapshot import StateReader
    from sn_slicer.support import MaterialSupport,bead_extent
    from types import SimpleNamespace
    f=json.loads((Path(a.fixtures)/'stress04_arrival_v106.json').read_text());m=Machine.model_validate(f['machine']);s=Settings.model_validate(f['settings']);q=np.asarray(f['last']['instruction']['joints']);pt=np.asarray(f['failure']['details']['point']);normal=np.asarray(f['failure']['details']['normal']);t=np.cross(normal,[1.,0.,0.]);t/=np.linalg.norm(t)
    dummy=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    out={}
    def measure(name,fn,n):
        rows=[]
        for i in range(3):
            perf=Performance('.',write_files=False);token=_active.set(perf);start=time.perf_counter()
            try:witness,extra=fn();elapsed=time.perf_counter()-start
            finally:_active.reset(token)
            rows.append(dict(seconds=elapsed,witness=witness,extra=extra,operations=perf._rows(perf.operations,int(elapsed*1e9))))
        assert len(set(r['witness'] for r in rows))==1
        out[name]={'units':n,'median_s':statistics.median(r['seconds'] for r in rows),'samples':rows}
        print(name,out[name]['median_s'],rows[-1]['extra'],flush=True);Path(a.output).write_text(json.dumps(out,indent=2))
    def digest(v):return hashlib.sha256(json.dumps(json_value(v),sort_keys=True,separators=(',',':')).encode()).hexdigest()
    k=Kinematics(m);g=k.generic_ik;qs=[q+np.array([0.,0.,0.,0.,0.,0.,i*.01,0.]) for i in range(400)]
    def jac():
        fixed=g.endpoint_vectors(pt,normal,t,False) if hasattr(g,'endpoint_vectors') else None
        result=[g.calculate(x,pt,normal,t,q,False,False,**({'endpoint_vectors':fixed} if fixed is not None else {}))[:2] for x in qs]
        return digest(result),{'residuals':len(result)}
    measure('Prepared Jacobian residual',jac,len(qs))
    def headings():
        k=Kinematics(m);pose=k.forward(q);bed=pose.frames[m.bed];p=bed[:3,:3].T@(pose.tip-bed[:3,3]);n=bed[:3,:3].T@pose.up
        tangent=np.cross(n,[1.,0.,0.]);tangent/=np.linalg.norm(tangent);other=np.cross(n,tangent);angles=[0.,.6,1.2,1.8];settings=s.model_copy(update={'ik_seeds':4,'ik_evaluations':20});calls=[];original=k._solve_seed
        def record(*args,**kwargs):calls.append(args[0]);return original(*args,**kwargs)
        k._solve_seed=record;result=[]
        for ang in angles:result.append([(v.pose.q,v.score) for v in k.solve(p,n,tangent*np.cos(ang)+other*np.sin(ang),q,settings,dummy,broad=True,force_numeric=True)])
        return digest(result),{'seed_calls':len(calls),'searches':len(angles)}
    measure('Free-heading seed families',headings,4)
    class ExactIndex:
        def __init__(self,c,axes,h):ext=bead_extent(axes,h);self.lo=c-ext;self.hi=c+ext
        def intersection(self,box):return iter(np.flatnonzero(np.all((self.lo<=box[3:])&(self.hi>=box[:3]),axis=1)))
    w=CollisionWorld(k,s,dummy)
    with np.load(Path(a.fixtures)/'stress04_arrival_prefix_v106.npz') as z:sp,r,c,axes,h=(z[n] for n in ('sphere_centers','sphere_radii','centers','axes','halves'))
    w.centers.extend(sp);w.radii.extend(r);w._include_material(sp,r);w._index_pending();material=MaterialSupport(s,None,bead_index=ExactIndex(c,axes,h));material.beads.extend(zip(c,axes,h));w.register_material_geometry(material)
    poses=[]
    for i in range(100):
        j=q.copy();j[0]+=(i-50)*.05;j[-1]+=(i%11)*.2;pose=k.forward(j);poses.append(DeferredPose(k,j,pose.tip,pose.up))
    def collision():
        r=[w.check_pose(p,pt) for p in poses];return digest([(x.clear,x.pair,x.reason) for x in r]),{'pose_checks':len(r),'clear':sum(x.clear for x in r)}
    measure('Recorded-material pose checks',collision,len(poses))
    with zipfile.ZipFile(a.replay) as z,z.open('events.jsonl') as f:
        rows=[]
        for l in f:
            e=json.loads(l)
            if e['stage'] in ('instruction','collision','classify','resume_edge_checkpoint'):
                rows.append(e)
                if len(rows)>=4000:break
    def logging():
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Settings(record_state=True,record_replay=True),tmp,background=True);start=time.perf_counter()
            for i,e in enumerate(rows):
                a.emit(e['stage'],e['message'],level=e['level'],data=e.get('data'),math=e.get('math'),visual=e.get('visual'))
                if i%4==3:a.state_log.publish()
            producer=time.perf_counter()-start;a.close();total=time.perf_counter()-start
            r=StateReader(a.state_path)
            try:
                assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
                decoded=[]
                for seq, in r.db.execute('select sequence from events where sequence>1 order by sequence'):
                    e=r.event(seq);decoded.append({k:v for k,v in e.items() if k not in ('utc','elapsed','run_id')})
            finally:r.close()
            stats=a.state_log.logging_statistics();return digest(decoded),{'producer_s':producer,'total_s':total,'backpressure_wait_s':stats['backpressure_wait_s'],'backpressure_count':stats['backpressure_count'],'events':len(decoded),'stats':stats}
    measure('Recorded journal small-batch replay',logging,len(rows))
    # Warm the real spawn workers outside the timed region, then run full seeds
    # with identical target, order and solver budgets. No speculative shortcuts.
    from sn_slicer.parallel_ik import SeedPool
    k=Kinematics(m);pool=SeedPool(m,2);[x.result(timeout=30) for x in pool._warmup]
    settings=s.model_copy(update={'ik_evaluations':40,'record_state':False,'log_solver_iterations':False,'performance_profiling':True});target=(pt,normal,t,q,True,False,False);seeds=list(enumerate(k.seed_states(q,4)));indices=k.generic_ik.active_indices(False)
    def parallel():
        with tempfile.TemporaryDirectory() as tmp:
            audit=Audit(settings,tmp);audit.performance=Performance('.',write_files=False);start=time.perf_counter()
            try:
                kwargs={'owner_solve':k._solve_seed} if 'owner_solve' in inspect.signature(pool.solve).parameters else {}
                solved=pool.solve(seeds,indices,target,settings,audit,max_inflight=2,**kwargs);elapsed=time.perf_counter()-start
                assert solved is not None
                return digest([None if v is None else (v.pose.q,v.score) for v in solved]),{'solve_s':elapsed,'worker_seeds':len(seeds)-int(bool(kwargs)),'owner_seeds':int(bool(kwargs))}
            finally:audit.close()
    try:measure('Parallel numerical seed family',parallel,len(seeds))
    finally:pool.close()
if __name__=='__main__':main()
