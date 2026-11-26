"""Matched search/seek benchmarks. No end-to-end Stress04 run is claimed."""
import argparse,hashlib,json,statistics,sys,time,tempfile
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from itertools import islice
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--fixtures',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.source.resolve()))
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.config import Machine,Settings,default_machine
    from sn_slicer.instruction_blocks import records
    from sn_slicer.snapshot import StateLog,StateReader
    from sn_slicer.quality import candidate_quality
    f=json.loads((a.fixtures/'stress04_failure_v100.json').read_text());d=np.load(a.fixtures/'stress04_prefix_v100.npz');machine=Machine.model_validate(f['machine']);settings=Settings.model_validate(f['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_solver_iterations':False})
    point=np.array(f['segment']['point']);normal=np.array(f['segment']['normal']);tangent=np.array(f['segment']['tangent']);q=d['q']
    results={}
    def bench(name,quantity,fn):
        samples=[];witness=None;counts=None
        for _ in range(3):
            t=time.perf_counter();value,counts=fn();samples.append(time.perf_counter()-t)
            sig=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
            if witness is not None and sig!=witness:raise RuntimeError('unstable output '+name)
            witness=sig
        results[name]={'quantity':quantity,'median_s':statistics.median(samples),'samples_s':samples,'counts':counts,'witness':witness}
        print(name,results[name],flush=True)
    def solve(m,target,current,settings,duplicate=False):
        kin=Kinematics(m);counts={'seeds':0,'evaluations':0};original=kin._solve_seed
        def seed(*args,**kwargs):counts['seeds']+=1;return original(*args,**kwargs)
        kin._solve_seed=seed
        def evaluate(_):counts['evaluations']+=1
        audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kw:None,record_solver_evaluation=evaluate)
        if duplicate:kin.seed_states=lambda q,n:[q.copy() for _ in range(n)]
        ans=kin.solve(*target,current,settings,audit,rotary=False,broad=True,force_numeric=True)
        return [np.round(c.pose.q,9).tolist() for c in ans],counts
    bench('Recorded Stress04 failed-edge nominal numerical family',1,lambda:solve(machine,(point,normal,tangent),q,settings))
    bench('Duplicate multistart stress workload (recorded machine)',1,lambda:solve(machine,(point,normal,tangent),q,settings,True))
    small=default_machine()
    for axis in small.axes[3:]:axis.minimum=-1.;axis.maximum=1.
    small_q=Kinematics(small).home
    bench('Certified impossible orientation sector',1,lambda:solve(small,(np.array([0.,0.,.5]),np.array([0.,0.,-1.]),np.array([1.,0.,0.])),small_q,settings))
    def frontier():
        from sn_slicer.math3d import transform_points
        kin=Kinematics(machine);cur=kin.home.copy();pose=kin.forward(cur);bed=pose.frames[machine.bed];p=transform_points(np.linalg.inv(bed),pose.tip);n=bed[:3,:3].T@pose.up;t=bed[:3,:3].T@pose.frames[machine.tool][:3,:3]@kin.tool_tangent
        counts={'seeds_generated':0};audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kwargs:None,optional_search_deadline=lambda _:nullcontext())
        def proposals():
            for c in kin.affine_seed_candidates(p,n,t,cur,settings,audit,False):
                counts['seeds_generated']+=1;yield c
        try:from sn_slicer.search_frontier import prioritized_affine_frontier
        except ImportError:prioritized_affine_frontier=None
        if ALGORITHM_REVISION.endswith('.103') or prioritized_affine_frontier is None:
            choices=sorted(proposals(),key=candidate_quality);c=choices[0] if choices else None
        else:c=next(prioritized_affine_frontier(proposals(),audit),None)
        return None if c is None else np.round(c.pose.q,9).tolist(),counts
    bench('First usable affine proposal (recorded machine, home pose)',1,frontier)
    block={'template':[f['last_instruction']]*50,'copies':1000,'height':.4,'first_copy':0,'layer_step':1}
    indices=[49999,40001,12000,0,48000]
    def seek():
        if ALGORITHM_REVISION.endswith('.103'):
            return [next(islice(records(block),i,i+1)) for i in indices],{'expanded':sum(i+1 for i in indices)}
        from sn_slicer.instruction_blocks import record_at
        return [record_at(block,i) for i in indices],{'expanded':len(indices)}
    bench('Random translated instruction recipe seek',len(indices),seek)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'seek.snlog';log=StateLog(path);log.append(dict(sequence=1,stage='instruction_cycle',level='INFO',message='block',elapsed=0.,data={'start_index':0,'count':50000,'block':block}));log.close();reader=StateReader(path)
        def dbseek():
            if ALGORITHM_REVISION.endswith('.103'):
                return [next(islice(reader.instructions(),i,i+1)) for i in indices],{'expanded':sum(i+1 for i in indices)}
            return [reader.instruction_at(i) for i in indices],{'expanded':len(indices)}
        bench('Random indexed journal instruction seek',len(indices),dbseek);reader.close()
    if not ALGORITHM_REVISION.endswith('.103'):
        from sn_slicer.resume_index import capture_page,decode_pages
        c,r,b,axes,h=[d[x] for x in ('sphere_centers','sphere_radii','centers','axes','halves')]
        w=SimpleNamespace(centers=list(c),radii=list(r),has_material_geometry=lambda:True);support=SimpleNamespace(beads=list(zip(b,axes,h)))
        pages=[capture_page(w,support,(0,0))]
        def decode():
            values=decode_pages(pages)
            return [hashlib.sha256(x.tobytes()).hexdigest() for x in values],{'spheres':len(c),'beads':len(b)}
        bench('Recorded material page decode only',len(c)+len(b),decode)
        def capture():
            page=capture_page(w,support,(len(c)-100,len(b)-12))
            return [hashlib.sha256(page[k].tobytes()).hexdigest() for k in ('centers','radii','bead_centers','bead_axes','bead_halves')],{'spheres':100,'beads':12}
        bench('Incremental recovery page capture only',112,capture)
    a.output.write_text(json.dumps({'revision':ALGORITHM_REVISION,'results':results},indent=2))

if __name__=='__main__':main()
