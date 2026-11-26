"""Compare synchronous owner with the current in-process asynchronous writer; timings exclude startup.
Use recorded Stress04 events, check decoded event and material equivalence.
"""
import argparse, hashlib, json, tempfile, time, statistics, zipfile, math
from pathlib import Path
import numpy as np
from sn_slicer.audit import Audit, json_value, _context
from sn_slicer.config import Settings
from sn_slicer.snapshot import StateReader
from sn_slicer.performance import Performance, _active


def main():
    p=argparse.ArgumentParser();p.add_argument('failure');p.add_argument('replay');p.add_argument('output');p.add_argument('--count',type=int,default=5000);p.add_argument('--repeats',type=int,default=3);p.add_argument('--busy-iterations',type=int,default=1000);p.add_argument('--paced-only',action='store_true');args=p.parse_args()
    failure=json.loads(Path(args.failure).read_text());samples=[]
    for row in failure['geometry_debug']['recent_solver_evaluations']:
        sample={k:np.array(v,dtype=float) if isinstance(v,list) and k not in ('axis_names',) else v for k,v in row.items() if k!='context'}
        sample.update(target=sample['target_world'],TCP=sample['tcp_world'],tool_up=sample['tool_up_world'],target_up=sample['normal_world']);samples.append(sample)
    ctx=failure['context'];q=samples[-1]['q'];point=samples[-1]['point_part'];replay=[]
    with zipfile.ZipFile(args.replay) as archive, archive.open('events.jsonl') as source:
        started=False
        for line in source:
            e=json.loads(line)
            if e['stage']=='instruction':started=True
            if not started:continue
            replay.append(e)
            if len(replay)==args.count:break
    assert len(replay)==args.count
    def run(kind,background,compute):
        with tempfile.TemporaryDirectory() as tmp:
            init=time.perf_counter();a=Audit(Settings(record_state=True,record_replay=True,visual_enabled=True),tmp,background=background);startup=time.perf_counter()-init
            token=_context.set(ctx);perf=Performance(a.directory,a.performance_context,write_files=False);pt=_active.set(perf)
            t=time.perf_counter();computed=0.;compute_wall=0.
            try:
                if kind=='seed_batch':
                    for first in range(0,args.count,64):
                        batch=[]
                        for i in range(first,min(first+64,args.count)):
                            row=samples[i%len(samples)]
                            # Like the seed worker: a bounded solver-history ring
                            # plus all detailed solver events in original order.
                            if i>=min(first+64,args.count)-40:batch.append(('record_solver_evaluation',(row,),{}))
                            batch.append(('emit',('ik_iteration','Inverse kinematics residual'),{'level':'DEBUG','math':row}))
                        a.replay_seed_events(batch)
                for i in range(0 if kind=='seed_batch' else args.count):
                    if compute:
                        start=time.perf_counter()
                        # Fixed Python work (~100-200 us/event) models a busy
                        # producer. No sleeps or synthetic idle periods.
                        for j in range(args.busy_iterations):computed+=math.sin(j*.001+i)*math.cos(j*.003)
                        compute_wall+=time.perf_counter()-start
                    if kind=='solver':a.emit('ik_iteration','Inverse kinematics residual',level='DEBUG',math=samples[i%len(samples)])
                    elif kind=='rejection':a.emit('deposition_endpoint_rejected','Rejected colliding deposition endpoint',level='DEBUG',data={'q':q,'point':point,'reason':'collision','pair':['bed','arm']})
                    elif kind=='replay':
                        e=replay[i];_context.set(e['context']);a.emit(e['stage'],e['message'],level=e['level'],data=e.get('data'),math=e.get('math'),visual=e.get('visual'))
                    else:
                        cmd=dict(kind='extrude',joints=q.tolist(),point=point.tolist(),normal=[0.,0.,1.],seconds=.1,extrusion=.01,chunk=ctx['chunk'],layer=ctx['layer'],mode='rotary',role='wall')
                        a.emit('instruction','Accepted instruction',data={'index':i,'instruction':cmd},visual={'instruction':cmd});a.record_material(i,{'point':point,'q':q});a.set_state('pending_segment',{'point':point,'q':q})
                        if i%100==99:a.emit('resume_checkpoint','Completed path boundary',level='DEBUG')
                producer=time.perf_counter()-t;end=time.perf_counter();a.close();drain=time.perf_counter()-end;elapsed=time.perf_counter()-t
            finally:_active.reset(pt);_context.reset(token)
            digest=hashlib.sha256();r=StateReader(a.state_path)
            try:
                for seq, in r.db.execute('select sequence from events where sequence>1 order by sequence'):
                    e=r.event(seq);e.pop('elapsed');e.pop('utc');e.pop('run_id');digest.update(json.dumps(json_value(e),sort_keys=True,separators=(',',':')).encode())
                assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
                if kind=='instruction':
                    assert len(list(r.instructions()))==args.count and r.db.execute('select count(*) from material').fetchone()==(args.count,)
                    assert r.state('motion')['point']==point.tolist()
            finally:r.close()
            return {'producer_s':producer,'drain_s':drain,'total_s':elapsed,'startup_s':startup,'compute_wall_s':compute_wall,'computed':computed,'witness':digest.hexdigest(),'bytes':a.state_path.stat().st_size,'statistics':a.state_log.logging_statistics(),'operations':perf._rows(perf.operations,int(elapsed*1e9))}
    result={}
    workloads=[('solver',True),('replay',True)] if args.paced_only else [(k,False) for k in ('solver','rejection','instruction','replay','seed_batch')]+[('solver',True),('replay',True)]
    for kind,compute in workloads:
        name=kind+('_busy' if compute else '');result[name]={}
        groups={'sync':[],'async':[]}
        for iteration in range(args.repeats):
            for background in ((False,True) if iteration%2==0 else (True,False)):
                groups['async' if background else 'sync'].append(run(kind,background,compute))
        for key,rows in groups.items():
            result[name][key]={k:statistics.median(r[k] for r in rows) for k in ('producer_s','drain_s','total_s','startup_s','compute_wall_s')};result[name][key]['samples']=rows
        rows=result[name]['sync']['samples']+result[name]['async']['samples'];assert len({r['witness'] for r in rows})==1 and len({r['computed'] for r in rows})==1
        print(name,[(key,{k:round(v,4) for k,v in data.items() if k!='samples'}) for key,data in result[name].items()],flush=True)
        Path(args.output).write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
