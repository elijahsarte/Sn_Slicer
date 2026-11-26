"""Matched, lossless audit throughput benchmark using recorded solver samples.
Pass the same Stress04 failure.json to both revisions. No timing assertions.
"""
import argparse, hashlib, json, tempfile, time, statistics, os, zipfile
from pathlib import Path
import numpy as np
from sn_slicer.audit import Audit, json_value, _context
from sn_slicer.config import Settings
from sn_slicer.snapshot import StateReader
from sn_slicer.performance import Performance, _active


def main():
    p=argparse.ArgumentParser();p.add_argument('failure');p.add_argument('output');p.add_argument('--count',type=int,default=6000);p.add_argument('--repeats',type=int,default=3);p.add_argument('--replay');args=p.parse_args()
    failure=json.loads(Path(args.failure).read_text());samples=[]
    for row in failure['geometry_debug']['recent_solver_evaluations']:
        sample={k:np.array(v,dtype=float) if isinstance(v,list) and k not in ('axis_names',) else v for k,v in row.items() if k!='context'}
        sample.update(target=sample['target_world'],TCP=sample['tcp_world'],tool_up=sample['tool_up_world'],target_up=sample['normal_world'])
        samples.append(sample)
    ctx=failure['context']; q=samples[-1]['q'];point=samples[-1]['point_part']
    replay=[]
    if args.replay:
        with zipfile.ZipFile(args.replay) as archive, archive.open('events.jsonl') as source:
            started=False
            for line in source:
                e=json.loads(line)
                if e['stage']=='instruction':started=True
                if not started:continue
                replay.append(e)
                if len(replay)==args.count:break
        assert len(replay)==args.count
    def run(kind):
        with tempfile.TemporaryDirectory() as tmp:
            a=Audit(Settings(record_state=True,record_replay=True,visual_enabled=True),tmp)
            token=_context.set(ctx);perf=Performance(a.directory,a.performance_context,write_files=False);pt=_active.set(perf)
            t=time.perf_counter()
            try:
                for i in range(args.count):
                    if kind=='solver':a.emit('ik_iteration','Inverse kinematics residual',level='DEBUG',math=samples[i%len(samples)])
                    elif kind=='rejection':a.emit('deposition_endpoint_rejected','Rejected colliding deposition endpoint',level='DEBUG',data={'q':q,'point':point,'reason':'collision','pair':['bed','arm']})
                    elif kind=='replay':
                        e=replay[i];_context.set(e['context'])
                        a.emit(e['stage'],e['message'],level=e['level'],data=e.get('data'),math=e.get('math'),visual=e.get('visual'))
                    else:
                        cmd=dict(kind='extrude',joints=q.tolist(),point=point.tolist(),normal=[0.,0.,1.],seconds=.1,extrusion=.01,chunk=ctx['chunk'],layer=ctx['layer'],mode='rotary',role='wall')
                        a.emit('instruction','Accepted instruction',data={'index':i,'instruction':cmd},visual={'instruction':cmd})
                        a.record_material(i,{'point':point,'q':q})
                        a.set_state('pending_segment',{'point':point,'q':q})
                        if i%100==99:a.emit('resume_checkpoint','Completed path boundary',level='DEBUG')
                a.close(); elapsed=time.perf_counter()-t
            finally:_active.reset(pt);_context.reset(token)
            digest=hashlib.sha256();r=StateReader(a.state_path)
            try:
                for seq, in r.db.execute('select sequence from events where sequence>1 order by sequence'):
                    e=r.event(seq);e.pop('elapsed');e.pop('utc');e.pop('run_id');digest.update(json.dumps(json_value(e),sort_keys=True,separators=(',',':')).encode())
                assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
                if kind=='instruction':
                    assert len(list(r.instructions()))==args.count
                    assert r.db.execute('select count(*) from material').fetchone()==(args.count,)
                    assert r.state('motion')['point']==point.tolist()
            finally:r.close()
            return {'seconds':elapsed,'bytes':a.state_path.stat().st_size,'text_bytes':a.events_path.stat().st_size,'witness':digest.hexdigest(),'operations':perf._rows(perf.operations,int(elapsed*1e9))}
    result={}
    for kind in ('solver','rejection','instruction')+ (('replay',) if replay else ()):
        rows=[run(kind) for _ in range(args.repeats)];assert len({r['witness'] for r in rows})==1
        result[kind]={'count':args.count,'median_s':statistics.median(r['seconds'] for r in rows),'median_bytes':statistics.median(r['bytes'] for r in rows),'samples':rows};print(kind,result[kind]['median_s'],result[kind]['median_bytes'],flush=True)
    if replay:
        try:
            from sn_slicer.event_io import BufferedEventFile
        except ImportError:
            class BufferedEventFile:
                """Exact pre-.101 spool byte I/O, without UI/rendering work."""
                def __init__(self):self.file=tempfile.TemporaryFile(mode='w+b',buffering=0)
                def append(self,event):
                    payload=json.dumps(event,separators=(',',':'),allow_nan=False).encode()+b'\n'
                    offset=self.file.seek(0,2);assert self.file.write(payload)==len(payload);return offset,len(payload)
                def read(self,offset,length):self.file.seek(offset);return json.loads(self.file.read(length))
                def close(self):self.file.close()
        def display():
            store=BufferedEventFile();refs=[];digest=hashlib.sha256();t=time.perf_counter()
            try:
                for i,e in enumerate(replay):
                    refs.append(store.append(e))
                    if i%17==0:
                        v=store.read(*refs[i//2]);assert v==replay[i//2]
                store.file.flush();elapsed=time.perf_counter()-t;size=store.file.seek(0,2)
                for i,ref in enumerate(refs):
                    e=store.read(*ref);assert e==replay[i];digest.update(json.dumps(e,sort_keys=True,separators=(',',':')).encode())
            finally:store.close()
            return {'seconds':elapsed,'bytes':size,'witness':digest.hexdigest()}
        rows=[display() for _ in range(args.repeats)];assert len({r['witness'] for r in rows})==1
        result['display']={'count':args.count,'median_s':statistics.median(r['seconds'] for r in rows),'median_bytes':statistics.median(r['bytes'] for r in rows),'samples':rows};print('display',result['display']['median_s'],result['display']['median_bytes'],flush=True)
    Path(args.output).write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
