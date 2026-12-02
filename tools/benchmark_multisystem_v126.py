"""Fixed v125/v126 comparative workloads. No native geometry substitution for checks."""
import hashlib,json,statistics,sys,time,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tools.benchmark_cycles_v109 import workload,F
from sn_slicer.audit import Audit,json_value
from sn_slicer.config import Settings,Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.snapshot import StateReader

def digest(x):return hashlib.sha256(json.dumps(json_value(x),sort_keys=True,separators=(',',':')).encode()).hexdigest()
def logging_workload():
    data=json.loads((F.parent/'stress04_failure_v108.json').read_text());machine=json.loads(F.read_text())['machine'];k=Kinematics(Machine.model_validate(machine));q=k.home
    samples=[{'point':np.array([i*.001,0.,1.]),'q':q.copy(),'normal':np.array([0.,0.,1.]),'bounds':np.arange(72.).reshape(24,3),'nested':{'text':'rejected candidate','number':i}} for i in range(500)]
    with tempfile.TemporaryDirectory() as d:
        a=Audit(Settings(record_state=True,record_replay=True),d,background=True);start=time.perf_counter()
        for sample in samples:a.emit('candidate','Candidate check',level='DEBUG',data=sample)
        producer=time.perf_counter()-start;a.close();elapsed=time.perf_counter()-start
        r=StateReader(a.state_path)
        try:
            assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
            rows=[r.event(i)['data'] for i, in r.db.execute('select sequence from events where sequence>1 order by sequence')];assert len(rows)==len(samples)
        finally:r.close()
        assert digest(rows)==digest(samples)
        return elapsed,digest(rows),{'producer_s':producer,'drain_s':elapsed-producer,'bytes':a.state_path.stat().st_size}
def jacobian_workload():
    k=Kinematics(Machine.model_validate(json.loads(F.read_text())['machine']));g=k.generic_ik;q=k.home.copy();p=np.array([1.,2.,3.]);n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);rng=np.random.default_rng(120);qs=q+rng.normal(size=(200,len(q)))*.05;v=g.endpoint_vectors(p,n,t,True)
    def run():
        rows=[]
        for x in qs:
            r,j,_=g.calculate(x,p,n,t,q,True,False,endpoint_vectors=v);rows.append((r.tolist(),j.tolist()))
        return rows
    return run

def main():
    names=['sweep','broad_phase','separation','batch_fk','seeds','motion_trace','deposit']
    out={}
    for name,fn in [*[(name,workload(i+1)) for i,name in enumerate(names)],('jacobian',jacobian_workload())]:
        expected=digest(fn());samples=[]
        for i in range(5):
            start=time.perf_counter();value=fn();samples.append(time.perf_counter()-start);assert digest(value)==expected,name
        out[name]={'median_s':statistics.median(samples),'samples_s':samples,'digest':expected}
    rows=[logging_workload() for _ in range(3)];assert len({x[1] for x in rows})==1
    out['logging']={'median_s':statistics.median(x[0] for x in rows),'samples_s':[x[0] for x in rows],'digest':rows[0][1],'extra':[x[2] for x in rows]}
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2));print({k:round(v['median_s']*1000,2) for k,v in out.items()},flush=True)
if __name__=='__main__':main()
