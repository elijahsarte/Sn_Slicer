"""Run against both source trees; numerical witness arrays and unprofiled medians."""
import json, statistics, sys, time
from pathlib import Path
import numpy as np
from benchmark_kinematics_v95 import arbitrary, QuietAudit
from sn_slicer.config import default_machine, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import unit


def main():
    rng=np.random.default_rng(97)
    stock=Kinematics(default_machine());custom=Kinematics(arbitrary());audit=QuietAudit()
    settings=Settings(record_state=False,record_replay=False,ik_seeds=8)
    current=stock.home.copy();current[2]=40
    points=np.column_stack((rng.uniform(-10,10,(100,2)),rng.uniform(30,50,100)))
    normal=unit([.1,.2,1.]);tangent=unit(np.cross(normal,[1.,0.,0.]))
    states=rng.uniform(custom.minimum*.6,custom.maximum*.6,(2400,len(custom.home)))
    states[:,3:]=np.round(states[:,3:]/10)*10
    # Force actual new IK problems each pass but preserve legal winding and local frame caches.
    def solve(k, points, broad, rotary, force=False):
        k._solve_cache.clear();k._narrow_seed_cache.clear();k._forward_cache.clear()
        data=[]
        for p in points:
            cs=k.solve(p,normal,tangent,current,settings,audit,rotary=rotary,broad=broad,force_numeric=force)
            data.append(np.array([len(cs),*([0.]*len(current) if not cs else cs[0].pose.q)]))
        return np.asarray(data)
    # Diverse joints, repeated rotary states and different translations emulate layer sweeps.
    fk=states.copy();fk[:,3:]=states[np.arange(len(states))%12,3:]
    def fixed_posture():
        custom._forward_cache.clear();custom._cached_operations.cache_clear();custom._cached_axis_product.cache_clear()
        if hasattr(custom,'_cached_local_frame'):custom._cached_local_frame.cache_clear()
        return np.array([custom.forward(v).tip for v in fk])
    def batch():
        custom._cached_operations.cache_clear();custom._cached_axis_product.cache_clear()
        p,n=custom.part_poses(states);return np.column_stack((p,n))
    workloads={'Broad rotary Cartesian IK / 100 targets':lambda:solve(stock,points,True,True),
               'Local Cartesian IK / 100 targets':lambda:solve(stock,points,False,False),
               'Custom numerical IK / 12 targets':lambda:solve(custom,points[:12],False,False,True),
               'Repeated-posture custom FK / 2400 poses':fixed_posture,
               'Custom batch transforms / 2400 poses':batch,
               'Local seed generation / 10000 requests':lambda:np.array([stock.seed_states(current,1)[0] for _ in range(10000)])}
    output={};witness={}
    for name,fn in workloads.items():
        expected=fn();samples=[]
        for _ in range(5):
            start=time.perf_counter();actual=fn();samples.append(time.perf_counter()-start)
            np.testing.assert_allclose(expected,actual,rtol=1e-10,atol=1e-10)
        output[name]={'median_s':statistics.median(samples),'samples_s':samples,'shape':list(expected.shape)};witness[name]=expected
    path=Path(sys.argv[1]);path.write_text(json.dumps(output,indent=2));np.savez_compressed(path.with_suffix('.npz'),**witness)
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
