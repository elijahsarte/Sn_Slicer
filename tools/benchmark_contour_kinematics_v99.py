"""Compare unprofiled kernels on identical seeded workloads in both checkouts."""
import json, math, statistics, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sn_slicer.math3d import resample, unit
from sn_slicer.contours import classify_contour
from sn_slicer.conventional import PathSegment
from sn_slicer.wrist import _euler_base, _euler_values, euler_states, upright_wrist
from sn_slicer.kinematics import Kinematics
from sn_slicer.config import Settings, default_machine
from benchmark_kinematics_v95 import arbitrary, wrist_machine, QuietAudit
try:
    from sn_slicer.conventional import _ordered_paths
except ImportError:
    def _ordered_paths(paths, previous, deferred_walls, closing_order, advancing, front_axis):
        paths=paths.copy()
        while paths:
            index=min(range(len(paths)),key=lambda i:(2 if id(paths[i]) in deferred_walls else int(paths[i].role!='wall'),closing_order.get(id(paths[i]),paths[i].points[0,front_axis]) if advancing and paths[i].role=='solid' else -deferred_walls.get(id(paths[i]),0.),0 if previous is None else np.linalg.norm(paths[i].points[0]-previous),i))
            p=paths.pop(index);previous=p.points[-1];yield p

def main():
    rng=np.random.default_rng(99); audit=QuietAudit();settings=Settings(record_state=False,record_replay=False,ik_seeds=8)
    paths=[rng.normal(size=(n,3)).cumsum(axis=0) for n in rng.integers(2,80,350)]
    starts=rng.uniform(-100,100,(1200,3));ends=starts+rng.normal(size=starts.shape)
    rows=[PathSegment(np.array([a,b]),0,('wall','solid','infill')[i%3],0.) for i,(a,b) in enumerate(zip(starts,ends))];indices={id(p):i for i,p in enumerate(rows)}
    mixed=[]
    for n in range(40,440,10):
        a=np.linspace(0,2*np.pi,n);r=10+2*np.cos(3*a);mixed.append(np.column_stack((r*np.cos(a),r*np.sin(a),a*0)))
    stock=Kinematics(default_machine());custom=Kinematics(arbitrary());wrist=Kinematics(wrist_machine());q=rng.uniform(custom.minimum*.7,custom.maximum*.7,(1800,len(custom.home)));q[:,3:]=np.round(q[:,3:]/15)*15
    s=rng.uniform(stock.minimum*.7,stock.maximum*.7,(1800,len(stock.home)));n=unit([.1,.2,1.]);t=unit(np.cross(n,[1.,0.,0.]));p=np.array([2.,3.,42.]);current=wrist.home.copy();current[2]=42
    m=[Rotation.from_euler('XYZ',[a,30.,50.],degrees=True).as_matrix() for a in rng.uniform(-180,180,200)]
    def eulers(limit):
        _euler_base.cache_clear();_euler_values.cache_clear()
        return np.array([v for mat in m for v in euler_states(mat,'XYZ',[-limit]*3,[limit]*3,[0]*3)])
    def wrists():
        _euler_base.cache_clear();_euler_values.cache_clear();wrist._forward_cache.clear()
        return np.array([c.pose.q for yaw in np.linspace(-70,70,40) for c in upright_wrist(wrist,p,n,t,current,settings,audit,True,float(yaw))])
    def fk(k,states):
        k._forward_cache.clear();k._cached_axis_product.cache_clear();k._cached_local_frame.cache_clear()
        return np.array([np.r_[pose.tip,pose.up] for x in states for pose in [k.forward(x)]])
    def jac():
        custom.generic_ik._cached_derivative.cache_clear()
        return np.array([custom.generic_ik.calculate(v,p,n,t,custom.home,rotary=True)[1] for v in q[:300]])
    def numeric():
        custom._solve_cache.clear();custom._narrow_seed_cache.clear();custom._forward_cache.clear()
        out=[]
        for x in rng_points:
            candidates=custom.solve(x,n,t,custom.home,settings,audit,force_numeric=True)
            out.append(np.r_[len(candidates),candidates[0].pose.q if candidates else custom.home])
        return np.array(out)
    rng_points=np.column_stack((rng.uniform(-10,10,(12,2)),rng.uniform(30,50,12)))
    work={
      'Resample / 350 paths':lambda:np.concatenate([resample(x,.5) for x in paths]),
      'Nearest path order / 1200 paths':lambda:np.array([indices[id(x)] for x in _ordered_paths(rows,np.zeros(3),{}, {},False,0)]),
      'Contour classification / 40 curves':lambda:np.concatenate([classify_contour(x).segment_rotary for x in mixed]),
      'Euler windings / 200 rotations ±360':lambda:eulers(360),
      'Euler windings / 200 rotations ±1440':lambda:eulers(1440),
      'Upright wrist / 40 targets':wrists,
      'Custom Jacobians / 300 poses':jac,
      'Custom numerical IK / 12 targets':numeric,
      'Cartesian FK / 1800 poses':lambda:fk(stock,s),
      'Custom FK / 1800 poses':lambda:fk(custom,q),
      'Custom batch transforms / 1800 poses':lambda:np.column_stack(custom.part_poses(q))}
    report={};witness={}
    for name,fn in work.items():
        ref=fn();samples=[]
        for _ in range(5):
            start=time.perf_counter();result=fn();samples.append(time.perf_counter()-start)
            np.testing.assert_allclose(ref,result,atol=1e-10,rtol=1e-10)
        report[name]={'median_s':statistics.median(samples),'samples_s':samples,'shape':list(ref.shape)};witness[name]=ref
        print(name,report[name]['median_s'],flush=True)
    path=Path(sys.argv[1]);path.write_text(json.dumps(report,indent=2));np.savez_compressed(path.with_suffix('.npz'),**witness)
if __name__=='__main__':main()
