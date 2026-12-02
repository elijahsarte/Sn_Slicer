"""Matched timings: run in v136 and v137 with the same recorded fixture."""
import argparse,gzip,json,time,statistics
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from sn_slicer.config import Machine, Settings
from sn_slicer.collision import CollisionWorld
from sn_slicer.kinematics import Kinematics
from sn_slicer.height_profile import print_height_profile
from contextlib import nullcontext

class Sink:
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None,scope=lambda **k:nullcontext())
    _source_calculation=None
    def print_segment(self,*args):pass

def measure(fn,iterations):
    for _ in range(20):fn()
    samples=[]
    for _ in range(5):
        t=time.perf_counter_ns()
        for _ in range(iterations):fn()
        samples.append((time.perf_counter_ns()-t)/iterations/1e3)
    return {'median_us_per_call':statistics.median(samples),'samples_us':samples,'iterations_per_sample':iterations}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('fixture',type=Path);a=ap.parse_args()
    with gzip.open(a.fixture,'rt') as f:d=json.load(f)
    k=Kinematics(Machine.model_validate(d['machine']));rng=np.random.default_rng(137)
    q=np.asarray(k.home,float); span=(k.maximum-k.minimum)*.01
    q=np.clip(q,k.minimum+span,k.maximum-span)
    batches={size:np.clip(q+rng.normal(size=(size,len(q)))*span,k.minimum,k.maximum) for size in (3,8,16,64)}
    same=np.broadcast_to(q,(8,len(q))).copy();vary=batches[8].copy();vary[:,3:]=q[3:]
    sink=Sink();start=np.zeros(3);end=np.array([1.,0.,0.]);n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);h=np.array([.4,.4]);s=np.ones(2)
    tasks={f'full_fk_batch_{size}':(lambda b=b:k.part_poses(b),1000) for size,b in batches.items()}
    tasks.update({'held_fk_batch_8':(lambda:k.part_poses(same),2000),'mixed_fk_batch_8':(lambda:k.part_poses(vary),2000), 'cached_fk':(lambda:k.forward(q),30000),'height_one_piece':(lambda:print_height_profile(sink,start,end,n,n,t,False,.1,h,s,.4),10000)})
    # Deterministic synthetic occupancy on the recorded eight-axis machine.
    # No full-model motion or collision proof is claimed from these timings.
    world=CollisionWorld(k,Settings(),sink.audit)
    cloud=rng.uniform(-10,10,(8300,3));radii=rng.uniform(.1,.4,len(cloud))
    world.centers.extend(cloud[:4096]);world.radii.extend(radii[:4096]);world._include_material(cloud[:4096],radii[:4096]);world._index_pending()
    world.centers.extend(cloud[4096:8192]);world.radii.extend(radii[4096:8192]);world._include_material(cloud[4096:8192],radii[4096:8192]);world._index_pending()
    world.centers.extend(cloud[8192:]);world.radii.extend(radii[8192:]);world._include_material(cloud[8192:],radii[8192:]);world._index_pending()
    center=np.array([1.,2.,3.]);pose=k.forward(q)
    tasks.update({'collision_nearby':(lambda:world._nearby(center,1.,material_padding=True),4000),'collision_pose':(lambda:world.check_pose(pose),1000)})
    result={name:measure(fn,num) for name,(fn,num) in tasks.items()}
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
