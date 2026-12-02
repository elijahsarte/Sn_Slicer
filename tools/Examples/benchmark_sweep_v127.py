"""Recorded material prefix and translated pose sweeps; no native geometry emulation."""
import os,sys,time,json,types,importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tests'/'Examples'))
from test_branch_coherence_v127 import ExactIndex
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable')
    m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer import support as sm
sm._new_spatial_index=ExactIndex
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import transform_points
p=ROOT/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json';d=json.loads(p.read_text())
v=np.load(p.with_suffix('.npz'));machine=Machine.model_validate(d['machine']);settings=Settings.model_validate(d['settings']).model_copy(update={'record_state':False,'record_replay':False,'visual_enabled':False,'performance_profiling':False,'collision_step_mm':.5})
kin=Kinematics(machine);audit=types.SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
world=CollisionWorld(kin,settings,audit);material=sm.MaterialSupport(settings,world.meshes.get(machine.bed))
n,m=d['prefix_sizes'];world.centers.extend(v['centers'][:n]);world.radii.extend(v['radii'][:n]);world._include_material(v['centers'][:n],v['radii'][:n]);material.beads.extend(zip(v['bead_centers'][:m],v['bead_axes'][:m],v['bead_halves'][:m]));material.finish_bulk_load();world.register_material_geometry(material);world._index_pending()
# Recorded endpoints with deterministic additional affine motion; this is a
# controlled exercise of swept candidates, not a replay of the run's route.
q=v['joints'][0];motions=[]
for j in [0,10,20,30,40,50,60]:
    q=v['joints'][j]
    for axis in range(3):
        for sign in [-1,1]:
            end=q.copy();end[axis]+=sign*2.5;motions.append((q,end))
if 'remote' in sys.argv:
    motions=[]
    for j in [0,10,20,30,40,50,60]:
        q=v['joints'][j].copy();q[:3]+=[50.,50.,50.]
        for axis in range(3):
            for sign in [-1,1]:
                end=q.copy();end[axis]+=sign*15.;motions.append((q,end))
counts=Counter()
for name in ['_shape_nearby','_nearby_many','check_pose']:
    fn=getattr(world,name)
    def observed(*a,_fn=fn,_name=name,**kw):counts[_name]+=1;return _fn(*a,**kw)
    setattr(world,name,observed)
rows=[]
for rep in range(4):
    world._sweep_clear.clear();counts.clear();t=time.perf_counter();results=[]
    for a,b in motions:
        result=world.sweep(a,b,np.asarray(d['target']),travel=False);results.append([result.clear,result.pair,result.fraction,result.samples])
    rows.append({'seconds':time.perf_counter()-t,'counts':dict(counts),'results':results})
print(json.dumps(rows))
