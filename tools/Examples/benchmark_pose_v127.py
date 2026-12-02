"""Recorded actual 61 earlier/61 later poses, full material history."""
import sys,types,json,time,importlib.util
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
from sn_slicer import support as sm,collision as cm
sm._new_spatial_index=ExactIndex
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
p=ROOT/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json';d=json.loads(p.read_text());v=np.load(p.with_suffix('.npz'))
kin=Kinematics(Machine.model_validate(d['machine']));settings=Settings.model_validate(d['settings']);audit=types.SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
poses=[kin.forward(q) for q in v['joints']];worlds=[]
for n,m in [d['prefix_sizes'],d['terminal_sizes']]:
    w=cm.CollisionWorld(kin,settings,audit);material=sm.MaterialSupport(settings,w.meshes.get(kin.machine.bed));w.centers.extend(v['centers'][:n]);w.radii.extend(v['radii'][:n]);w._include_material(v['centers'][:n],v['radii'][:n]);material.beads.extend(zip(v['bead_centers'][:m],v['bead_axes'][:m],v['bead_halves'][:m]));material.finish_bulk_load();w.register_material_geometry(material);w._index_pending();worlds.append(w)
rows=[];counts=Counter();orig=cm._shape_collisions

def observe(points,g,bounds,threshold):
    counts['shape_calls']+=1;counts['shape_points']+=len(points)
    if g.kind=='cone': counts['cone_points']+=len(points)
    return orig(points,g,bounds,threshold)
cm._shape_collisions=observe
for rep in range(6):
    t=time.perf_counter();counts.clear();results=[]
    for w in worlds:
        for pose in poses:
            r=w.check_pose(pose,np.asarray(d['target']));results.append([r.clear,r.pair])
    rows.append({'seconds':time.perf_counter()-t,'counts':dict(counts),'results':results})
assert all(x[0] for x in rows[-1]['results'][:61]) and not any(x[0] for x in rows[-1]['results'][61:]);print(json.dumps(rows))
