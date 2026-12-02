"""Recorded material/target, controlled nominal directions; no native meshing."""
import sys,types,json,time,importlib.util
from pathlib import Path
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
from sn_slicer.normal_clearance import axial_material_obstruction
from sn_slicer.math3d import unit
p=ROOT/'tests/Examples/fixtures/stress04_edge18_material_order_v125.json';d=json.loads(p.read_text());v=np.load(p.with_suffix('.npz'))
kin=Kinematics(Machine.model_validate(d['machine']));settings=Settings.model_validate(d['settings']).model_copy(update={'record_state':False,'record_replay':False,'visual_enabled':False,'performance_profiling':False});audit=types.SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
w=CollisionWorld(kin,settings,audit);mat=sm.MaterialSupport(settings,w.meshes.get(kin.machine.bed));n,m=d['terminal_sizes'];w.centers.extend(v['centers'][:n]);w.radii.extend(v['radii'][:n]);w._include_material(v['centers'][:n],v['radii'][:n]);mat.beads.extend(zip(v['bead_centers'][:m],v['bead_axes'][:m],v['bead_halves'][:m]));mat.finish_bulk_load();w.register_material_geometry(mat);w._index_pending();point=np.asarray(d['target']);q=v['joints'][0]
# A deterministic sphere of orientation families centered at the true failure.
N=120;z=np.linspace(1-1/N,-1+1/N,N);phi=np.arange(N)*np.pi*(3-np.sqrt(5));normals=np.c_[np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z]
# Local constructive IK is the cheapest relevant actual solver; test both
# rejected and non-rejected directions and never claim unreachable = collision.
def test(filtered):
    rows=[];solves=0;certs=0;checked=0;t=time.perf_counter()
    for normal in normals:
        if filtered and axial_material_obstruction(kin,w,point,normal,settings.orientation_tolerance):
            certs+=1;rows.append(False);continue
        helper=np.eye(3)[np.argmin(abs(normal))];tangent=unit(np.cross(normal,helper));solves+=1
        pose=kin.generic_ik.rotary_orientation_continuation(point,normal,tangent,q,settings,rotary=False)
        if pose is None:rows.append(False);continue
        checked+=1;rows.append(w.check_pose(pose.pose,point).clear)
    return dict(seconds=time.perf_counter()-t,solves=solves,certificates=certs,checked=checked,results=rows)
rows=[]
for i in range(3):
    for filtered in ([False,True] if i%2==0 else [True,False]):rows.append({'filtered':filtered,**test(filtered)})
assert all(r['results']==rows[0]['results'] for r in rows);print(json.dumps(rows))
