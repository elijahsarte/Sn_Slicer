"""Actual recorded micro-edge failure and production whole-edge recovery.
Independent exact AABB spatial index; native geometry is not emulated.
Exit 42 identifies the exact old timeout and partial deposition; it now fails the test.
"""
from pathlib import Path
import os,sys,subprocess,importlib.util
import pytest

def test_recorded_micro_edge_completes(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path)],env={**os.environ,'PYTHONPATH':str(root)+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.skipif(importlib.util.find_spec('rtree') is None, reason='native R-tree unavailable')
def test_recorded_micro_edge_completes_native(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path),'--native'],env={**os.environ,'PYTHONPATH':str(root)+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr

def test_recorded_micro_edge_full_state_journal(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path),'--first-only','--journal'],env={**os.environ,'PYTHONPATH':str(root)+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'JOURNAL verified' in result.stdout

if __name__=='__main__':
    import sys,types,importlib.util,os,time,json,gzip,numpy as np,trimesh
    from pathlib import Path
    FIX=Path(__file__).parent/"fixtures"/"stress15_06_deadend_v129"
    from scipy.spatial import cKDTree
    if importlib.util.find_spec('manifold3d') is None:
     m=types.ModuleType('manifold3d')
     class Unavailable:
      def __init__(self,*a,**kw):raise RuntimeError('Native geometry unavailable in prepared edge replay')
     m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    class ExactIndex:
     def __init__(self,entries=None):
      self.a=np.asarray([b for _,b,_ in entries],dtype=float).reshape(-1,6) if entries is not None else np.empty((0,6))
      self.tree=cKDTree((self.a[:,:3]+self.a[:,3:])/2) if len(self.a) else None
      self.pad=np.max((self.a[:,3:]-self.a[:,:3])/2) if len(self.a) else 0.;self.tail=[]
     def insert(self,i,b):
      assert i==len(self.a)+len(self.tail);self.tail.append(b)
     def intersection(self,b):
      b=np.asarray(b);r=[]
      if self.tree is not None:
       ids=np.asarray(self.tree.query_ball_point((b[:3]+b[3:])/2,np.max((b[3:]-b[:3])/2)+self.pad+1e-8,p=np.inf),dtype=int)
       a=self.a[ids];r=sorted(ids[np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1)].tolist())
      if self.tail:
       a=np.asarray(self.tail);r.extend((len(self.a)+np.flatnonzero(np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1))).tolist())
      return iter(r)
     def close(self):pass
    from sn_slicer import support
    if '--native' not in sys.argv:support._new_spatial_index=ExactIndex
    trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    from sn_slicer.config import Machine,Settings
    from sn_slicer.audit import Audit,PlanningError
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner,Instruction
    from sn_slicer.height_profile import print_height_profile
    from sn_slicer.support import SupportedPath
    from sn_slicer.math3d import unit,angle
    from types import SimpleNamespace
    s=json.load(gzip.open(FIX.with_suffix('.json.gz'),'rt')); cp=s['checkpoint']; st=next(e['data'] for e in s['events'] if e['stage']=='resume_path_state');mf=s['manifest'];v=np.load(FIX.with_suffix('.model.npz'))
    mesh=trimesh.Trimesh(v['vertices'],v['faces'],process=False)
    settings=Settings.model_validate(mf['settings']).model_copy(update={'record_state':'--journal' in sys.argv,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'WARNING'})
    audit=Audit(settings,sys.argv[1],background='--journal' in sys.argv);p=Planner(Document(mesh,mf['source'],mf['source_sha256'],np.zeros(3)),Machine.model_validate(mf['machine']),settings,audit)
    x=np.load(FIX.with_suffix('.npz')); a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'));p.world.centers.extend(a);p.world.radii.extend(r);p.world._include_material(a,r);p.support.beads.extend(zip(c,axes,h));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    # Previous source-edge checkpoint includes exact saved occupancy and last commands.
    cmds=[Instruction(**e['data']['instruction']) for e in s['instructions'] if e['sequence']<1990192];p.plan.instructions.extend(cmds);p.q=np.array(cmds[-1].joints);p.current_point=np.array(cmds[-1].point)
    p._context={'chunk':'chunk-002','layer':45,'role':'wall'};p._path_index=898;p._field_active=st['field_active'];p._curve=None;p._active_chunk=SimpleNamespace(id='chunk-002',substrate=None)
    for name,value in cp['path_runtime'].items():
     if name in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and value is not None:value=np.asarray(value)
     elif name=='_field_adjustment' and value is not None:value=(np.asarray(value[0]),np.asarray(value[1]),value[2])
     setattr(p,name,value)
    p._target_start_normal=np.asarray(cp['resume_pose']['target_start_normal']);p._path_support=p.support.frozen();p._path_support._bead_limit=st['support_limit'];sp=st['supported_path'];p._supported_path=None if sp is None else SupportedPath([(np.asarray(a),np.asarray(b)) for a,b in sp['bridges']],sp['samples'],[np.asarray(x) for x in sp['anchors']]);p._path_beads=cp['beads'];p._source_heading_required=False
    print('RESTORED',len(a),len(c),st['support_limit'],'wrist',p.kinematics.wrist_sequence,'actual',p._actual_point(),flush=True)
    idx=448;points=np.asarray(st['points']);normals=np.asarray(st['normals']);t=unit(points[idx]-points[idx-1]);heights=np.asarray(st['physical_heights'][idx-1:idx+1]);scales=np.asarray(st['scales'][idx-1:idx+1]);amount=st['amounts'][idx-1]
    from collections import Counter
    counts=Counter()
    for obj,name in [(p.kinematics,'solve'),(p.world,'check_pose'),(p.world,'sweep'),(p.kinematics.generic_ik,'affine_continuation')]:
     cls=type(obj);orig=getattr(cls,name)
     def wrapper(*a,_orig=orig,_name=name,**kw):counts[_name]+=1;return _orig(*a,**kw)
     setattr(cls,name,wrapper)
    start=time.perf_counter();before=len(p.plan.instructions);failure=None
    edges=[(j,bool(rotary)) for j,rotary in zip(st['ends'],st['strategies']) if j>=idx]
    if '--first-only' in sys.argv:edges=edges[:1]
    measured=[]
    recovery_commits=[]
    try:
     for j,rotary in edges:
      started=time.perf_counter();n0=len(p.plan.instructions);old_counts=counts.copy();bead0=len(p.support.beads)
      recoveries_before=p.plan.stats.get('whole_edge_recoveries',0)
      amount=st['amounts'][j-1];t=unit(points[j]-points[j-1]);heights=np.asarray(st['physical_heights'][j-1:j+1]);scales=np.asarray(st['scales'][j-1:j+1])
      print_height_profile(p,points[j-1],points[j],normals[j-1],normals[j],t,rotary,amount,heights,scales,st['thickness'])
      actual=sum(c.extrusion for c in p.plan.instructions[n0:] if c.kind=='extrude')
      print('EDGE',j,'seconds',time.perf_counter()-started,'calls',counts-old_counts,'instructions',len(p.plan.instructions)-n0,'extrusion',actual,'expected',amount,flush=True)
      # The actual motion-length flow correction is part of the existing
      # planner contract. All measured remainder edges are within 0.1%; the
      # original failure edge must conserve its exact source filament.
      assert np.isclose(actual,amount,atol=1e-9,rtol=1e-6 if j==idx else 1e-3),(j,actual,amount)
      assert np.allclose(p.current_point,points[j],atol=1e-7,rtol=0)
      assert len(p.support.beads)>bead0
      recovery_delta=p.plan.stats.get('whole_edge_recoveries',0)-recoveries_before
      # At most one complete recovery transaction may publish per source edge.
      # Candidate policies can legitimately change which additional edges need recovery.
      assert recovery_delta in (0,1),(j,recovery_delta)
      if j==idx:assert recovery_delta==1,(j,recovery_delta)
      recovery_commits.append(recovery_delta)
      measured.append((j,actual,amount))
     print('SUCCESS',flush=True)
    except PlanningError as e:
     failure=e; print('FAILED',e.code,str(e),e.details,flush=True)
    finally:
     print('RESULT',time.perf_counter()-start,counts,'point',p.current_point,'new',len(p.plan.instructions)-before,'stats',p.plan.stats,flush=True);p.kinematics.close_numeric_workers();audit.close()
    if failure is not None:
     actual=sum(c.extrusion for c in p.plan.instructions[before:] if c.kind=='extrude')
     if failure.code=='SEGMENT_TIME_LIMIT' and np.allclose(failure.details['point'],[8.079091225817468,-8.728051217507625,55.379733326522384],atol=1e-7,rtol=0) and abs(actual-.0009389837988496704)<1e-8:
      sys.exit(42)
     raise failure
    assert len(measured)==len(edges)
    assert len(recovery_commits)==len(edges)
    assert 1<=sum(recovery_commits)<=len(edges)
    assert p.plan.stats.get('whole_edge_recoveries')==sum(recovery_commits)
    assert len(p.world.centers)>len(a) and len(p.support.beads)>len(c)
    assert p.world.has_material_geometry() and p.world.material_geometry is p.support
    assert p._path_support._bead_limit==st['support_limit']
    assert np.array_equal(np.asarray(p.world.centers[:len(a)]),a)
    assert np.array_equal(np.asarray(p.world.radii[:len(r)]),r)
    from sn_slicer.deposition_recovery import seam_overlap
    assert seam_overlap(p.support.beads[len(c)-1],p.support.beads[len(c)])
    assert all(x.bead_height is not None for x in p.plan.instructions[before:] if x.kind=='extrude')
    if '--journal' in sys.argv:
     from dataclasses import asdict
     from sn_slicer.snapshot import StateReader
     reader=StateReader(audit.state_path)
     try:
      commands=list(reader.instructions())
      assert commands==[asdict(i) for i in p.plan.instructions[before:]]
      assert reader.db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
      print('JOURNAL verified',len(commands),'instructions',flush=True)
     finally:reader.close()
