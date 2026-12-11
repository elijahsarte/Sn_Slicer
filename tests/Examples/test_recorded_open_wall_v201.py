from pathlib import Path
import json,os,sys,subprocess,pytest
F=Path(__file__).resolve().parent/'fixtures'
if __name__=='__main__':
    import sys,types,importlib.util,json,numpy as np,trimesh
    from pathlib import Path
    from scipy.spatial import cKDTree
    if importlib.util.find_spec('manifold3d') is None:
     m=types.ModuleType('manifold3d')
     class Unavailable:
      def __init__(self,*a,**kw):raise RuntimeError('Native meshing is unavailable in prepared motion replay')
     m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    class ExactIndex:
     def __init__(self,entries=None):
      self.a=np.asarray([b for _,b,_ in entries],dtype=float).reshape(-1,6) if entries is not None else np.empty((0,6)); self.tree=cKDTree((self.a[:,:3]+self.a[:,3:])/2) if len(self.a) else None;self.pad=np.max((self.a[:,3:]-self.a[:,:3])/2) if len(self.a) else 0.;self.tail=[]
     def insert(self,i,b):
      assert i==len(self.a)+len(self.tail);self.tail.append(b)
     def intersection(self,b):
      b=np.asarray(b);r=[]
      if self.tree is not None:
       ids=np.asarray(self.tree.query_ball_point((b[:3]+b[3:])/2,np.max((b[3:]-b[:3])/2)+self.pad+1e-8,p=np.inf),dtype=int);a=self.a[ids];r=sorted(ids[np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1)].tolist())
      if self.tail:
       a=np.asarray(self.tail);r.extend((len(self.a)+np.flatnonzero(np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1))).tolist())
      return iter(r)
     def close(self):pass
    from sn_slicer import support
    if '--native' not in sys.argv:support._new_spatial_index=ExactIndex
    from sn_slicer.config import Machine,Settings
    from sn_slicer.audit import Audit,PlanningError
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner,Instruction
    from sn_slicer.math3d import unit,angle
    from sn_slicer.support import SupportedPath
    from sn_slicer.quality import deposition_height
    from sn_slicer.deposition_recovery import EdgeTrial
    from sn_slicer.position_budget import position_budget
    from dataclasses import replace
    from sn_slicer.height_profile import height_profile_intervals
    from sn_slicer.deposition_recovery import _eligible
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    from sn_slicer.path_arrival import reversed_open_path
    from sn_slicer.math3d import transform_points
    from types import SimpleNamespace
    import time
    d=json.loads((F/'open_wall_v201.json').read_text()); x=np.load(F/'open_wall_v201.npz'); s=d['state']
    settings=Settings.model_validate(d['manifest']['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'WARNING','background_logging':False})
    audit=Audit(settings,sys.argv[2]); mesh=trimesh.Trimesh(x['vertices'],x['faces'],process=False); p=Planner(Document(mesh,'recorded','recorded',np.zeros(3)),Machine.model_validate(d['manifest']['machine']),settings,audit)
    cp=d['checkpoints']['pre']; ns=cp['sphere_count']; nb=cp['bead_count']
    p.world.centers.extend(x['centers'][:ns]); p.world.radii.extend(x['radii'][:ns]); p.world._include_material(x['centers'][:ns],x['radii'][:ns]); p.support.beads.extend(zip(x['bead_centers'][:nb],x['bead_axes'][:nb],x['bead_halves'][:nb])); p.support.finish_bulk_load(); p.world.register_material_geometry(p.support)
    cmd=Instruction(**cp['command']);p.plan.instructions.append(cmd);p.q=np.array(cmd.joints);p.current_point=np.array(cmd.point);p._context={'chunk':'chunk-002','layer':5,'role':'wall'};p._path_index=6;p._path_beads=[];p._target_start_normal=np.array(cmd.normal);p._retracted=cp['resume_pose']['retracted']
    frame=np.asarray(d['failure']['context']['chunk_frame']);meta=d['meta']
    path=PathSegment(x['path_source'],5,'wall',meta['height'],thickness=meta['thickness'],widths=x['path_widths'])
    mapped=MappedPath(x['path_points'],x['path_normals'],x['path_scales'],x['path_mapped_source'])
    chunk=SimpleNamespace(id='chunk-002',to_part=frame,substrate=None)
    from sn_slicer import coherent_wall
    if '--baseline' in sys.argv:
        old=coherent_wall.try_coherent_wall
        coherent_wall.try_coherent_wall=lambda p,path,mapped,points,*args: False if np.linalg.norm(points[0]-points[-1])>1e-8 else old(p,path,mapped,points,*args)
    orig=audit.emit
    def emit(stage,*args,**kw):
        if stage in ('coherent_wall_committed','local_collision_recovery'):print(stage,kw.get('data'),flush=True)
        return orig(stage,*args,**kw)
    audit.emit=emit
    print('PRE',ns,nb,flush=True); start=time.monotonic();area=np.pi*(p.machine.filament_diameter/2)**2
    try:
        assert p._plan_path(chunk,path,mapped,area,6)
        actual=sum(i.extrusion for i in p.plan.instructions[1:] if i.kind=='extrude');expected=sum(s['amounts'])
        assert abs(actual/expected-1)<.05,(actual,expected)
        if '--baseline' not in sys.argv:
            commands=[i for i in p.plan.instructions[1:] if i.kind=='extrude']
            np.testing.assert_allclose([i.extrusion for i in commands],s['amounts'],rtol=1e-8,atol=1e-12)
            np.testing.assert_allclose([i.point for i in commands],s['points'][1:],rtol=0,atol=1e-8)
            assert len(p.support.beads)>nb
            assert p.plan.stats.get('coherent_wall_recoveries',0)==1
        assert p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear
        print('PASS COMPLETE PATH',time.monotonic()-start,actual,expected,'coherent commits',p.plan.stats.get('coherent_wall_recoveries',0),flush=True)
    finally:audit.close()


def test_recorded_open_width_geometry():
    import numpy as np
    d=json.loads((F/'open_wall_v201.json').read_text()); x=np.load(F/'open_wall_v201.npz')
    assert d['failure']['code']=='SEGMENT_TIME_LIMIT'
    assert d['failure']['context']['contour']==6 and d['failure']['context']['point']==4
    assert d['checkpoints']['edge']['edge_position']==3
    assert d['checkpoints']['pre']['sphere_count']==278103 and d['checkpoints']['pre']['bead_count']==4366
    assert len(d['shortcuts'])==2
    assert len(x['path_points'])==12 and len(x['path_widths'])==11
    assert np.ptp(x['path_widths'])>0
    assert np.linalg.norm(x['path_points'][0]-x['path_points'][-1])>1.
    state=d['state']; area=np.pi*(d['manifest']['machine']['filament_diameter']/2)**2
    np.testing.assert_allclose(state['amounts'],np.asarray(state['source_lengths'])*x['path_widths']*.4/area,rtol=1e-10)


def test_recorded_integrated_open_wall(tmp_path):
    root=Path(__file__).resolve().parents[2]
    r=subprocess.run([sys.executable,str(Path(__file__).resolve()),'replay',str(tmp_path/'corrected')],env={**os.environ,'PYTHONPATH':str(root),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=45)
    assert r.returncode==0,r.stdout+r.stderr
    assert 'PASS COMPLETE PATH' in r.stdout and 'coherent commits 1' in r.stdout
