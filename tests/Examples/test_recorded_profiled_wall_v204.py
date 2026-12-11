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
    name='helix_motion_v204'
    d=json.loads((F/(name+'.json')).read_text());x=np.load(F/(name+'.npz'));s=d['state']
    contour=932
    layer=179
    settings=Settings.model_validate(d['manifest']['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'WARNING','background_logging':False})
    audit=Audit(settings,sys.argv[2]);mesh=trimesh.Trimesh(x['vertices'],x['faces'],process=False);p=Planner(Document(mesh,'recorded','recorded',np.zeros(3)),Machine.model_validate(d['manifest']['machine']),settings,audit)
    p.world.centers.extend(x['centers']);p.world.radii.extend(x['radii']);p.world._include_material(x['centers'],x['radii']);p.support.beads.extend(zip(x['bead_centers'],x['bead_axes'],x['bead_halves']));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    cmd=Instruction(**d['command']);p.plan.instructions.append(cmd);p.q=np.array(cmd.joints);p.current_point=np.array(cmd.point);p._context={'chunk':'chunk-002','layer':layer,'role':'wall'};p._path_index=contour;p._path_beads=[];p._target_start_normal=np.array(cmd.normal);p._retracted=d['checkpoint']['resume_pose']['retracted']
    frame=np.asarray(d['failure']['context']['chunk_frame']);meta=d['prepared_meta'];source=x['path_source']
    path=PathSegment(source,layer,'wall',meta['height'],thickness=meta['thickness'],annular_axis=None if '--unhinted' in sys.argv else tuple(meta['annular_axis']))
    mapped=MappedPath(x['path_points'],x['path_normals'],x['path_scales'],x['path_mapped_source'],x['path_thickness_scales'])
    chunk=SimpleNamespace(id='chunk-002',to_part=frame,substrate=None)
    from sn_slicer.future_access import FutureTarget,buried_target
    p._future_access_targets=tuple(FutureTarget(np.array(c['point']),c['tolerance'],c['contour']) for c in d['future_targets'])
    if '--seam' in sys.argv:
        from sn_slicer.path_arrival import closed_wall_starts
        vertex=int(sys.argv[sys.argv.index('--seam')+1]);path,mapped=next((pth,values) for i,pth,values in closed_wall_starts(path,mapped,source_vertices=[vertex]) if i==vertex)
    if '--integrated' in sys.argv:
        # Reproduce the recorded declines of earlier proposal families; the new
        # production proof runs through the actual planner without mocked physics.
        from sn_slicer import coherent_wall,independent_wall
        coherent_wall.try_coherent_wall=lambda *a:False
        coherent_wall.try_profiled_seams=lambda *a:False
        independent_wall.try_independent_wall=lambda *a:False
    if '--direct' in sys.argv:
        p._in_profiled_seam_trial=True
    if '--defer' in sys.argv:
        trial=EdgeTrial(p);p=trial.planner;p._in_edge_recovery=False;p._in_profiled_seam_trial=True;p._defer_local_access_in_complete_trial=True
    original_emit=audit.emit
    def report(stage,*args,**kwargs):
        if stage in ('profiled_wall_proof_committed','profiled_seam_declined','unhinted_profiled_wall_committed','unhinted_profiled_wall_declined','profiled_seam_committed','coherent_wall_committed','independent_profiled_wall_committed','independent_profiled_wall_declined','stationary_local_wall_proof_committed'):
            print(stage,kwargs.get('data'),flush=True)
        return original_emit(stage,*args,**kwargs)
    audit.emit=report
    print('PRE',len(p.world.centers),len(p.support.beads),flush=True)
    start=time.monotonic();area=np.pi*(p.machine.filament_diameter/2)**2
    assert p._plan_path(chunk,path,mapped,area,contour)
    actual=sum(i.extrusion for i in p.plan.instructions[1:] if i.kind=='extrude');expected=sum(s['amounts'])
    assert abs(actual/expected-1)<.05,(actual,expected)
    assert p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear
    assert buried_target(p.support.beads[len(x['bead_centers']):],p._future_access_targets) is None
    print('PASS COMPLETE PATH',time.monotonic()-start,actual,expected,'unhinted commits',p.plan.stats.get('unhinted_profiled_wall_recoveries',0),'independent commits',p.plan.stats.get('independent_profiled_wall_recoveries',0),'stationary proofs',p.plan.stats.get('stationary_local_wall_proofs',0),'beads',len(p.support.beads)-len(x['bead_centers']),flush=True);audit.close()





def test_recorded_stationary_obstruction():
    import numpy as np
    from sn_slicer.sharp_return_wall import stationary_local_proof_eligible
    from sn_slicer.config import Settings
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    d=json.loads((F/'helix_motion_v204.json').read_text()); x=np.load(F/'helix_motion_v204.npz'); s=d['state']; m=d['prepared_meta']
    assert d['failure']['context']['contour']==932 and d['failure']['context']['layer']==179
    assert d['failure']['code']=='NO_DEPOSITION_ROUTE'
    assert sum(q.get('code')=='SEGMENT_TIME_LIMIT' for q in d['declines'])==10
    assert [q['completed_strokes'] for q in d['declines'] if 'completed_strokes' in q]==[1,3]
    assert len(d['rejections'])==75 and len(x['centers'])==317720 and len(x['bead_centers'])==13991
    p=PathSegment(x['path_source'],179,'wall',m['height'],thickness=m['thickness'],annular_axis=tuple(m['annular_axis']))
    mapped=MappedPath(x['path_points'],x['path_normals'],x['path_scales'],x['path_mapped_source'],x['path_thickness_scales'])
    assert stationary_local_proof_eligible(p,mapped,np.asarray(s['points']),np.asarray(s['normals']),np.asarray(s['ends']),Settings.model_validate(d['manifest']['settings']))


def test_recorded_stationary_proof_commits(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'replay',str(tmp_path/'corrected'),'--integrated'],env={**os.environ,'PYTHONPATH':str(root),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=150)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS COMPLETE PATH' in result.stdout and 'stationary proofs 1' in result.stdout
    assert "'spindle_hint_preserved': True" in result.stdout and "'proof_completed_edges': 6" in result.stdout
