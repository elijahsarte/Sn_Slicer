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
    name='helix_motion_v203'
    d=json.loads((F/(name+'.json')).read_text());x=np.load(F/(name+'.npz'));s=d['state']
    contour=1921
    layer=237
    settings=Settings.model_validate(d['manifest']['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'WARNING','background_logging':False})
    audit=Audit(settings,sys.argv[2]);mesh=trimesh.Trimesh(x['vertices'],x['faces'],process=False);p=Planner(Document(mesh,'recorded','recorded',np.zeros(3)),Machine.model_validate(d['manifest']['machine']),settings,audit)
    p.world.centers.extend(x['centers']);p.world.radii.extend(x['radii']);p.world._include_material(x['centers'],x['radii']);p.support.beads.extend(zip(x['bead_centers'],x['bead_axes'],x['bead_halves']));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    cmd=Instruction(**d['command']);p.plan.instructions.append(cmd);p.q=np.array(cmd.joints);p.current_point=np.array(cmd.point);p._context={'chunk':'chunk-002','layer':layer,'role':'wall'};p._path_index=contour;p._path_beads=[];p._target_start_normal=np.array(cmd.normal);p._retracted=d['checkpoint']['resume_pose']['retracted']
    frame=np.asarray(d['failure']['context']['chunk_frame']);meta=d['prepared_meta'];source=x['path_source']
    path=PathSegment(source,layer,'wall',meta['height'],thickness=meta['thickness'],annular_axis=None)
    mapped=MappedPath(x['path_points'],x['path_normals'],x['path_scales'],x['path_mapped_source'],x['path_thickness_scales'])
    chunk=SimpleNamespace(id='chunk-002',to_part=frame,substrate=None)
    from sn_slicer import future_access
    p._future_access_targets=tuple(future_access.FutureTarget(np.asarray(t["point"]),t["tolerance"],t["contour"]) for t in d["future_targets"])
    if "--without-local-screen" in sys.argv:
        future_access.local_short_targets=lambda *a,**kw: ()
    from sn_slicer.path_arrival import closed_wall_starts
    if '--list' in sys.argv:
        print([(v,len(m.points)) for v,pth,m in closed_wall_starts(path,mapped)]);sys.exit()
    if '--seam' in sys.argv:
        v=int(sys.argv[sys.argv.index('--seam')+1]);path,mapped=next((pth,m) for i,pth,m in closed_wall_starts(path,mapped,source_vertices=[v]) if i==v)
    if '--reverse' in sys.argv:
        path=replace(path,points=path.points[::-1].copy())
        mapped=replace(mapped,points=mapped.points[::-1].copy(),normals=mapped.normals[::-1].copy(),source_points=mapped.source_points[::-1].copy(),volume_scales=mapped.volume_scales[::-1].copy(),thickness_scales=mapped.thickness_scales[::-1].copy())
    from sn_slicer import sharp_return_wall
    if '--short-proof' in sys.argv:
        # Exercise deadline renewal without changing physical predicates.
        # Deliberately shorter than the observed matched direct proof.
        sharp_return_wall.whole_wall_allowances=lambda settings: (12.,30.)
    if '--baseline' in sys.argv:
        sharp_return_wall.WallProofProgress.__call__=lambda self,audit: None
    if '--forward-only' in sys.argv:
        original=sharp_return_wall.sharp_return_traversals
        sharp_return_wall.sharp_return_traversals=lambda *args: (x for x in original(*args) if not x[1])
    if '--forced-strict-timeouts' in sys.argv:
        # Exercise the exact production recovery dispatch with the two timeout
        # outcomes recorded in the source run. No motion predicates are mocked
        # during the final chronological proof.
        original_impl=Planner._plan_path_impl
        def timed_out_strict(self,*args,**kwargs):
            if getattr(self,'_in_profiled_seam_trial',False) and not getattr(self,'_defer_local_access_in_complete_trial',False):
                remaining=self.audit._deadline-time.monotonic()
                print('FORCED STRICT TIMEOUT',remaining,flush=True)
                assert 0 < remaining <= 30.001
                raise PlanningError('SEGMENT_TIME_LIMIT','Recorded strict trial timeout')
            return original_impl(self,*args,**kwargs)
        Planner._plan_path_impl=timed_out_strict
    p._in_profiled_seam_trial='--integrated' not in sys.argv
    p._defer_local_access_in_complete_trial='--defer' in sys.argv
    # Replay the ordinary deposition family that committed the trapping stroke.
    original_emit=audit.emit
    events=[]
    def report(stage,*args,**kwargs):
        if stage in ('sharp_return_seam_committed','sharp_return_proof_progress'):print('RECOVERY',stage,kwargs.get('data'),flush=True)
        if stage=='local_future_access_declined':
            events.append(kwargs.get('data'));print(stage,kwargs.get('data'),flush=True)
        return original_emit(stage,*args,**kwargs)
    audit.emit=report
    print('PRE',len(p.world.centers),len(p.support.beads),flush=True)
    if '--defer' in sys.argv:
        trial=EdgeTrial(p);p=trial.planner;p._in_edge_recovery=False;p._in_profiled_seam_trial=True;p._defer_local_access_in_complete_trial=True
    start=time.monotonic();area=np.pi*(p.machine.filament_diameter/2)**2
    try:
        assert p._plan_path(chunk,path,mapped,area,contour)
        actual=sum(i.extrusion for i in p.plan.instructions[1:] if i.kind=='extrude');expected=sum(s['amounts'])
        assert abs(actual/expected-1)<.05,(actual,expected)
        assert p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear
        assert future_access.buried_target(p.support.beads[len(x["bead_centers"]):],p._future_access_targets) is None
        print('PASS COMPLETE PATH',time.monotonic()-start,actual,expected,'local rejects',len(events),'sharp return commits',p.plan.stats.get('sharp_return_seam_recoveries',0),'beads',len(p.support.beads)-len(x['bead_centers']),flush=True)
    except PlanningError as exc:
        print('FAILED',time.monotonic()-start,exc.code,str(exc),'local rejects',len(events),flush=True);raise
    finally:audit.close()








def test_recorded_repeated_wall_timeout():
    import numpy as np
    d=json.loads((F/'helix_motion_v203.json').read_text());x=np.load(F/'helix_motion_v203.npz')
    assert d['failure']['context']['contour']==1921 and d['failure']['context']['layer']==237
    assert d['failure']['code']=='NO_DEPOSITION_ROUTE'
    assert len(d['declines'])==5 and all(v['code']=='SEGMENT_TIME_LIMIT' for v in d['declines'])
    assert d['declines'][-1]['source_vertex']==0
    assert len(x['centers'])==399217 and len(x['bead_centers'])==37262
    assert len(d['future_targets'])==3
    assert len(d['rejections'])==80


def test_recorded_progress_proof_commits(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'replay',str(tmp_path/'corrected'),'--integrated','--forced-strict-timeouts','--short-proof'],env={**os.environ,'PYTHONPATH':str(root),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=150)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS COMPLETE PATH' in result.stdout and 'sharp return commits 1' in result.stdout
    # Physical replay is allowed to finish before a deadline extension on
    # faster machines. Deterministic deadline tests separately require renewal.
    import re
    assert int(re.search(r"'proof_completed_edges': (\d+)",result.stdout).group(1)) > 0
    assert "'deferred_local_advisory': True" in result.stdout
