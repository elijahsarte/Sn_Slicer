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
    name='helix_edge_v205' if '--edge' in sys.argv else 'helix_motion_v205'
    d=json.loads((F/(name+'.json')).read_text());x=np.load(F/(name+'.npz'));s=d['state']
    contour=825
    layer=176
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
    if '--edge' in sys.argv:
        from sn_slicer.height_profile import print_height_profile
        c=d['checkpoint'];p._active_chunk=chunk;p._field_active=s['field_active'];p._curve=s['curve'];p._path_beads=c['beads'];p._path_support=p.support.frozen();p._path_support._bead_limit=s['support_limit']
        for key,val in c['path_runtime'].items():
            if key=='_field_adjustment' and val is not None:val=(np.array(val[0]),np.array(val[1]),val[2])
            elif key in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and val is not None:val=np.array(val)
            setattr(p,key,val)
        sp=s['supported_path'];p._supported_path=SupportedPath([(np.array(a),np.array(b)) for a,b in sp['bridges']],sp['samples'],[np.array(v) for v in sp['anchors']])
        pts=np.asarray(s['points']);ns=np.asarray(s['normals']);i=2;p.current_point=pts[i-1].copy();p._target_start_normal=ns[i-1].copy();
        if '--direct' in sys.argv:p._in_edge_recovery=True
        from sn_slicer import deposition_recovery as recovery
        if '--old-probe-only' in sys.argv:
            # Isolate the historical first proposal. Later policy trials were
            # recorded as exhausted in the Windows run, not mocked as motion.
            recovery.direct_profile_probe_seconds=lambda settings,count:min(3.,settings.segment_time_limit*.2)
            recovery.recovery_policies=lambda p:[]
        assert recovery.needs_rearrival(p,pts[1],pts[1]+(pts[2]-pts[1])/6,ns[1],unit(pts[2]-pts[1]),False,final=pts[2])
        from sn_slicer.future_access import local_short_targets,local_access_scope
        begin=time.monotonic();targets=local_short_targets(pts,np.asarray(s['ends']),1,settings,contour)
        print('EDGE PRE',len(p.world.centers),len(p.support.beads),'targets',len(targets),flush=True)
        with local_access_scope(p,targets):
            print_height_profile(p,pts[i-1],pts[i],ns[i-1],ns[i],unit(pts[i]-pts[i-1]),bool(s['strategies'][1]),s['amounts'][1],s['physical_heights'][i-1:i+1],s['scales'][i-1:i+1],s['thickness'])
        actual=sum(c.extrusion for c in p.plan.instructions[1:] if c.kind=='extrude');expected=s['amounts'][1]
        assert abs(actual/expected-1)<.05 and np.allclose(p.current_point,pts[i]) and p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear
        assert buried_target(p.support.beads[len(x['bead_centers']):],targets) is None
        commits=p.plan.stats.get('whole_edge_recoveries',0)
        if '--direct' not in sys.argv:assert commits==1
        print('PASS EDGE',time.monotonic()-begin,actual,expected,len(p.support.beads)-len(x['bead_centers']),'edge recovery commits',commits,flush=True);audit.close();sys.exit(0)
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
    with p.audit.deadline(120,operation="recorded_wall"):
        assert p._plan_path(chunk,path,mapped,area,contour)
    actual=sum(i.extrusion for i in p.plan.instructions[1:] if i.kind=='extrude');expected=sum(s['amounts'])
    assert abs(actual/expected-1)<.05,(actual,expected)
    assert p.world.check_pose(p.kinematics.forward(p.q),p.current_point).clear
    assert buried_target(p.support.beads[len(x['bead_centers']):],p._future_access_targets) is None
    print('PASS COMPLETE PATH',time.monotonic()-start,actual,expected,'unhinted commits',p.plan.stats.get('unhinted_profiled_wall_recoveries',0),'independent commits',p.plan.stats.get('independent_profiled_wall_recoveries',0),'stationary proofs',p.plan.stats.get('stationary_local_wall_proofs',0),'beads',len(p.support.beads)-len(x['bead_centers']),flush=True);audit.close()







def test_recorded_profiled_edge_failure():
    import numpy as np
    from sn_slicer.height_profile import height_profile_intervals
    from sn_slicer.config import Settings
    from sn_slicer.deposition_recovery import direct_profile_probe_seconds
    d=json.loads((F/'helix_edge_v205.json').read_text());x=np.load(F/'helix_edge_v205.npz');s=d['state']
    assert d['failure']['code']=='SEGMENT_TIME_LIMIT'
    assert d['failure']['context']['contour']==825 and d['failure']['context']['layer']==176
    assert d['checkpoint']['edge_position']==1 and d['checkpoint']['instructions']==24937
    assert len(x['centers'])==311196 and len(x['bead_centers'])==12215
    _,_,amounts=height_profile_intervals(s['physical_heights'][1:3],s['scales'][1:3],s['amounts'][1],s['thickness'])
    assert len(amounts)==6
    assert direct_profile_probe_seconds(Settings.model_validate(d['manifest']['settings']),len(amounts))==18.


def test_recorded_profiled_edge_commit(tmp_path):
    root=Path(__file__).resolve().parents[2]
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'replay',str(tmp_path/'corrected'),'--edge'],env={**os.environ,'PYTHONPATH':str(root),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=150)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS EDGE' in result.stdout and 'edge recovery commits 1' in result.stdout
