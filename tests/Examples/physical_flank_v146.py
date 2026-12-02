"""Subprocess physical integration: real FK, planner, sweep and material contact.
Synthetic earlier substrate is deliberately not represented as the recorded
chronological prefix. Only the optional native spatial index is substituted
with an exact inclusive AABB implementation when unavailable.
"""
import importlib.util,sys,types,json
from pathlib import Path
import numpy as np,trimesh
if importlib.util.find_spec('manifold3d') is None:
    m=types.ModuleType('manifold3d')
    class Unavailable:
        def __init__(self,*a,**kw):raise RuntimeError('Native geometry must not be used by this prepared-motion test')
    m.Manifold=m.Mesh64=m.Mesh=m.CrossSection=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
from sn_slicer import support
class ExactIndex:
    def __init__(self,entries=None):self.a=[] if entries is None else [tuple(b) for _,b,_ in entries]
    def insert(self,i,b):assert i==len(self.a);self.a.append(tuple(b))
    def intersection(self,b):
        a=np.asarray(self.a).reshape(-1,6);b=np.asarray(b);return iter(np.flatnonzero(np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1)).tolist())
    def close(self):pass
if importlib.util.find_spec('rtree') is None:support._new_spatial_index=ExactIndex
from sn_slicer.audit import Audit
from sn_slicer.config import Machine,Settings
from sn_slicer.planner import Planner
from sn_slicer.geometry import Document
from sn_slicer.math3d import unit
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.facet_smoothing import propose,flank_errors
from sn_slicer.annular_motion import spindle_seeds
from sn_slicer.math3d import transform_points
from types import SimpleNamespace as NS
FIX=Path(__file__).parent/'fixtures';manifest=json.loads((FIX/'recorded_flank_v146.json').read_text());A=np.load(FIX/'recorded_annular_v143.npz');B=np.load(FIX/'recorded_flank_v146.npz');T=B['frame'];mesh=trimesh.Trimesh(A['vertices'],A['faces'],process=False);s=Settings.model_validate(manifest['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':True,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'DEBUG'});a=Audit(s,sys.argv[1],background=False)
try:
 stages=[]
 oldemit=a.emit
 def em(stage,*args,**kwargs):
  stages.append(stage)
  if stage in ("facet_smoothing_candidate","facet_smoothing_declined","facet_smoothing_accepted","edge_recovery_trial_rejected"):print(stage,kwargs.get("data"),flush=True)
  return oldemit(stage,*args,**kwargs)
 a.emit=em
 p=Planner(Document(mesh,'prepared test','prepared test',np.zeros(3)),Machine.model_validate(manifest['machine']),s,a)
 path=PathSegment(B['source'][:3],int(B['layer']),'wall',float(B['height']),thickness=float(B['thickness']),annular_axis=tuple(B['axis']))
 mapped=MappedPath(B['points'][:3],B['normals'][:3],B['scales'][:3],B['source'][:3],B['heights'][:3])
 c,v,w=propose(path,mapped,mesh,T,s);pts=transform_points(T,v.points);nn=v.normals@T[:3,:3].T;h=v.thickness_scales*c.thickness
 print('path',pts,nn,h,flush=True)
 chunk=NS(id='prepared',to_part=T,substrate=None);p._active_chunk=chunk;p._context={'chunk':chunk.id,'layer':path.layer,'role':'wall'}
 entry,axis,delta=next(spindle_seeds(p.kinematics,pts,nn,p.q,s,a,axis_hint=T[:3,:3]@B['axis']));p.q=entry.pose.q.copy();p.current_point=pts[0].copy();p._target_start_normal=nn[0].copy();p._path_index=0
 print('entry',p.q,'axis',axis,flush=True)
 for i in range(len(pts)-1):
  n=unit(nn[i]+nn[i+1]);height=max(h[i],h[i+1]);start=pts[i]-height*n;end=pts[i+1]-height*n
  p.support.add(start,end,n,height,s.line_width);p.world.deposit_many(np.array([start]),np.array([end]),height=height,width=s.line_width)
 p.world.register_material_geometry(p.support);p._path_support=p.support.frozen();count=len(p.support.beads)
 print('contact',p.deposition_support.contacts(pts,nn,h),flush=True)
 ok=p._plan_path(chunk,path,mapped,np.pi*(p.machine.filament_diameter/2)**2,0)
 errors=flank_errors(p.support.beads[count:],w,s.chord_tolerance)
 assert ok and 'facet_smoothing_accepted' in stages and errors is not None
 assert max(errors)<0.001 and max(errors)<w[0].original_error/50
 assert len(p.support.beads)>count and len(p.plan.instructions)>0
 angles=[np.degrees(np.arccos(np.clip(p.kinematics.forward(np.asarray(i.joints)).up[2],-1,1))) for i in p.plan.instructions if i.kind=='extrude']
 print('Executed nozzle world inclination range',min(angles),max(angles),flush=True)
 print('Actual plane errors',errors,'previous nominal',w[0].original_error,'beads',len(p.support.beads)-count,'instructions',len(p.plan.instructions),flush=True)
finally:a.close()
