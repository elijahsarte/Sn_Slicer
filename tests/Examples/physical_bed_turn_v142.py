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
from sn_slicer.position_budget import scaled_position_tolerance
D=json.loads((Path(__file__).parent/'fixtures/recorded_gear_timeout_v142.json').read_text());r=D[sys.argv[2]];pts,n,t=map(np.asarray,(r['points'],r['normals'],r['tangents']));q=np.array(r['initial_q']);s=Settings.model_validate(D['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING'});a=Audit(s,sys.argv[1],background=False)
try:
 p=Planner(Document(trimesh.creation.box(), 'prepared test','prepared test',np.zeros(3)),Machine.model_validate(D['machine']),s,a)
 p._context={'chunk':'prepared','layer':2,'role':'wall'};p._field_active=True;p._prefer_bed_yaw=False;p._contour_fallback=True;p._target_start_normal=n[0].copy();p.q=q.copy();p.current_point=pts[0].copy();p._path_index=7
 pose=p.kinematics.forward(q);nn=pose.frames[p.machine.bed][:3,:3].T@pose.up
 # An earlier, deliberately constructed substrate, not the original run's material.
 a0=pts[0]-.6*t[0]-s.layer_height*nn;b0=pts[-1]+.6*t[-1]-s.layer_height*nn
 p.support.add(a0,b0,nn,s.layer_height,s.line_width);p.world.deposit_many(np.array([a0]),np.array([b0]),height=s.layer_height,width=s.line_width);p.world.register_material_geometry(p.support);p._path_support=p.support.frozen()
 assert p.deposition_support.contacts(pts,np.tile(nn,(len(pts),1)),s.layer_height).all()
 for i in range(3):
  prev=p.q.copy();L=np.linalg.norm(pts[i+1]-pts[i]);amount=L*s.layer_height*s.line_width/(np.pi*(p.machine.filament_diameter/2)**2)
  p.print_segment(pts[i+1],n[i+1],t[i],True,amount)
  new=p.plan.instructions[-1];print('command',i,new.mode,p.q-prev,new.extrusion,flush=True)
  assert new.kind=='extrude' and new.mode=='rotary';expected=np.flatnonzero(p.kinematics.rotary&(abs(np.asarray(r['candidate_qs'][i])-prev)>1e-7)); assert len(expected)==1 and expected[0] in (3,4,5);assert np.flatnonzero(p.kinematics.rotary&(abs(p.q-prev)>1e-7)).tolist()==expected.tolist();assert abs(new.extrusion/amount-1)<.05;np.testing.assert_allclose(p.current_point,pts[i+1],atol=1e-9);assert not p._contour_fallback
  for j in np.linspace(0,1,9):np.testing.assert_allclose(p.kinematics.forward(prev+j*(p.q-prev)).up,[0,0,1],atol=1e-8)
 assert len(p.support.beads)>1
 print('PHYSICAL PITCH COMMANDS VERIFIED',flush=True)
finally:a.close()
