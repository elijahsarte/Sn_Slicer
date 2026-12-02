import sys,types,importlib.util
from pathlib import Path
import numpy as np,trimesh
if importlib.util.find_spec('manifold3d') is None:
 m=types.ModuleType('manifold3d');m.Manifold=m.Mesh64=m.Mesh=type('Unavailable',(),{});m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
sys.path.insert(0,str(Path.cwd()/'tests/Examples'))
from test_branch_coherence_v127 import ExactIndex
from sn_slicer import support
support._new_spatial_index=ExactIndex
trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
from sn_slicer.audit import Audit
from sn_slicer.config import default_machine,Settings
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.kinematics import Candidate
from sn_slicer.quality import pose_quality
factor=float(sys.argv[2]) if len(sys.argv)>2 else .025
s=Settings(record_state=False,record_replay=False,log_steps=False,visual_enabled=False,segment_position_tolerance_factor=factor)
a=Audit(s,sys.argv[1],background=False)
p=Planner(Document(trimesh.creation.box(),'synthetic','synthetic',np.zeros(3)),default_machine(),s,a)
try:
 n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);p.q[:3]=[-1.,0.,.4];p.current_point=p.q[:3].copy();p._target_start_normal=n;p._context={'chunk':'test','layer':0,'role':'wall'};p._path_support=p.support.frozen()
 target=np.array([0.,0.,.4]);q=p.q.copy();q[0]=.8*factor;pose=p.kinematics.forward(q);c=Candidate(pose,pose_quality(p.kinematics,pose,target,p.q),.8*factor,0.,0.,False)
 area=np.pi*(p.machine.filament_diameter/2)**2
 with a.deadline(20.):p._print_segment(target,n,t,False,.4*.45/area,0,{'remaining':96,'forced_options':[c],'spatial_attempted':True})
 print('first',p._actual_point(),p.current_point,len(p._path_beads),len(p.support.beads),flush=True)
 assert np.linalg.norm(p._actual_point()-target)>.7*factor
 prefix=list(p.plan.instructions);centers=np.array(p.world.centers);beads=len(p.support.beads)
 end=np.array([.01464,0.,.4]);p.print_segment(end,n,t,False,.01464*.4*.45/area)
 print('second',p._actual_point(),p.current_point,p.plan.stats,flush=True)
 assert p.plan.stats['scaled_seam_recoveries']==1
 assert p.plan.instructions[:len(prefix)]==prefix and np.array_equal(np.asarray(p.world.centers[:len(centers)]),centers)
 assert len(p.support.beads)>beads and np.linalg.norm(p._actual_point()-end)<=factor*.01464+1e-10
 assert abs(sum(c.extrusion for c in p.plan.instructions[len(prefix):] if c.kind=='extrude')-.01464*.4*.45/area)<1e-9
 print('SEAM VERIFIED')
finally:p.kinematics.close_numeric_workers();a.close()
