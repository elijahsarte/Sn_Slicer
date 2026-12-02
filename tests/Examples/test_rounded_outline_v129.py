"""Recorded first curved outline above a completed rectangular substrate.

The recorded v128 prefix is restored without fabricating native geometry.
The independent-index replay uses exact AABB queries for candidate retrieval.
"""
import gzip,json,sys,os,time,subprocess,importlib.util,types
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
import pytest
import trimesh
from test_branch_coherence_v127 import ExactIndex
FIX=Path(__file__).parent/'fixtures'/'stress15_06_rounded_v129'

def run(directory,independent):
    if independent and importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable in this prepared path replay')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    from sn_slicer import support
    if independent:
        support._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    from sn_slicer.config import Machine,Settings
    from sn_slicer.audit import Audit
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner,Instruction
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    from sn_slicer.math3d import angle, transform_points
    from sn_slicer.contours import classify_contour
    d=json.load(gzip.open(str(FIX)+'.json.gz','rt'))
    with np.load(str(FIX)+'.npz') as v:
        mesh=trimesh.Trimesh(v['vertices'],v['faces'],process=False)
        pts=v['points']; normals=v['normals']; page={k:v[k] for k in ['centers','radii','bead_centers','bead_axes','bead_halves']}
    page.update(sphere_start=0,bead_start=0,complete_geometry=True)
    machine=Machine.model_validate(d['machine']); settings=Settings.model_validate(d['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False})
    audit=Audit(settings,directory); p=Planner(Document(mesh,d['source'],d['sha256'],np.zeros(3)),machine,settings,audit)
    try:
        prefix=SimpleNamespace(instructions=[Instruction(**i) for i in d['commands']],beads={int(k):tuple(v) for k,v in d['beads'].items()},checkpoint=d['checkpoint'],material_pages=[page])
        assert p._restore_material_pages(prefix)
        p._context={'chunk':'chunk-001','layer':10,'role':'wall'}
        classification=classify_contour(pts,settings.intent,settings.chord_tolerance,settings.smoothing,settings.smoothing_length)
        assert classification.curved and classification.segment_rotary.all()
        path=PathSegment(pts,10,'wall',float(pts[0,2]));mapped=MappedPath(pts,normals,np.ones(len(pts)),pts)
        chunk=SimpleNamespace(id='chunk-001',to_part=np.asarray(d['context']['chunk_frame']),substrate=None)
        counts=Counter()
        for obj,name in [(p.kinematics,'solve'),(p.world,'check_pose'),(p.world,'sweep'),(p.world,'_shape_nearby'),(p.world,'_nearby_many'),(p.kinematics.generic_ik,'rotary_orientation_continuation'),(p.kinematics.generic_ik,'affine_continuation')]:
            original=getattr(obj,name)
            def observed(*args,_original=original,_name=name,**kwargs):
                counts[_name]+=1;return _original(*args,**kwargs)
            setattr(obj,name,observed)
        boundary=len(p.plan.instructions);begin=time.perf_counter()
        assert p._plan_path(chunk,path,mapped,np.pi*(machine.filament_diameter/2)**2,920)
        elapsed=time.perf_counter()-begin
        new=p.plan.instructions[boundary:];extruded=[c for c in new if c.kind=='extrude']
        moves=[];yaw=[];simultaneous=[];last=np.asarray(p.plan.instructions[boundary-1].joints);errors=[];normal_errors=[];ups=[]
        for c in new:
            q=np.asarray(c.joints)
            if c.kind=='extrude':
                moves.append(bool(np.any(abs(q-last)[p.kinematics.rotary]>1e-7)))
                yaw.append(float(np.sum(abs(q-last)[p.kinematics.rotary])))
                simultaneous.append(bool(moves[-1] and np.any(abs(q-last)[~p.kinematics.rotary]>1e-7)))
                pose=p.kinematics.forward(q); bed=pose.frames[machine.bed]
                errors.append(float(np.linalg.norm(pose.tip-transform_points(bed,c.point))))
                ups.append(angle(pose.up,[0.,0.,1.]));normal_errors.append(angle(pose.up,bed[:3,:3]@np.asarray(c.normal)))
            last=q
        assert extruded and np.linalg.norm(extruded[-1].point-pts[-1])<=settings.position_tolerance
        expected=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()*settings.layer_height*settings.line_width/(np.pi*(machine.filament_diameter/2)**2)
        actual=sum(c.extrusion for c in extruded)
        assert abs(actual-expected)<=.05*expected
        result=dict(seconds=elapsed,commands=len(new),extrusions=len(extruded),actual_rotary=sum(moves),rotary_fraction=sum(moves)/len(moves),rotary_degrees=sum(yaw),simultaneous=sum(simultaneous),mode_counts=dict(Counter(c.mode for c in extruded)),search_counts=dict(counts),max_tip_error=max(errors),max_normal_error=max(normal_errors),max_world_angle=max(ups),extrusion=actual,expected=expected,stats=p.plan.stats)
        print('RESULT '+json.dumps(result,default=str),flush=True)
        if 'baseline' not in sys.argv:
            assert result['rotary_fraction']>=.95 and result['simultaneous']>=.95*len(moves),result
            assert result['max_tip_error']<1e-7 and result['max_normal_error']<=1e-5 and result['max_world_angle']<=1e-5,result
        return result
    finally:p.kinematics.close_numeric_workers();audit.close()

@pytest.mark.parametrize('independent',[True,False],ids=['independent-exact-index','native-rtree'])
def test_recorded_rounded_outline_rotates_with_affine_carriage(tmp_path,independent):
    if not independent:
        pytest.importorskip('rtree');pytest.importorskip('manifold3d')
    import sn_slicer
    env={**os.environ,'PYTHONPATH':str(Path(sn_slicer.__file__).resolve().parent.parent)+os.pathsep+os.environ.get('PYTHONPATH','')}
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path)]+(['independent'] if independent else []),capture_output=True,text=True,timeout=240,env=env)
    assert result.returncode==0,result.stdout+result.stderr

if __name__=='__main__':run(Path(sys.argv[1]),'independent' in sys.argv)
