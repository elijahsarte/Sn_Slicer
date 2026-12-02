"""Actual prepared branch contour and full chronological instruction prefix.

The independent index option uses exhaustive AABB queries, not a replacement
production collision algorithm. No native meshing is performed in this test.
"""
import gzip,json,os,sys,time,subprocess,importlib.util,types
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
FIX=Path(__file__).parent/'fixtures'

class ExactIndex:
    def __init__(self, entries=None):
        self.boxes=[] if entries is None else [np.asarray(b) for _,b,_ in entries]
        self.array=None
    def insert(self,i,b):
        assert i==len(self.boxes); self.boxes.append(np.asarray(b));self.array=None
    def intersection(self,b):
        if self.array is None:self.array=np.asarray(self.boxes).reshape(-1,6)
        return iter(np.flatnonzero(np.all((self.array[:,:3]<=b[3:])&(self.array[:,3:]>=b[:3]),axis=1)))
    def close(self):pass

def fixture(contour):
    with gzip.open(FIX/f'branch04_contour{contour}_v127.json.gz','rt') as f:return json.load(f)

def run(contour, directory, independent):
    if independent and importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable in this prepared path replay')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    from sn_slicer import support as sm
    if independent:
        sm._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    from sn_slicer.config import Machine, Settings
    from sn_slicer.audit import Audit
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner, Instruction
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    from sn_slicer.math3d import transform_points,angle
    d=fixture(contour)
    with np.load(FIX/'branch04_model_v127.npz') as v:mesh=trimesh.Trimesh(v['vertices'],v['faces'],process=False)
    machine=Machine.model_validate(d['machine']);settings=Settings.model_validate(d['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False})
    audit=Audit(settings,directory)
    p=Planner(Document(mesh,d['source'],d['source_sha256'],np.zeros(3)),machine,settings,audit)
    start=time.perf_counter()
    try:
        prefix=SimpleNamespace(instructions=[Instruction(**i) for i in d['commands']],beads={int(k):tuple(v) for k,v in d['beads'].items()},checkpoint=d['checkpoint'])
        p._restore_prefix(prefix)
        print('RESTORED',len(p.plan.instructions),len(p.world.centers),len(p.support.beads),flush=True)
        p._context={'chunk':'chunk-002','layer':d['path']['layer'],'role':'wall'}
        path=PathSegment(**{k:np.asarray(v,dtype=float) if isinstance(v,list) and k in ('points','extrusion','widths') else v for k,v in d['path'].items()})
        mapped=MappedPath(**{k:None if v is None else np.asarray(v,dtype=float) for k,v in d['mapped'].items()})
        frame=np.asarray(d['chunk_frame']);chunk=SimpleNamespace(id='chunk-002',to_part=frame,substrate=None)
        counts=Counter()
        for obj,name in [(p.kinematics,'solve'),(p.world,'check_pose'),(p.world,'sweep'),(p.world,'_shape_nearby'),(p.world,'_nearby_many'),(p.kinematics.generic_ik,'rotary_orientation_continuation')]:
            original=getattr(obj,name)
            def observed(*args,_original=original,_name=name,**kwargs):
                counts[_name]+=1;return _original(*args,**kwargs)
            setattr(obj,name,observed)
        boundary=len(p.plan.instructions);start=time.perf_counter();t=p._plan_path(chunk,path,mapped,np.pi*(machine.filament_diameter/2)**2,contour);elapsed=time.perf_counter()-start
        new=p.plan.instructions[boundary:];extruded=[c for c in new if c.kind=='extrude']
        actual=[('rotary' if np.any(np.abs(np.asarray(c.joints)-prev)[p.kinematics.rotary]>1e-7) else 'held') for prev,c in zip([np.asarray(p.plan.instructions[boundary-1].joints)]+[np.asarray(i.joints) for i in new[:-1]],new) if c.kind=='extrude']
        assert t and extruded and all(c.extrusion>0 for c in extruded)
        assert np.linalg.norm(np.asarray(extruded[-1].point)-transform_points(frame,mapped.points[-1]))<=settings.position_tolerance
        # The mapped path is preserved. Firmware executed arc-length correction
        # can change the integral, within the ordinary 5% path-fidelity bound.
        recorded=sum(c['extrusion'] for c in d['recorded'] if c['kind']=='extrude')
        filament=sum(c.extrusion for c in extruded);assert abs(filament-recorded)<=.05*recorded
        # Independently verify actual world-space nozzle orientation and
        # source-normal alignment for the new chronological instructions.
        ups=[];normal_errors=[];tip_errors=[]
        for c in extruded:
            pose=p.kinematics.forward(c.joints);bed=pose.frames[machine.bed]
            ups.append(angle(pose.up,[0.,0.,1.]))
            normal_errors.append(angle(pose.up,bed[:3,:3]@np.asarray(c.normal)))
            tip_errors.append(float(np.linalg.norm(pose.tip-transform_points(bed,c.point))))
        result=dict(contour=contour,seconds=elapsed,commands=len(new),actual_sequence=actual,extrusion_points=[c.point for c in extruded],max_world_angle_deg=max(ups),max_normal_error_deg=max(normal_errors),max_tip_error_mm=max(tip_errors),modes=dict(Counter(c.mode for c in extruded)),actual=dict(Counter(actual)),switches=sum(a!=b for a,b in zip(actual,actual[1:])),mode_switches=sum(a.mode!=b.mode for a,b in zip(extruded,extruded[1:])),filament=filament,search_counts=dict(counts),stats=p.plan.stats)
        print('RESULT '+json.dumps(result,default=str),flush=True);return result
    finally:p.kinematics.close_numeric_workers();audit.close()

@pytest.mark.parametrize('contour',[1,177])
@pytest.mark.parametrize('independent',[True,False],ids=['independent-exact-index','native-rtree'])
def test_recorded_branch_coherence(contour,tmp_path,independent):
    if not independent:
        pytest.importorskip('rtree');pytest.importorskip('manifold3d')
    # Prefer the actual source under test even when pytest was launched with
    # a non-repository working directory.
    import sn_slicer
    env={**os.environ,'PYTHONPATH':str(Path(sn_slicer.__file__).resolve().parent.parent)+os.pathsep+os.environ.get('PYTHONPATH','')}
    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(contour),str(tmp_path)]+(['independent'] if independent else []),capture_output=True,text=True,timeout=180,env=env)
    assert result.returncode==0,result.stdout+result.stderr
    data=json.loads(next(line[7:] for line in result.stdout.splitlines() if line.startswith('RESULT ')))
    # Retain genuine actual rotary movement, not a cosmetic reclassification.
    assert data['switches']==0 and data['mode_switches']==0,data
    assert data['actual']=={'held':sum(data['actual'].values())},data
    assert data['max_world_angle_deg']<=1e-5 and data['max_normal_error_deg']<=1e-5,data
    assert data['max_tip_error_mm']<=1e-8,data

if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]),'independent' in sys.argv)
