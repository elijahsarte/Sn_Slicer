"""Replay a short curved deposition against the actual chronological material state."""
from pathlib import Path
import sys,os,subprocess,importlib.util
import pytest
HERE=Path(__file__).resolve().parent
FIX=HERE/'fixtures'
@pytest.mark.parametrize('version',[7,8])
def test_recorded_rotary_physical_continuation(tmp_path,version):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),str(version)],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'PHYSICAL EDGE VERIFIED' in run.stdout

@pytest.mark.parametrize('version',[7,8])
def test_closed_row_shortcut_preserves_hole_and_material(tmp_path,version):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),str(version),'--rows'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'ROW PHYSICS VERIFIED' in run.stdout

@pytest.mark.skipif(importlib.util.find_spec('rtree') is None,reason='native R-tree unavailable')
def test_recorded_rotary_physical_native(tmp_path):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),'8','--native'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'PHYSICAL EDGE VERIFIED' in run.stdout

def test_rectangle_base_shortcut_copies_full_layers(tmp_path):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),'8','--block'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=100)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'BLOCK PHYSICS VERIFIED' in run.stdout

def main():
    import types,json,gzip,time,numpy as np,trimesh
    from scipy.spatial import cKDTree
    from types import SimpleNamespace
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
    if '--native' not in sys.argv:
        support._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings,Machine
    from sn_slicer.planner import Planner,Instruction
    from sn_slicer.geometry import Document
    from sn_slicer.support import SupportedPath
    f=Path(sys.argv[sys.argv.index('--record')+1]) if '--record' in sys.argv else FIX/'recorded_rotary_refinement_v134';d=json.loads(f.with_suffix('.json').read_text());cp=d['checkpoint'];state=d['path_state'];version=int(sys.argv[2]);target=d['target']
    if '--block' in sys.argv:
        return block_physics(d,version,sys.argv[1])
    if '--rows' in sys.argv:
        return row_physics(d,version,sys.argv[1])
    x=np.load(f.with_suffix('.npz'));a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'))
    model=np.load(FIX/'recorded_root_section_v134.npz');mesh=trimesh.Trimesh(vertices=model['vertices'],faces=model['faces'],process=False)
    prefix=[Instruction(**i) for i in json.load(gzip.open(f.with_suffix('.prefix.json.gz'),'rt'))]
    settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':version,'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING'})
    audit=Audit(settings,sys.argv[1],background=False);p=Planner(Document(mesh,'recorded section','recorded section',np.zeros(3)),Machine.model_validate(d['machine']),settings,audit)
    chunk=SimpleNamespace(id=cp['chunk'],substrate=None,to_part=np.eye(4));p._context={'chunk':chunk.id,'layer':state['layer'],'role':state['role']};p._active_chunk=chunk;p._path_index=cp['contour']
    p.plan.instructions.extend(prefix);p.q=np.asarray(prefix[-1].joints);p.current_point=np.asarray(prefix[-1].point)
    p.world.centers.extend(a);p.world.radii.extend(r);p.world._include_material(a,r);p.support.beads.extend(zip(c,axes,h));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    p._field_active=state['field_active'];p._curve=state['curve'];p._retracted=cp['resume_pose']['retracted'];p._target_start_normal=np.asarray(cp['resume_pose']['target_start_normal'])
    for name,value in cp['path_runtime'].items():
        if name in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and value is not None:value=np.asarray(value,dtype=float)
        setattr(p,name,value)
    p._path_beads=d['path_beads'];p._path_support=p.support.frozen();p._path_support._bead_limit=state['support_limit'];p._supported_path=SupportedPath([],state['supported_path']['samples'],[]);p.fallback_count=cp['fallbacks']
    path=SimpleNamespace(role=state['role'],layer=state['layer'],widths=state['widths'],extrusion=state['extrusion']);mapped=SimpleNamespace(source_points=np.asarray(state['source_points']),thickness_scales=state['thickness_scales'])
    arrays=[np.asarray(state[k]) for k in ('points','normals','edges','lengths','ends','strategies','physical_heights','thickness','amounts','base_amounts','source_lengths','scales')];arrays[7]=float(state['thickness']);pos=cp['edge_position'];arrays[4]=arrays[4][:pos+1];arrays[5]=arrays[5][:pos+1]
    q0=p.q.copy();n=len(prefix);t=time.perf_counter()
    try:
        with p.audit.scope(chunk=chunk.id,layer=state['layer'],contour=cp['contour'],evaluation='toolpath'):
            assert p._execute_path_edges(chunk,path,mapped,*arrays,{int(k):v for k,v in state['roundoff_transfers'].items()},{int(k):v for k,v in state['recovered'].items()},cp['contour'],position_start=pos)
    finally:p.kinematics.close_numeric_workers();audit.close()
    result=p.plan.instructions[n:];extrude=[i for i in result if i.kind=='extrude'];expected=state['amounts'][state['ends'][pos]-1];actual=sum(i.extrusion for i in extrude)
    print('PHYSICAL',version,'seconds',time.perf_counter()-t,'commands',len(result),'extrusion',actual,'expected',expected,'modes',[i.mode for i in extrude],'delta',p.q-q0,flush=True)
    assert p.plan.instructions[:n]==prefix and np.array_equal(np.asarray(p.world.centers[:len(a)]),a) and len(p.support.beads)>len(c)
    assert np.allclose(p.current_point,target['point'],atol=1e-8,rtol=0) and np.isclose(actual,expected,rtol=.005,atol=1e-10)
    if version==7:assert all(i.mode=='planar_fallback' for i in extrude)
    else:assert any(i.mode=='rotary' for i in extrude) and np.any(np.abs(p.q[p.kinematics.rotary]-q0[p.kinematics.rotary])>1e-7)
    print('PHYSICAL EDGE VERIFIED',flush=True)
def row_physics(d,version,directory):
    import numpy as np,trimesh
    from types import SimpleNamespace
    from shapely.geometry import box,Point,LineString
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings,Machine
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    from sn_slicer.section_interpolation import raster_rows
    from sn_slicer.math3d import resample
    settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':version,'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING','segment_length':.25})
    mesh=trimesh.creation.box([12,10,.8]);mesh.apply_translation([0,0,.4]);machine=Machine.model_validate(d['machine']);audit=Audit(settings,directory,background=False)
    p=Planner(Document(mesh,'closed test region','closed test region',np.zeros(3)),machine,settings,audit);chunk=SimpleNamespace(id='test',substrate=None,to_part=np.eye(4));p._context['chunk']=chunk.id
    area=np.pi*(machine.filament_diameter/2)**2;hole=Point(0,0).buffer(1.5);region=box(-6,-5,6,5).difference(hole);region=region.buffer(-settings.line_width/2)
    rows=raster_rows(region,[0.],True)[0];assert len(rows)==2
    expected=sum(LineString(r).length for r in rows)*settings.line_width*.4*2/area
    i=0
    import time
    t0=time.perf_counter()
    try:
        for layer in range(2):
            for r in rows:
                z=(layer+1)*.4;points=resample(np.c_[r,np.full(len(r),z)],settings.segment_length);path=PathSegment(points,layer,'solid',z,thickness=.4);mapped=MappedPath(points,np.tile([0.,0.,1.],(len(points),1)),np.ones(len(points)),points)
                n=len(p.plan.instructions);assert p._plan_path(chunk,path,mapped,area,i);i+=1
                commands=p.plan.instructions[n:];start=np.array(points[0]);previous=start.copy()
                for cmd in commands:
                    if cmd.kind=='extrude':
                        assert cmd.mode=='conventional'
                        assert LineString([previous[:2],cmd.point[:2]]).intersection(hole).length==0
                    previous=np.asarray(cmd.point)
    finally:p.kinematics.close_numeric_workers();audit.close()
    ext=[i for i in p.plan.instructions if i.kind=='extrude'];actual=sum(c.extrusion for c in ext)
    print('ROW PHYSICS',version,len(ext),'extrusions',actual,'expected',expected,'total commands',len(p.plan.instructions),'seconds',time.perf_counter()-t0,flush=True)
    assert np.isclose(actual,expected,rtol=1e-8,atol=1e-9)
    if version==8:assert len(ext)==4
    else:assert len(ext)>4
    print('ROW PHYSICS VERIFIED',flush=True)

def block_physics(d,version,directory):
    import numpy as np,trimesh
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings,Machine
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    from sn_slicer.chunks import Chunk
    from sn_slicer.preparation import chunk_paths
    from sn_slicer.homogeneity import leading_region
    from sn_slicer.instruction_shortcuts import PathCursor,InstructionShortcuts
    settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':version,'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING','adaptive_gap_fill':False,'solid_layers':0,'walls':1})
    mesh=trimesh.creation.box([6,4,4]);mesh.apply_translation([0,0,2]);machine=Machine.model_validate(d['machine']);audit=Audit(settings,directory,background=False)
    p=Planner(Document(mesh,'rectangle','rectangle',np.zeros(3)),machine,settings,audit);chunk=Chunk('test',mesh,np.eye(4),classification={'field':False});chunk.homogeneity=leading_region(mesh,settings,audit);p._context['chunk']=chunk.id;p._active_chunk=chunk
    area=np.pi*(machine.filament_diameter/2)**2;cursor=PathCursor(chunk_paths(chunk,settings,audit));short=InstructionShortcuts(p,chunk);blocks=[]
    try:
        for item in cursor:
            result=short.try_copy(item,cursor)
            if result is not None:
                blocks.append(result.path_block);continue
            index,(path,mapped)=item
            short.observe(index,path,mapped)
            assert p._plan_path(chunk,path,mapped,area,index)
            short.observed_beads(True)
    finally:p.kinematics.close_numeric_workers();audit.close()
    layers={c.layer for c in p.plan.instructions if c.kind=='extrude'}
    print('BLOCK',version,'layers',sorted(layers),'blocks',blocks,'stats',p.plan.stats,flush=True)
    assert layers==set(range(10)) and blocks and p.plan.stats['shortcut_layers']>=8
    assert len(p.support.beads)>0 and p.world.has_material_geometry()
    print('BLOCK PHYSICS VERIFIED',flush=True)

if __name__=='__main__':main()
