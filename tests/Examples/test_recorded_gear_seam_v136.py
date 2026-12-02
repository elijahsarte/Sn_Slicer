"""Recorded chronological gear seam and initial tilted branch arrival."""
from pathlib import Path
import os,sys,subprocess,importlib.util
import pytest
HERE=Path(__file__).resolve().parent
FIX=HERE/'fixtures'

def run(tmp_path,mode,native=False):
    args=[sys.executable,str(Path(__file__).resolve()),str(tmp_path),mode]
    if native:args.append('--native')
    result=subprocess.run(args,env={**os.environ,'PYTHONPATH':str(HERE.parents[1])+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=360)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'VERIFIED' in result.stdout

def test_recorded_gear_seam(tmp_path):run(tmp_path,'gear')
def test_recorded_upright_arrival(tmp_path):run(tmp_path,'arrival')
def test_recorded_first_three_layers(tmp_path):run(tmp_path,'fresh')
@pytest.mark.skipif(importlib.util.find_spec('rtree') is None,reason='native R-tree unavailable')
def test_recorded_gear_seam_native(tmp_path):run(tmp_path,'gear',True)

def main():
    import types, json, gzip, time, gc
    import numpy as np
    import trimesh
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
    from sn_slicer.config import Machine, Settings
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner, Instruction
    from sn_slicer.audit import PlanningError
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.support import SupportedPath
    fix=FIX/'recorded_gear_seam_v136'
    d=json.load(gzip.open(fix.with_suffix('.json.gz'),'rt'));cp=d['checkpoint'];state=d['state'];model=np.load(fix.with_suffix('.model.npz'));x=np.load(fix.with_suffix('.npz'))
    mesh=trimesh.Trimesh(model['vertices'],model['faces'],process=False)
    parent=trimesh.Trimesh(model['root_vertices'],model['root_faces'],process=False)
    mode=sys.argv[2]; n=d['root_count'] if mode in ('arrival','fresh') else d['gear_count']
    from itertools import islice
    with gzip.open(fix.with_suffix('.prefix.json.gz'),'rt') as f:prefix=[Instruction(**json.loads(line)) for line in islice(f,n)]
    settings=Settings.model_validate(d['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'parallel_slicing':False,'log_level':'WARNING'})
    audit=Audit(settings,sys.argv[1],background=False)
    p=Planner(Document(mesh,d['source'],d['sha256'],np.zeros(3)),Machine.model_validate(d['machine']),settings,audit)
    frame=np.asarray(d['chunk_frame']);parent.apply_transform(np.linalg.inv(frame)@model['root_frame'])
    chunk=SimpleNamespace(id=cp['chunk'],substrate=parent,to_part=frame)
    p._active_chunk=chunk;p._context={'chunk':chunk.id,'layer':state['layer'],'role':state['role']};p._path_index=cp['contour']
    p.plan.instructions.extend(prefix);p.q=np.asarray(prefix[-1].joints);p.current_point=np.asarray(prefix[-1].point)
    a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'))
    if mode in ('arrival','fresh'):
        ns,nb=x['root_counts'];a,r=a[:ns],r[:ns];c,axes,h=c[:nb],axes[:nb],h[:nb]
    p.world.centers.extend(a);p.world.radii.extend(r);p.world._include_material(a,r)
    p.support.beads.extend(zip(c,axes,h));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    p._path_support=p.support.frozen();t=time.perf_counter()
    print('START',ALGORITHM_REVISION,mode,n,len(a),len(c),p.q,flush=True)
    try:
        if mode=='fresh':
            from sn_slicer.chunks import Chunk
            from sn_slicer.preparation import read_paths
            cm=np.load(FIX/'recorded_arm_chunk_v136.npz');chunk=Chunk(cp['chunk'],trimesh.Trimesh(cm['vertices'],cm['faces'],process=False),frame,parent='chunk-001',support_points=cm['support'],substrate=parent)
            p._active_chunk=chunk;p._path_support=None
            all_angles=[]
            for idx,(path,mapped) in enumerate(read_paths(FIX/'recorded_arm_first_layers_v136.snpaths')):
                before=len(p.plan.instructions)
                with p.audit.scope(chunk=chunk.id,layer=path.layer,contour=idx,evaluation='toolpath'):
                    assert p._plan_path(chunk,path,mapped,np.pi*(p.machine.filament_diameter/2)**2,idx)
                extrudes=[i for i in p.plan.instructions[before:] if i.kind=='extrude'];angles=[float(np.rad2deg(np.arccos(np.clip(p.kinematics.forward(i.joints).up[2],-1,1)))) for i in extrudes];all_angles.extend(angles)
                assert extrudes,idx
                if idx<8 or idx==9:assert max(angles)<1e-4,(idx,max(angles))
                print('FRESH',idx,path.layer,'commands',len(p.plan.instructions)-before,'extrusions',len(extrudes),'max angle',max(angles,default=0),'seconds',time.perf_counter()-t,flush=True)
            assert idx==26 and path.layer==2
            print('FRESH TOTAL',len(p.plan.instructions)-n,'max tilt',max(all_angles),'upright',sum(a<1e-4 for a in all_angles),'extrusions',len(all_angles),flush=True)
        elif mode=='arrival':
            from sn_slicer.position_budget import position_budget
            arm=json.load(gzip.open(FIX/'recorded_arm_first_contour_v136.json.gz','rt'))
            with position_budget(p,float(arm['lengths'][0])):
                result=p.travel_to(np.asarray(d['arrival_point']),np.asarray(d['arrival_normal']),np.asarray(d['arrival_tangent']),False)
            pose=p.kinematics.forward(p.q);angle=float(np.rad2deg(np.arccos(np.clip(pose.up[2],-1,1))))
            print('ARRIVAL',result,'angle',angle,'q',p.q,'commands',len(p.plan.instructions)-n,'seconds',time.perf_counter()-t,flush=True)
            assert angle<1e-4,angle
            p.current_point=np.asarray(arm['points'][0]).copy();p._context.update(layer=arm['layer'],role=arm['role']);p._path_index=0
            p._field_active=arm['field_active'];p._curve=arm['curve'];p._path_beads=[];p._last_source_tangent=np.asarray(d['arrival_tangent']);p._path_support._bead_limit=arm['support_limit']
            sp=arm['supported_path'];p._supported_path=None if sp is None else SupportedPath([(np.asarray(a),np.asarray(b)) for a,b in sp['bridges']],sp['samples'],[np.asarray(v) for v in sp['anchors']])
            path=SimpleNamespace(role=arm['role'],layer=arm['layer'],widths=arm['widths'],extrusion=arm['extrusion']);mapped=SimpleNamespace(source_points=np.asarray(arm['source_points']),thickness_scales=arm['thickness_scales'])
            arrays=[np.asarray(arm[k]) for k in ('points','normals','edges','lengths','ends','strategies','physical_heights','thickness','amounts','base_amounts','source_lengths','scales')];arrays[7]=float(arm['thickness'])
            with p.audit.scope(chunk=chunk.id,layer=arm['layer'],contour=0,evaluation='toolpath'):
                assert p._execute_path_edges(chunk,path,mapped,*arrays,{int(k):v for k,v in arm['roundoff_transfers'].items()},{int(k):v for k,v in arm['recovered'].items()},0)
            extrusions=[i for i in p.plan.instructions[n:] if i.kind=='extrude'];angles=[float(np.rad2deg(np.arccos(np.clip(p.kinematics.forward(i.joints).up[2],-1,1)))) for i in extrusions]
            print('ARM CONTOUR',len(arm['ends']),'edges',len(extrusions),'extrusions','max angle',max(angles),'filament',sum(i.extrusion for i in extrusions), 'intended',sum(arm['amounts'][j-1] for j in arm['ends']),flush=True)
            assert extrusions and max(angles)<1e-4
            assert np.isclose(sum(i.extrusion for i in extrusions),sum(arm['amounts'][j-1] for j in arm['ends']),atol=1e-12,rtol=1e-8)
            assert np.allclose(p.current_point,arm['points'][arm['ends'][-1]],atol=1e-7,rtol=0)
        else:
            p._field_active=state['field_active'];p._curve=state['curve'];p._retracted=cp['resume_pose']['retracted'];p._target_start_normal=np.asarray(cp['resume_pose']['target_start_normal'])
            for name,value in cp['path_runtime'].items():
                if name in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and value is not None:value=np.asarray(value,dtype=float)
                elif name=='_field_adjustment' and value is not None:value=(np.asarray(value[0],dtype=float),np.asarray(value[1],dtype=float),value[2])
                setattr(p,name,value)
            p._path_beads=[list(item) for item in cp['beads']];p._path_support._bead_limit=state['support_limit']
            sp=state['supported_path'];p._supported_path=None if sp is None else SupportedPath([(np.asarray(a),np.asarray(b)) for a,b in sp['bridges']],sp['samples'],[np.asarray(v) for v in sp['anchors']])
            p.fallback_count=cp['fallbacks'];p._chunk_material_ranges={k:[tuple(x) for x in v] for k,v in cp.get('chunk_material_ranges',{}).items()};p._chunk_material_spans={k:tuple(tuple(x) for x in v) for k,v in cp.get('chunk_material_spans',{}).items()}
            if cp.get('quality_degradation'):p.plan.stats['quality_degradation']=dict(cp['quality_degradation'])
            path=SimpleNamespace(role=state['role'],layer=state['layer'],widths=state['widths'],extrusion=state['extrusion']);mapped=SimpleNamespace(source_points=np.asarray(state['source_points']),thickness_scales=state['thickness_scales'])
            arrays=[np.asarray(state[k]) for k in ('points','normals','edges','lengths','ends','strategies','physical_heights','thickness','amounts','base_amounts','source_lengths','scales')];arrays[7]=float(state['thickness'])
            if '--short' in sys.argv:arrays[4]=arrays[4][:cp['edge_position']+3];arrays[5]=arrays[5][:cp['edge_position']+3]
            with p.audit.scope(chunk=chunk.id,layer=state['layer'],contour=cp['contour'],evaluation='toolpath'):
                assert p._execute_path_edges(chunk,path,mapped,*arrays,{int(k):v for k,v in state['roundoff_transfers'].items()},{int(k):v for k,v in state['recovered'].items()},cp['contour'],position_start=cp['edge_position'])
            got=sum(i.extrusion for i in p.plan.instructions[n:] if i.kind=='extrude');wanted=sum(state['amounts'][j-1] for j in arrays[4][cp['edge_position']:]);print('GEAR',len(arrays[4])-cp['edge_position'],'edges',len(p.plan.instructions)-n,'commands',got,wanted,'beads',len(p.support.beads)-len(c),'seconds',time.perf_counter()-t,flush=True)
            assert np.allclose(p.current_point,state['points'][arrays[4][-1]],rtol=0,atol=1e-7)
            assert len(p.support.beads)>len(c);assert got>0 and np.isclose(got,wanted,rtol=1e-6,atol=1e-12)
            first=next(i for i in p.plan.instructions[n:] if i.kind=='extrude')
            j=arrays[4][cp['edge_position']]
            assert np.allclose(first.point,state['points'][j],rtol=0,atol=1e-10)
            assert np.isclose(first.extrusion,state['amounts'][j-1],rtol=1e-5,atol=1e-15)
            assert np.linalg.norm(p.support.beads[len(c)][2][0]*2-state['lengths'][j-1])<1e-12
            from sn_slicer.deposition_recovery import seam_overlap
            assert seam_overlap(p.support.beads[len(c)-1],p.support.beads[len(c)])
        assert p.plan.instructions[:n]==prefix
        assert np.array_equal(np.asarray(p.world.centers[:len(a)]),a) and np.array_equal(np.asarray(p.world.radii[:len(r)]),r)
        for original,values in zip((c,axes,h),zip(*p.support.beads[:len(c)])):
            assert np.array_equal(np.asarray(values),original)
        print('VERIFIED',mode,flush=True)
    finally:p.kinematics.close_numeric_workers();audit.close()

if __name__=='__main__':main()
