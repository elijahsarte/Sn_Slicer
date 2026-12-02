"""Hydrate the recorded live state and directly execute the ordinary contour loop, without resume APIs.

The local native R-tree variant is mandatory when that dependency is installed.
The independent index variant makes the same inclusive AABB queries, but does not
claim native worker/geometry equivalence. The captured parent surface is the
recorded original core clipped at the recorded staging plane, not a new model.
"""
from pathlib import Path
import os, sys, subprocess, importlib.util
import pytest

HERE=Path(__file__).resolve().parent
FIX=HERE/'fixtures'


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
    old=FIX/'stress15_06_deadend_v129'
    witness=json.load(gzip.open(old.with_suffix('.json.gz'),'rt')); manifest=witness['manifest'];cp=witness['checkpoint'];state=next(e['data'] for e in witness['events'] if e['stage']=='resume_path_state')
    model=np.load(old.with_suffix('.model.npz'));mesh=trimesh.Trimesh(model['vertices'],model['faces'],process=False)
    x=np.load(old.with_suffix('.npz'));a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'))
    if '--earlier' in sys.argv:
        cp=json.loads((FIX/'stress15_06_live_earlier_v131.json').read_text())
        a,r=a[:cp['recorded_sphere_count']],r[:cp['recorded_sphere_count']]
        c,axes,h=c[:cp['recorded_bead_count']],axes[:cp['recorded_bead_count']],h[:cp['recorded_bead_count']]
    full=json.load(gzip.open(FIX/'stress15_06_resume_full_prefix_v131.json.gz','rt'))
    prefix=[Instruction(**i) for i in full['instructions'][:cp['instructions']]]
    beads=full['beads'];del full;gc.collect()
    assert len(prefix)==cp['instructions']
    # Use the recorded full-state settings including the original tolerances.
    # No new geometry workers are needed to continue this prepared path.
    # Logging is disabled equally in both versions to isolate motion planning.
    settings=Settings.model_validate(manifest['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING'})
    factor=float(sys.argv[sys.argv.index('--factor')+1]) if '--factor' in sys.argv else 0.
    settings=settings.model_copy(update={'segment_position_tolerance_factor':factor})
    audit=Audit(settings,sys.argv[1],background=False)
    p=Planner(Document(mesh,manifest['source'],manifest['source_sha256'],np.zeros(3)),Machine.model_validate(manifest['machine']),settings,audit)
    parent=np.load(FIX/'stress15_06_resume_parent_v131.npz');parent_mesh=trimesh.Trimesh(parent['vertices'],parent['faces'],process=False)
    chunk=SimpleNamespace(id=cp['chunk'],substrate=parent_mesh,to_part=parent['to_part'])
    p._context={'chunk':chunk.id,'layer':state['layer'],'role':state['role']};p._active_chunk=chunk;p._path_index=cp['contour']
    p.plan.instructions.extend(prefix);p.q=np.asarray(prefix[-1].joints);p.current_point=np.asarray(prefix[-1].point)
    p.world.centers.extend(a);p.world.radii.extend(r);p.world._include_material(a,r)
    p.support.beads.extend(zip(c,axes,h));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    p._field_active=state['field_active'];p._curve=state['curve'];p._retracted=cp['resume_pose']['retracted'];p._target_start_normal=np.asarray(cp['resume_pose']['target_start_normal'])
    for name,value in cp['path_runtime'].items():
        if name in ('_fallback_anchor','_fallback_tangent','_last_source_tangent') and value is not None:value=np.asarray(value,dtype=float)
        elif name=='_field_adjustment' and value is not None:value=(np.asarray(value[0],dtype=float),np.asarray(value[1],dtype=float),value[2])
        setattr(p,name,value)
    p._path_beads=[list(item) for item in beads if state['path_begin']<=item[0]<len(prefix)]
    p._path_support=p.support.frozen();p._path_support._bead_limit=state['support_limit']
    sp=state['supported_path'];p._supported_path=None if sp is None else SupportedPath([(np.asarray(a),np.asarray(b)) for a,b in sp['bridges']],sp['samples'],[np.asarray(v) for v in sp['anchors']])
    p.fallback_count=cp['fallbacks'];p._chunk_material_ranges={k:[tuple(x) for x in v] for k,v in cp.get('chunk_material_ranges',{}).items()};p._chunk_material_spans={k:tuple(tuple(x) for x in v) for k,v in cp.get('chunk_material_spans',{}).items()}
    if cp.get('quality_degradation'):p.plan.stats['quality_degradation']=dict(cp['quality_degradation'])
    assert p._verify_prefix is None and len(p.world.centers)==len(a) and len(p.support.beads)==len(c)
    path=SimpleNamespace(role=state['role'],layer=state['layer'],widths=state['widths'],extrusion=state['extrusion'])
    mapped=SimpleNamespace(source_points=np.asarray(state['source_points']),thickness_scales=state['thickness_scales'])
    arrays=[np.asarray(state[k]) for k in ('points','normals','edges','lengths','ends','strategies','physical_heights','thickness','amounts','base_amounts','source_lengths','scales')];arrays[7]=float(state['thickness'])
    # Record only test-side evidence for accepted commands. Trial commands
    # are distinguished by identity and never counted unless committed.
    from sn_slicer.audit import _context
    traces={};original_append=Planner._append
    def capture(self,q,point,normal,kind,*args,**kwargs):
        before_q=self.q.copy();before=self.current_point.copy()
        profile=getattr(self,'_height_profile',None);source_index=_context.get().get('point')
        result=original_append(self,q,point,normal,kind,*args,**kwargs)
        if kind=='extrude':
            cmd=self.plan.instructions[-1]
            traces[id(cmd)]=(cmd,before_q,before,np.asarray(q).copy(),np.asarray(point).copy(),profile,source_index)
        return result
    Planner._append=capture
    print('LIVE CHECKPOINT',ALGORITHM_REVISION,len(prefix),len(a),len(c),'edge',cp['edge_position'],flush=True)
    t=time.perf_counter();n=len(prefix);failure=None
    try:
        with p.audit.scope(chunk=chunk.id,layer=state['layer'],contour=cp['contour'],evaluation='toolpath'):
            assert p._execute_path_edges(chunk,path,mapped,*arrays,{int(k):v for k,v in state['roundoff_transfers'].items()},{int(k):v for k,v in state['recovered'].items()},cp['contour'],position_start=cp['edge_position'])
    except PlanningError as e:
        failure=e;print('FAILED',e.code,str(e),e.details,flush=True)
    finally:
        elapsed=time.perf_counter()-t;p.kinematics.close_numeric_workers();audit.close()
    wanted=sum(state['amounts'][j-1] for j in state['ends'][cp['edge_position']:]);got=sum(i.extrusion for i in p.plan.instructions[n:] if i.kind=='extrude')
    print('LIVE RESULT',ALGORITHM_REVISION,'seconds',elapsed,'new commands',len(p.plan.instructions)-n,'extrusion',got,'expected',wanted,'point',p.current_point,'recoveries',p.plan.stats.get('whole_edge_recoveries'),flush=True)
    assert p.plan.instructions[:n]==prefix
    assert np.array_equal(np.asarray(p.world.centers[:len(a)]),a) and np.array_equal(np.asarray(p.world.radii[:len(r)]),r)
    if failure is not None:
        if '--expect-old' in sys.argv:
            assert failure.code=='SEGMENT_TIME_LIMIT' and np.allclose(failure.details['point'],[8.079091225817468,-8.728051217507625,55.379733326522384],atol=1e-7,rtol=0)
            assert abs(got-.0009389837988496704)<1e-8
            print('OLD FAILURE REPRODUCED',flush=True);return
        raise failure
    assert '--expect-old' not in sys.argv
    assert np.allclose(p.current_point,state['points'][state['ends'][-1]],atol=1e-7,rtol=0)
    # Independently verify every nominal scalar-height interval is covered,
    # and that its actual filament matches the commanded physical FK trace.
    # Nominal total filament may differ because the existing contract scales
    # flow by executed/source length. Do not accept a skipped interval.
    from collections import defaultdict
    intervals=defaultdict(list);total_nominal=0.;max_flow_error=0.;ratios=[];edge_totals=defaultdict(lambda:[0.,0.]);max_deviation=0.
    for cmd in p.plan.instructions[n:]:
        if cmd.kind!='extrude':continue
        _,q0,start,q1,end,profile,j=traces[id(cmd)]
        assert profile is not None and j is not None
        j=int(j);piece=profile['piece'];pieces=profile['pieces'];k=(j,piece)
        source_start=np.asarray(state['points'][j-1]);source_end=np.asarray(state['points'][j]);delta=source_end-source_start;source_length=np.linalg.norm(delta)
        v0,v1=state['scales'][j-1:j+1];u=np.linspace(0,1,pieces+1);cum=(2*v0*u+(v1-v0)*u*u)/(v0+v1);cum[0]=0.;cum[-1]=1.
        amounts=np.diff(cum)*state['amounts'][j-1];amounts[-1]=state['amounts'][j-1]-amounts[:-1].sum()
        nominal_length=np.linalg.norm(end-start);piece_length=source_length/pieces
        assert nominal_length>0
        nominal=amounts[piece]*nominal_length/piece_length
        samples=p._motion_sample_count(q1,end,q0,start)
        actual,_=p.kinematics.part_poses(q0+(q1-q0)*np.linspace(0,1,samples)[:,None]);motion_length=np.linalg.norm(np.diff(actual,axis=0),axis=1).sum()
        expected=nominal*motion_length/nominal_length
        ratios.append(motion_length/nominal_length)
        edge_totals[j][0]+=cmd.extrusion;edge_totals[j][1]+=nominal
        max_deviation=max(max_deviation,float(np.linalg.norm(actual-(start+np.linspace(0,1,samples)[:,None]*(end-start)),axis=1).max())/nominal_length)
        max_flow_error=max(max_flow_error,abs(expected-cmd.extrusion));assert np.isclose(cmd.extrusion,expected,rtol=1e-8,atol=1e-10),(j,piece,expected,cmd.extrusion)
        intervals[k].append((start,end));total_nominal+=nominal
    expected_keys=set()
    for j in state['ends'][cp['edge_position']:]:
        source_start=np.asarray(state['points'][j-1]);source_end=np.asarray(state['points'][j]);delta=source_end-source_start
        heights=state['physical_heights'][j-1:j+1];pieces=max(1,int(np.ceil(abs(heights[1]-heights[0])/(min(.03,state['thickness']*.05)*.25))))
        for piece in range(pieces):
            key=(j,piece);expected_keys.add(key);cursor=source_start+delta*piece/pieces
            for start,end in intervals[key]:
                assert np.allclose(start,cursor,atol=1e-8,rtol=0),(key,start,cursor)
                cursor=end
            assert np.allclose(cursor,source_start+delta*(piece+1)/pieces,atol=1e-8,rtol=0),key
    assert set(intervals)==expected_keys
    assert np.isclose(total_nominal,wanted,rtol=1e-8,atol=1e-10)
    print('CALIBRATION',json.dumps({'factor':factor,'earlier':'--earlier' in sys.argv,'elapsed':elapsed,'edges':len(edge_totals),'intervals':len(expected_keys),'total_error_pct':100*(got/wanted-1),'worst_edge_error_pct':max(abs(100*(g/n-1)) for g,n in edge_totals.values()),'min_move_ratio':min(ratios),'max_move_ratio':max(ratios),'max_relative_sample_deviation':max_deviation,'edge_errors_pct':{j:100*(g/n-1) for j,(g,n) in edge_totals.items()}}),flush=True)
    print('FLOW VERIFIED',len(expected_keys),'scalar intervals','nominal',total_nominal,'max commanded-flow error',max_flow_error,flush=True)
    assert len(p.support.beads)>len(c) and p._verify_prefix is None
    from sn_slicer.deposition_recovery import seam_overlap
    assert seam_overlap(p.support.beads[len(c)-1],p.support.beads[len(c)])
    print('LIVE CONTOUR VERIFIED',flush=True)

if __name__=='__main__':main()
