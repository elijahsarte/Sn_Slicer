"""Replay a short curved deposition against the actual chronological material state."""
from pathlib import Path
import sys,os,subprocess,importlib.util
import pytest
HERE=Path(__file__).resolve().parent
FIX=HERE/'fixtures'
@pytest.mark.parametrize('layer',[0,10])
def test_recorded_inplane_instruction_shortcut(tmp_path,layer):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),str(layer),'9'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=240)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'INPLANE VERIFIED' in run.stdout

@pytest.mark.skipif(importlib.util.find_spec('rtree') is None,reason='native R-tree unavailable')
def test_native_recorded_first_layer(tmp_path):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),'0','9','--native'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=240)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'INPLANE VERIFIED' in run.stdout


def test_rectangle_layer_cycle_integration(tmp_path):
    run=subprocess.run([sys.executable,str(HERE/'test_recorded_rotary_physical_v134.py'),str(tmp_path),'9','--block'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=120)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'BLOCK PHYSICS VERIFIED' in run.stdout


def test_fresh_root_first_and_upper_sections(tmp_path):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),'0','9','--fresh'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=120)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'FRESH ROOT VERIFIED' in run.stdout


def test_inplane_declines_obstructed_and_unsupported_rows_without_commit(tmp_path):
    run=subprocess.run([sys.executable,__file__,str(tmp_path),'0','9','--negative'],env={**os.environ,'PYTHONPATH':str(HERE.parent),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=60)
    assert run.returncode==0,run.stdout+run.stderr
    assert 'NEGATIVE ROWS VERIFIED' in run.stdout


def test_inplane_geometry_does_not_join_turns_or_reversals():
    import numpy as np
    from types import SimpleNamespace
    from dataclasses import replace
    from sn_slicer.config import Settings
    from sn_slicer.inplane_shortcut import row_geometry
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    settings=Settings()
    chunk=SimpleNamespace(to_part=np.eye(4))
    def check(points,**kw):
        p=np.asarray(points,dtype=float);path=PathSegment(p,0,'solid',.4,thickness=.4)
        path=replace(path,**kw)
        return row_geometry(chunk,path,MappedPath(p,np.tile([0.,0.,1.],(len(p),1)),np.ones(len(p)),p),settings)
    assert check([[0,0,.4],[1,0,.4],[2,0,.4]]).length==2
    assert check([[0,0,.4],[1,1,.4],[2,0,.4]]) is None
    assert check([[0,0,.4],[2,0,.4],[1,0,.4]]) is None
    assert check([[0,0,.4],[2,0,.4]],front=(1.,0.)) is None
    assert check([[0,0,.4],[2,0,.4]],role='wall') is None
    assert check([[0,0,.4],[2,0,.5]]) is None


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
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    from sn_slicer.snapshot import StateReader
    from sn_slicer.instruction_blocks import interpolated_motion
    from sn_slicer.rendering import PathBatches
    layer=int(sys.argv[2]);version=int(sys.argv[3]);f=FIX/f'recorded_inplane_layer{layer}_v135'
    d=json.loads(f.with_suffix('.json').read_text());x=np.load(f.with_suffix('.npz'));a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'))
    model=np.load(FIX/'recorded_inplane_root_v135.npz');mesh=trimesh.Trimesh(vertices=model['vertices'],faces=model['faces'],process=False)
    if '--fresh' in sys.argv:
        return fresh_root(d,mesh,version,sys.argv[1])
    prefix=[Instruction(**i) for i in json.load(gzip.open(f.with_suffix('.prefix.json.gz'),'rt'))]
    settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':version,'record_state':True,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING','parallel_slicing':False})
    audit=Audit(settings,sys.argv[1],background=False);p=Planner(Document(mesh,'recorded section','recorded section',np.zeros(3)),Machine.model_validate(d['machine']),settings,audit)
    chunk=SimpleNamespace(id=prefix[-1].chunk,substrate=None,to_part=np.asarray(d['frame']));p._context={'chunk':chunk.id,'layer':layer,'role':'wall'};p._active_chunk=chunk
    p.plan.instructions.extend(prefix);p.q=np.asarray(prefix[-1].joints);p.current_point=np.asarray(prefix[-1].point);p._retracted=d['resume_pose']['retracted'];p._target_start_normal=np.asarray(d['resume_pose']['target_start_normal'])
    p.world.centers.extend(a);p.world.radii.extend(r);p.world._include_material(a,r);p.support.beads.extend(zip(c,axes,h));p.support.finish_bulk_load();p.world.register_material_geometry(p.support)
    area=np.pi*(p.machine.filament_diameter/2)**2
    if '--negative' in sys.argv:
        try:
            from sn_slicer.inplane_shortcut import try_row,AffineFrame
            points=np.asarray(d['rows'][0]['points']);normal=np.array([0.,0.,1.]);normals=np.tile(normal,(2,1))
            def reject(points):
                path=PathSegment(points,layer,'solid',points[0,2],thickness=settings.layer_height)
                mapped=MappedPath(points,normals,np.ones(len(points)),points)
                p._path_support=p.support.frozen()
                n,ns,nb=len(p.plan.instructions),len(p.world.centers),len(p.support.beads)
                q,point,stats=p.q.copy(),p.current_point.copy(),dict(p.plan.stats)
                assert not try_row(p,chunk,path,mapped,area,0)
                assert (n,ns,nb)==(len(p.plan.instructions),len(p.world.centers),len(p.support.beads))
                assert np.array_equal(q,p.q) and np.array_equal(point,p.current_point) and stats==p.plan.stats
                p._path_support=None
            # An otherwise reachable horizontal stroke in unsupported air.
            reject(points+np.array([0.,0.,10.]))
            # An earlier bead elevated into the cone body at mid-row.
            center=points.mean(axis=0)+np.array([0.,0.,2.])
            obstruction=np.array([center+[-.2,0,0],center+[.2,0,0]])
            p._deposit_trace(obstruction,normals,settings.layer_height,settings.line_width,affine=True)
            frame=AffineFrame(p,normal);mid=points.mean(axis=0)
            assert not p.world.check_pose(p.kinematics.forward(frame.joint(mid)),mid).clear
            reject(points)
            print('NEGATIVE ROWS VERIFIED',flush=True)
        finally:p.kinematics.close_numeric_workers();audit.close()
        return
    ordinary=[0];old=p._plan_path_impl
    def counted(*args,**kwargs):
        ordinary[0]+=1;return old(*args,**kwargs)
    p._plan_path_impl=counted
    n=len(prefix);expected=0.;t=time.perf_counter();results=[]
    try:
        for row in d['rows']:
            points=np.asarray(row['points']);normals=np.asarray(row['normals']);length=np.linalg.norm(points[-1]-points[0]);e=length*settings.line_width*settings.layer_height/area;expected+=e
            path=PathSegment(points,layer,'solid',points[0,2],thickness=settings.layer_height);mapped=MappedPath(points,normals,np.ones(len(points)),points)
            start=len(p.plan.instructions);before=p.plan.stats.get('inplane_shortcut_rows',0)
            with audit.scope(chunk=chunk.id,layer=layer,contour=row['contour'],evaluation='toolpath'):
                assert p._plan_path(chunk,path,mapped,area,row['contour'])
            cmds=p.plan.instructions[start:];ext=[i for i in cmds if i.kind=='extrude'];actual=sum(i.extrusion for i in ext)
            assert np.isclose(e,actual,rtol=1e-8,atol=1e-9),(row['contour'],e,actual)
            shortcut=p.plan.stats.get('inplane_shortcut_rows',0)>before
            if shortcut:
                assert len(ext)==1
                ei=next(i for i in range(start,len(p.plan.instructions)) if p.plan.instructions[i].kind=='extrude');q0=np.asarray(p.plan.instructions[ei-1].joints);q1=np.asarray(ext[0].joints)
                assert np.array_equal(q0[3:],q1[3:])
                fractions=np.linspace(0,1,257)[:,None];actual_points,_=p.kinematics.part_poses(q0+fractions*(q1-q0));assert np.max(np.linalg.norm(actual_points-(points[0]+fractions*(points[-1]-points[0])),axis=1))<1e-8
            results.append({'contour':row['contour'],'shortcut':shortcut,'commands':len(cmds),'E':actual})
            if not shortcut and version==9:print('DECLINED',layer,row['contour'],flush=True)
    finally:p.kinematics.close_numeric_workers();audit.close()
    elapsed=time.perf_counter()-t;ext=[i for i in p.plan.instructions[n:] if i.kind=='extrude'];actual=sum(i.extrusion for i in ext)
    reader=StateReader(audit.state_path)
    try:
        recorded=[(cmd,event) for cmd,event in reader.instructions(include_event=True) if cmd['kind']=='extrude']
        colored=sum(PathBatches.motion_mode(cmd,interpolated_motion(event))=='interpolated' for cmd,event in recorded)
    finally:reader.close()
    summary={'layer':layer,'version':version,'rows':len(d['rows']),'ordinary_calls':ordinary[0],'shortcut_rows':p.plan.stats.get('inplane_shortcut_rows',0),'continuous_collision_rows':p.plan.stats.get('inplane_shortcut_continuous_collision',0),'interpolated_journal_extrusions':colored,'seconds':elapsed,'commands':len(p.plan.instructions)-n,'extrusions':len(ext),'expected_filament':expected,'actual_filament':actual,'recorded_filament':d['recorded_filament'],'prefix':n,'spheres':len(a),'beads':len(c)}
    print('RESULT',json.dumps(summary),flush=True)
    Path(sys.argv[1]).mkdir(parents=True,exist_ok=True);(Path(sys.argv[1])/'result.json').write_text(json.dumps({'summary':summary,'rows':results},indent=2))
    assert p.plan.instructions[:n]==prefix and np.array_equal(np.asarray(p.world.centers[:len(a)]),a) and len(p.support.beads)>len(c)
    assert np.isclose(actual,expected,rtol=1e-8,atol=1e-9)
    if version==9:assert summary['shortcut_rows']==len(d['rows'])==colored and ordinary[0]==0
    else:assert colored==0 and ordinary[0]>=len(d['rows'])
    print('INPLANE VERIFIED',flush=True)

def fresh_root(d,mesh,version,directory):
    """Start the actual root mesh from the initial machine state, not a replay."""
    import numpy as np,time,json
    from collections import Counter
    from sn_slicer.audit import Audit
    from sn_slicer.config import Settings,Machine
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    from sn_slicer.chunks import Chunk
    from sn_slicer.preparation import chunk_paths
    from sn_slicer.homogeneity import leading_region
    from sn_slicer.instruction_shortcuts import PathCursor,InstructionShortcuts
    from sn_slicer.snapshot import StateReader
    from sn_slicer.instruction_blocks import interpolated_motion
    from sn_slicer.rendering import PathBatches
    from shapely.geometry import LineString
    from sn_slicer.geometry import section
    settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':version,'record_state':True,'record_replay':False,'visual_enabled':False,'log_steps':False,'performance_profiling':False,'log_level':'WARNING','parallel_slicing':False})
    machine=Machine.model_validate(d['machine']);audit=Audit(settings,directory,background=False)
    p=Planner(Document(mesh,'recorded root','recorded root',np.zeros(3)),machine,settings,audit)
    chunk=Chunk('root',mesh,np.asarray(d['frame']),classification={'field':False},internal_top=True)
    chunk.homogeneity=leading_region(mesh,settings,audit);p._context['chunk']=chunk.id;p._active_chunk=chunk
    area=np.pi*(machine.filament_diameter/2)**2;cursor=PathCursor(chunk_paths(chunk,settings,audit));short=InstructionShortcuts(p,chunk)
    ordinary=Counter();copied=Counter();rows=Counter();interpolated=Counter();t=time.perf_counter()
    sections={i:section(mesh,(i+.5)*settings.layer_height).buffer(1e-7) for i in (0,10)}
    try:
        for item in cursor:
            index,(path,mapped)=item
            if path.layer>10:break
            with audit.scope(chunk=chunk.id,layer=path.layer,contour=index,evaluation='toolpath'):
                result=short.try_copy(item,cursor)
                if result is not None:
                    copied[path.layer]+=1
                    continue
                short.observe(index,path,mapped)
                before=p.plan.stats.get('inplane_shortcut_rows',0)
                n=len(p.plan.instructions)
                assert p._plan_path(chunk,path,mapped,area,index)
                short.observed_beads(True)
                if path.role in ('solid','infill') and path.layer in (0,10):
                    rows[path.layer]+=1
                    changed=p.plan.stats.get('inplane_shortcut_rows',0)>before
                    (interpolated if changed else ordinary)[path.layer]+=1
                    # The newly planned stroke must stay in the real source
                    # section, including the voids in its exterior polygon.
                    if changed:
                        cmds=p.plan.instructions[n:];ex=[i for i in cmds if i.kind=='extrude'];assert len(ex)==1
                        start=p.plan.instructions[len(p.plan.instructions)-len(cmds)+cmds.index(ex[0])-1].point
                        assert sections[path.layer].covers(LineString([start[:2],ex[0].point[:2]]))
            if rows[path.layer] and rows[path.layer]%20==0 and path.layer in (0,10):
                print('FRESH',path.layer,'rows',rows[path.layer],'interpolated',interpolated[path.layer],flush=True)
    finally:p.kinematics.close_numeric_workers();audit.close()
    reader=StateReader(audit.state_path);colors=Counter()
    try:
        for cmd,event in reader.instructions(include_event=True):
            if cmd['kind']=='extrude' and cmd['role'] in ('solid','infill') and PathBatches.motion_mode(cmd,interpolated_motion(event))=='interpolated':colors[cmd['layer']]+=1
    finally:reader.close()
    result=dict(rows=dict(rows),interpolated=dict(interpolated),ordinary=dict(ordinary),whole_layer_copies=dict(copied),colors=dict(colors),stats=p.plan.stats,seconds=time.perf_counter()-t)
    print('FRESH RESULT',json.dumps(result),flush=True)
    (Path(directory)/'fresh_result.json').write_text(json.dumps(result,indent=2))
    expected_rows={i:len(json.loads((FIX/f"recorded_inplane_layer{i}_v135.json").read_text())["rows"]) for i in (0,10)}
    assert dict(rows)==expected_rows
    if version==9:
        assert interpolated==rows and all(colors[i]==expected_rows[0] for i in range(10)) and colors[10]==rows[10]
    else:
        assert ordinary==rows and not colors[0] and not colors[10]
    assert p.plan.stats.get('shortcut_layers',0)==9 and copied
    print('FRESH ROOT VERIFIED',flush=True)

if __name__=='__main__':main()
