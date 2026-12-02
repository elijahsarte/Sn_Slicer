"""Actual cancelled run's first completed layer and prepared root mesh."""
import gzip, json, os, sys, time, types, importlib.util, subprocess
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
from test_branch_coherence_v127 import ExactIndex
FIX=Path(__file__).parent/'fixtures'/'stress15_06_shortcut_v128'

def run(directory, independent):
    if independent and importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**kw):raise RuntimeError('Native meshing unavailable; only recorded prepared geometry may be used')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=types.SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    from sn_slicer import support
    if independent:
        support._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    from sn_slicer.config import Machine, Settings
    from sn_slicer.audit import Audit
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner, Instruction
    from sn_slicer.chunks import Chunk
    from sn_slicer.homogeneity import homogeneous_regions
    baseline = "baseline" in sys.argv
    if not baseline:
        from sn_slicer.homogeneity import leading_region
    from sn_slicer.preparation import chunk_paths
    from sn_slicer.instruction_shortcuts import PathCursor, InstructionShortcuts
    d=json.load(gzip.open(str(FIX)+'.json.gz','rt'))
    with np.load(str(FIX)+'.npz') as v:
        mesh=trimesh.Trimesh(v['vertices'],v['faces'],process=False)
        page={k:v[k] for k in ['centers','radii','bead_centers','bead_axes','bead_halves']}
    page.update(sphere_start=0,bead_start=0,complete_geometry=True)
    machine=Machine.model_validate(d['machine']); settings=Settings.model_validate(d['settings']).model_copy(update={'instruction_shortcut_version':6 if baseline else 7,'record_state':False,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False})
    audit=Audit(settings,directory)
    emit=audit.emit
    def observed(kind,*a,**kw):
        if 'declined' in kind or kind in ('instruction_shortcut','instruction_cycle'):print(kind,str(kw.get('data',{}))[:500],flush=True)
        return emit(kind,*a,**kw)
    audit.emit=observed
    p=Planner(Document(mesh,d['source'],d['sha256'],np.zeros(3)),machine,settings,audit)
    try:
        chunk=Chunk('chunk-001',mesh,np.asarray(d['frame']),classification={'field':False},internal_bottom=d['internal_bottom'],internal_top=d['internal_top'],layer_offset=d['layer_offset'])
        chunk.homogeneity=([r for r in homogeneous_regions(mesh,settings,audit) if r.first_layer==1]
                           if baseline else leading_region(mesh,settings,audit))
        assert [(r.first_layer,r.last_layer) for r in chunk.homogeneity]==[(1,8 if baseline else 9)]
        prefix=SimpleNamespace(instructions=[Instruction(**i) for i in d['commands']],beads={int(k):tuple(v) for k,v in d['beads'].items()},checkpoint=d['checkpoint'],material_pages=[page])
        fresh="fresh" in sys.argv
        if not fresh:
            assert p._restore_material_pages(prefix)
        p._context={'chunk':chunk.id,'layer':0,'role':'solid'}
        cursor=PathCursor(chunk_paths(chunk,settings,audit)); current=next(cursor)
        first_start=time.perf_counter()
        while current[1][0].layer==0:
            if fresh:
                index,(path,mapped)=current
                p._context.update(layer=path.layer,role=path.role)
                assert p._plan_path(chunk,path,mapped,np.pi*(machine.filament_diameter/2)**2,index)
            current=next(cursor)
        if fresh: print("FIRST_LAYER_SECONDS",time.perf_counter()-first_start,flush=True)
        print('BOUNDARY',current[0],current[1][0].role, len(p.plan.instructions),len(p.world.centers),len(p.support.beads),flush=True)
        # Independently derive the expected per-parity centerline length from
        # the conventional geometry generator, not from the copied commands.
        expected={1:0.,2:0.}; source_counts=Counter()
        for path,_ in chunk_paths(chunk,settings,audit):
            if path.layer>2:break
            if path.layer in expected:
                expected[path.layer]+=float(np.linalg.norm(np.diff(path.points,axis=0),axis=1).sum())
                source_counts[path.layer]+=1
        boundary=len(p.plan.instructions); start=time.perf_counter()
        shortcuts=InstructionShortcuts(p,chunk)
        if baseline:
            # Benchmark the original warm-up and bulk copy from the same exact prefix.
            area=np.pi*(machine.filament_diameter/2)**2
            ordinary=Counter()
            while current[1][0].layer<=9:
                index,(path,mapped)=current
                p._context.update(layer=path.layer,role=path.role)
                result=shortcuts.try_copy(current,cursor)
                if result is None:
                    shortcuts.observe(index,path,mapped)
                    ok=p._plan_path(chunk,path,mapped,area,index)
                    shortcuts.observed_beads(ok)
                    ordinary[path.layer]+=1
                current=next(cursor)
            print("BASELINE "+json.dumps(dict(seconds=time.perf_counter()-start,ordinary=dict(ordinary),instructions=len(p.plan.instructions)-boundary,stats=p.plan.stats)),flush=True)
            return
        result=shortcuts.try_copy(current,cursor);elapsed=time.perf_counter()-start
        print('COPY',elapsed,result.path_block if result else None,flush=True)
        if result:
            new=p.plan.instructions[boundary:]; counts=Counter(c.layer for c in new if c.kind=='extrude')
            print('RESULT '+json.dumps(dict(seconds=elapsed,block=result.path_block,counts=counts,instructions=len(new),stats=p.plan.stats),default=str),flush=True)
            assert result.path_block['first_layer']==1 and result.path_block['last_layer']==9
            assert set(counts)==set(range(1,10));assert next(cursor)[1][0].layer==10
            assert p.plan.stats['shortcut_layers']==9
            assert result.path_block['path_count']==5*source_counts[1]+4*source_counts[2]
            filament_area=np.pi*(machine.filament_diameter/2)**2
            for layer in range(1,10):
                commands=[c for c in new if c.kind=='extrude' and c.layer==layer]
                assert all(abs(c.point[2]-(layer+1)*settings.layer_height)<1e-9 for c in commands)
                assert all(c.bead_height==settings.layer_height for c in commands)
                volume=sum(c.extrusion for c in commands)*filament_area
                assert np.isclose(volume,expected[1+(layer-1)%2]*settings.line_width*settings.layer_height,rtol=1e-9,atol=1e-9)
            assert len(result.beads)==sum(counts.values())
            assert len(p.world.centers)>len(page['centers']) and len(p.support.beads)>len(page['bead_centers'])
            assert p.world.has_material_geometry()
        else:raise AssertionError('First available shortcut declined')
    finally:p.kinematics.close_numeric_workers();audit.close()

@pytest.mark.parametrize('independent',[True,False],ids=['independent-exact-index','native-rtree'])
def test_recorded_first_and_last_shortcut(tmp_path,independent):
    if not independent:
        pytest.importorskip('rtree');pytest.importorskip('manifold3d')
    import sn_slicer
    env={**os.environ,'PYTHONPATH':str(Path(sn_slicer.__file__).resolve().parent.parent)+os.pathsep+os.environ.get('PYTHONPATH','')}
    r=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(tmp_path)]+(['independent'] if independent else []),capture_output=True,text=True,timeout=240,env=env)
    assert r.returncode==0,r.stdout+r.stderr

if __name__=='__main__':run(Path(sys.argv[1]),'independent' in sys.argv)
