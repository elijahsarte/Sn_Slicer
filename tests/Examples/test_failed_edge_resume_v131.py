"""Resume the real failed job at its exact source-edge boundary, not a stubbed prefix.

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


def run(tmp_path, native=False):
    command=[sys.executable,str(Path(__file__).resolve()),str(tmp_path)]
    if native:command.append('--native')
    result=subprocess.run(command,env={**os.environ,'PYTHONPATH':str(HERE.parents[1])+os.pathsep+os.environ.get('PYTHONPATH',''),'OPENBLAS_NUM_THREADS':'1'},capture_output=True,text=True,timeout=300)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'FULL PREFIX AND REMAINDER VERIFIED' in result.stdout


def test_full_recorded_failed_edge_restart(tmp_path):run(tmp_path)


@pytest.mark.skipif(importlib.util.find_spec('rtree') is None,reason='native R-tree unavailable')
def test_full_recorded_failed_edge_restart_native(tmp_path):run(tmp_path,True)


def main():
    import types, json, gzip, time, gc
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    from dataclasses import asdict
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
    from sn_slicer.recovery import SavedSlice, load_saved_slice
    from sn_slicer.resume_index import decode_pages
    from sn_slicer.audit import Audit
    from sn_slicer.config import Machine, Settings
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner, Instruction
    from sn_slicer.deposition_recovery import seam_overlap
    old=FIX/'stress15_06_deadend_v129'
    witness=json.load(gzip.open(old.with_suffix('.json.gz'),'rt')); manifest=witness['manifest'];cp=witness['checkpoint'];state=next(e['data'] for e in witness['events'] if e['stage']=='resume_path_state')
    model=np.load(old.with_suffix('.model.npz'));mesh=trimesh.Trimesh(model['vertices'],model['faces'],process=False)
    x=np.load(old.with_suffix('.npz'));a,r,c,axes,h=(x[k] for k in ('centers','radii','bead_centers','bead_axes','bead_halves'))
    # Optional original archive readback builds a compact permanent fixture.
    if '--original' in sys.argv:
        original=Path(sys.argv[sys.argv.index('--original')+1]);t=time.perf_counter();saved=load_saved_slice(original)
        resume=saved.retry();assert saved.source_revision=='2026-11-26.129';assert len(saved.instructions)==235405
        assert resume.discarded_failed_suffix==1 and resume.verification_prefix is None
        print('ORIGINAL REPLAY LOADED',time.perf_counter()-t,'seconds',len(saved.checkpoints),'checkpoints',flush=True)
        actual=decode_pages(resume.material_pages)
        assert all(np.array_equal(x,y) for x,y in zip(actual,(a,r,c,axes,h)))
        del actual
        print('EXACT MATERIAL ARRAYS MATCH',len(a),len(c),flush=True)
        # Keep all commands and dimensions, without copying the enormous
        # non-recovery diagnostic journal or the already retained arrays.
        out=FIX/'stress15_06_resume_full_prefix_v131.json.gz'
        with gzip.open(out,'wt',compresslevel=3) as stream:
            stream.write('{"instructions":[')
            for i,cmd in enumerate(saved.instructions):
                if i:stream.write(',')
                stream.write(json.dumps(asdict(cmd),separators=(',',':'),allow_nan=False))
            stream.write('],"beads":');json.dump([[i,*v] for i,v in resume.beads.items()],stream,separators=(',',':'),allow_nan=False)
            stream.write(',"terminal":');json.dump({'stage':'failure','data':{k:saved.terminal_result['data'][k] for k in ('code','context','error')}},stream,separators=(',',':'),allow_nan=False)
            stream.write(',"revision":');json.dump(saved.source_revision,stream)
            stream.write('}')
        print('FIXTURE WRITTEN',out.stat().st_size,flush=True)
        del saved;gc.collect()
    else:
        full=json.load(gzip.open(FIX/'stress15_06_resume_full_prefix_v131.json.gz','rt'))
        cp={**cp,'beads':full['beads'],'material_page':dict(sphere_start=0,bead_start=0,centers=a,radii=r,bead_centers=c,bead_axes=axes,bead_halves=h,complete_geometry=True)}
        saved=SavedSlice(Path('recorded.snreplay'),Document(mesh,manifest['source'],manifest['source_sha256'],np.zeros(3)),Machine.model_validate(manifest['machine']),Settings.model_validate(manifest['settings']),[Instruction(**i) for i in full['instructions']],[cp],{},path_states={state['id']:state},terminal_result=full['terminal'],source_revision=full['revision'])
        # Exact arbitrary instruction selection must retain its old contract.
        exact=saved.at();assert exact.verification_prefix is not None and len(exact.verification_prefix)==235405
        resume=saved.retry();assert resume.discarded_failed_suffix==1 and resume.verification_prefix is None
        del full,exact,saved;gc.collect()
    assert len(resume.instructions)==235404 and resume.checkpoint['edge_position']==447
    assert resume.path_state['id']==state['id']
    # Use the recorded full-state settings including the original tolerances.
    # No new geometry workers are needed to continue this prepared path.
    settings=Settings.model_validate(manifest['settings']).model_copy(update={'record_state':True,'record_replay':False,'log_steps':False,'visual_enabled':False,'performance_profiling':False,'log_level':'WARNING'})
    audit=Audit(settings,sys.argv[1],background=True)
    p=Planner(Document(mesh,manifest['source'],manifest['source_sha256'],np.zeros(3)),Machine.model_validate(manifest['machine']),settings,audit)
    parent=np.load(FIX/'stress15_06_resume_parent_v131.npz');parent_mesh=trimesh.Trimesh(parent['vertices'],parent['faces'],process=False)
    chunk=SimpleNamespace(id=resume.checkpoint['chunk'],substrate=parent_mesh,to_part=parent['to_part'])
    p._context={'chunk':chunk.id,'layer':state['layer'],'role':state['role']}
    n=len(resume.instructions);t=time.perf_counter();p._restore_prefix(resume)
    print('RESTORED REAL PREFIX',len(p.plan.instructions),len(p.world.centers),len(p.support.beads),'seconds',time.perf_counter()-t,flush=True)
    assert len(p.plan.instructions)==n and p.plan.instructions==resume.instructions
    assert np.array_equal(np.asarray(p.world.centers),a) and np.array_equal(np.asarray(p.world.radii),r)
    assert len(p.support.beads)==len(c) and p.world.has_material_geometry()
    p._resume_material_cursor=(len(p.world.centers),len(p.support.beads))
    p._resume_path_boundary={k:v for k,v in resume.checkpoint.items() if k not in ('material_page','resume_pose','path_runtime','edge_position','path_state_id','beads','instructions')}
    # The next saved edge is the real failure location. Continue the whole
    # remaining path through the same method used by Planner._run on resume.
    t=time.perf_counter()
    try:
        with p.audit.scope(layer=state['layer'],contour=resume.checkpoint['contour'],evaluation='toolpath'):
            assert p._continue_saved_edges(chunk,resume,resume.checkpoint['contour'])
        print('REMAINING CONTOUR',time.perf_counter()-t,'seconds','new commands',len(p.plan.instructions)-n,'recoveries',p.plan.stats.get('whole_edge_recoveries'),flush=True)
        assert p.plan.instructions[:n]==resume.instructions
        assert np.allclose(p.current_point,state['points'][state['ends'][-1]],atol=1e-7,rtol=0)
        assert len(p.support.beads)>len(c) and seam_overlap(p.support.beads[len(c)-1],p.support.beads[len(c)])
        wanted=sum(state['amounts'][j-1] for j in state['ends'][resume.checkpoint['edge_position']:])
        got=sum(i.extrusion for i in p.plan.instructions[n:] if i.kind=='extrude')
        print('EXTRUSION',got,'expected',wanted,flush=True)
        assert np.isclose(got,wanted,rtol=1e-3,atol=1e-9)
        assert p._verify_prefix is None
    finally:
        p.kinematics.close_numeric_workers();audit.close()
    from sn_slicer.snapshot import StateReader
    reader=StateReader(audit.state_path)
    try:
        # Read all restored prefix commands and new commands, not just a tail.
        count=0
        for count,(saved,actual) in enumerate(zip(reader.instructions(),p.plan.instructions,strict=True),1):
            assert saved==asdict(actual),(count,saved,actual)
        assert count==len(p.plan.instructions)
        assert reader.db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    finally:reader.close()
    print('FULL PREFIX AND REMAINDER VERIFIED',count,flush=True)


if __name__=='__main__':main()
