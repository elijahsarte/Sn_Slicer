"""Permanent witnesses for supplied .106 Stress03/04 runs.

The native gates use real models and geometry. The independent edge replay
uses an exact exhaustive AABB index only when native libraries are unavailable;
21 missing bead widths are derived from recorded volume and executed length.
The bounded-layout dispatch check replays recorded *errors*, not a claim that
an untested layout produces valid geometry.
"""
import gzip, importlib.util, json, os, subprocess, sys, types, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import trimesh
from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings, Machine

FIX=Path(__file__).parent/'fixtures'

def witness():
    with gzip.open(FIX/'stress04_edge_v108.json.gz','rt') as f:return json.load(f)

class ExactIndex:
    """Independent exact AABB intersection, never used by production."""
    def __init__(self,entries=None):
        self.boxes=[]
        if entries is not None:
            for i,b,_ in entries:self.insert(i,b)
    def insert(self,i,b):
        assert i==len(self.boxes);self.boxes.append(tuple(b));self._array=None
    def intersection(self,b):
        if not self.boxes:return iter(())
        if getattr(self,'_array',None) is None:self._array=np.array(self.boxes)
        a=self._array;return iter(np.flatnonzero(np.all((a[:,:3]<=b[3:])&(a[:,3:]>=b[:3]),axis=1)))
    def close(self):pass

def native():
    for name in ('manifold3d','rtree','tetgen','pyvista','meshio'):pytest.importorskip(name)

def _settings(w):
    return Settings.model_validate(w['settings']).model_copy(update={'record_state':False,'record_replay':False,'log_steps':False,'performance_profiling':False})

def _subprocess(case,tmp_path):
    env=dict(os.environ);env['PYTHONPATH']=env.get('SN_V108_SOURCE_ROOT',str(FIX.parents[2]))+os.pathsep+env.get('PYTHONPATH','')
    p=subprocess.run([sys.executable,str(Path(__file__).resolve()),case,str(tmp_path)],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=180)
    assert p.returncode==0,p.stdout+p.stderr
    return p.stdout

def test_stress03_recorded_open_layout_does_not_abort_remaining_layouts(tmp_path):
    assert 'REACHED_NEXT_LAYOUT' in _subprocess('layout',tmp_path)

def test_stress04_recorded_edge_production_prefix_replay(tmp_path):
    assert 'COMPLETED_EDGE' in _subprocess('edge',tmp_path)

def test_stress04_recorded_edge_native_index(tmp_path):
    pytest.importorskip('manifold3d');pytest.importorskip('rtree')
    run_edge(tmp_path)

def test_stress04_recorded_shortcut_certificate_ends_at_numerical_skin():
    from sn_slicer.homogeneity import homogeneous_regions
    from sn_slicer.geometry import section
    w=witness();settings=_settings(w)
    with np.load(FIX/'stress04_geometry_v108.npz') as f:
        old=trimesh.Trimesh(f['root_vertices'],f['root_faces'],process=False)
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    records=[r.record() for r in homogeneous_regions(old,settings,audit)]
    assert records==w['recorded_regions']
    before=section(old,18.8);after=section(old,20.)
    assert before.area==pytest.approx(64.)
    assert after.bounds[2]-before.bounds[2]==pytest.approx(1e-5,rel=.001)
    assert after.area>before.area
    assert before.boundary.hausdorff_distance(after.boundary)>records[-1]['maximum_boundary_tolerance_mm']


def test_stress04_exact_core_stays_homogeneous_at_branch_junctions(tmp_path):
    native()
    from sn_slicer.chunks import decompose
    from sn_slicer.homogeneity import homogeneous_regions
    w=witness();settings=_settings(w);a=Audit(settings,tmp_path)
    try:
        with np.load(FIX/'stress04_geometry_v108.npz') as f:
            mesh=trimesh.Trimesh(f['vertices'],f['faces'],process=False)
            old=trimesh.Trimesh(f['root_vertices'],f['root_faces'],process=False)
        old_top=max(r.top for r in homogeneous_regions(old,settings,a))
        chunks=decompose(mesh,settings,a);root=chunks[0]
        assert sum(c.mesh.volume for c in chunks)==pytest.approx(mesh.volume,rel=1e-6,abs=1e-4)
        assert all(c.mesh.is_volume for c in chunks)
        regions=homogeneous_regions(root.mesh,settings,a)
        assert max(r.top for r in regions)>old_top+settings.layer_height
        assert max(r.top for r in regions)>=root.mesh.bounds[1,2]-settings.layer_height
    finally:a.close()

def test_stress03_current_source_model_prepares_real_attachment(tmp_path):
    native()
    from sn_slicer.chunks import decompose
    from sn_slicer.preparation import chunk_paths
    from sn_slicer.homogeneity import homogeneous_regions
    f=json.loads((FIX/'stress03_failure_v108.json').read_text())['failure'];settings=_settings(f);audit=Audit(settings,tmp_path)
    try:
        with np.load(FIX/'stress03_model_v106.npz') as data:mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
        chunks=decompose(mesh,settings,audit)
        assert sum(c.mesh.volume for c in chunks)==pytest.approx(mesh.volume,rel=1e-6,abs=1e-4)
        root=chunks[0];regions=homogeneous_regions(root.mesh,settings,audit)
        assert max(r.top for r in regions)>=root.mesh.bounds[1,2]-settings.layer_height
        assert len(chunks)>1
        # Test actual prepared geometry; do not equate dispatcher success with native success.
        attached=[c for c in chunks if c.parent==root.id]
        assert attached
        for chunk in attached:
            count=0
            for path,mapped in chunk_paths(chunk,settings,audit):
                assert len(mapped.points)>1 and np.isfinite(mapped.points).all() and np.isfinite(mapped.normals).all()
                count+=1
            assert count>0
    finally:audit.close()

def run_layout():
    from unittest.mock import patch
    from sn_slicer.preparation import _partitioned_chunk_paths
    f=json.loads((FIX/'stress03_failure_v108.json').read_text())['failure'];trials=f['details']['partition_trials'];seen=[]
    assert trials[-1]['code']=='OPEN_CONTOUR' and trials[-1]['layout']==3
    def prepare(chunk,settings,audit,pieces,layout,preformed_shell,*,partition_level):
        assert isinstance(partition_level,int)
        seen.append(layout)
        if layout<=len(trials):
            r=trials[layout-1];raise PlanningError(r['code'],r['message'],attachment_piece=r['piece'],rigid_chart_attempts=r.get('chart_attempts'))
        return [] # dispatch only; native preparation gate above must prove real geometry
    audit=SimpleNamespace(emit=lambda *a,**k:None,checkpoint=lambda:None)
    original=PlanningError(f['code'],f['error']);chunk=SimpleNamespace(id=f['details']['chunk'],layer_offset=0,substrate=None)
    with patch('sn_slicer.attachment_partition.attachment_layouts',return_value=iter([object() for _ in range(4)])),patch('sn_slicer.preparation._prepare_chart_pieces',side_effect=prepare):
        list(_partitioned_chunk_paths(chunk,_settings(f),audit,original))
    assert seen==[1,2,3,4];assert original.details['partition_trials']==trials or [r['code'] for r in original.details['partition_trials']]==[r['code'] for r in trials]
    print('REACHED_NEXT_LAYOUT',seen,flush=True)

def run_edge(tmp_path, independent=False):
    from sn_slicer.planner import Planner,Instruction
    from sn_slicer.geometry import Document
    from sn_slicer.support import SupportedPath
    import sn_slicer.support as support_module
    if independent:
        support_module._new_spatial_index=ExactIndex
        trimesh.proximity.closest_point=trimesh.proximity.closest_point_naive
    w=witness();e=w['pending'];state=e['search_state'];settings=_settings(w);machine=Machine.model_validate(w['machine']);audit=Audit(settings,tmp_path)
    with np.load(FIX/'stress04_geometry_v108.npz') as data:mesh=trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    p=Planner(Document(mesh,w['source'],w['source_sha256'],np.zeros(3)),machine,settings,audit)
    try:
        # The source journal had already stopped using exact material-box
        # registration after instruction-cycle reuse; reconstruct collision
        # spheres and material support separately, retaining that state.
        p.world.material_geometry_sphere_count=-1
        resume=SimpleNamespace(checkpoint={'fallbacks':w['last_checkpoint']['fallbacks']},instructions=[Instruction(**c) for c in w['commands']],beads={int(i):v for i,v in w['beads'].items()})
        t=time.perf_counter();p._restore_prefix(resume);print('PREFIX',len(p.plan.instructions),len(p.support.beads),len(p.world.centers),'seconds',time.perf_counter()-t,flush=True)
        assert len(p.plan.instructions)==e['instruction_count']
        np.testing.assert_allclose(p.q,e['joints'],rtol=0,atol=1e-10);np.testing.assert_allclose(p.current_point,e['from'],rtol=0,atol=1e-10)
        # The number of reconstructed beads and spheres must match the original
        # before calling this a recorded-state physical check.
        assert len(p.support.beads)==state['support_beads'],(len(p.support.beads),state['support_beads'])
        assert len(p.world.centers)==state['material_spheres'],(len(p.world.centers),state['material_spheres'])
        p.world.material_geometry_sphere_count=state['material_geometry_spheres']
        assert p.world.has_material_geometry()==state['material_geometry_registered']
        p._path_support=p.support.frozen();p._path_support._bead_limit=state['support_prefix_beads'];p._supported_path=SupportedPath(**state['supported_path']);p._layer_thickness=state['layer_thickness'];p._field_active=state['field_active'];p._contour_fallback=state['contour_fallback'];p._retracted=state['retracted'];p._curve=state['curve'];p._target_start_normal=np.asarray(state['target_start_normal']);p._context=e['context'];p._path_index=165
        point,normal,tangent=(np.asarray(e[k]) for k in ('point','normal','tangent'))
        if os.environ.get('SN_V108_PROFILE'):
            from sn_slicer.performance import Performance,_active
            profile=Performance(tmp_path,lambda:e['context'],filename='edge_performance.json');token=_active.set(profile)
        else:profile=None
        t=time.perf_counter()
        try:
            p.print_segment(point,normal,tangent,e['rotary'],e['extrusion']);dt=time.perf_counter()-t
            if profile:profile.status='complete'
        finally:
            if profile:
                _active.reset(token);profile.write()

        new=p.plan.instructions[e['instruction_count']:];extrudes=[c for c in new if c.kind=='extrude'];assert extrudes
        np.testing.assert_allclose(extrudes[-1].point,point,atol=settings.position_tolerance,rtol=0)
        assert sum(c.extrusion for c in extrudes)==pytest.approx(e['extrusion'],rel=.05)
        print('COMPLETED_EDGE',len(new),'seconds',dt,'extrusion',sum(c.extrusion for c in extrudes),'modes',[c.mode for c in extrudes],flush=True)
        if not os.environ.get('SN_V108_COMPARE_BASELINE'):
            assert len(new)==1 and new[0].kind=='extrude', 'Unnecessary clearance/retraction route on the recorded directly feasible edge'
    finally:p.kinematics.close_numeric_workers();audit.close()

if __name__=='__main__':
    # Optional local test import sentinel, deliberately fails closed on any
    # call that requires a Boolean or native mesher. Do not install it into
    # the full suite or change production dependency behavior.
    if importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**k):raise RuntimeError('Native manifold unavailable in isolated test')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    if sys.argv[1]=='layout':run_layout()
    else:run_edge(Path(sys.argv[2]),independent=importlib.util.find_spec('rtree') is None)
