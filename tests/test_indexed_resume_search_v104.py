"""Exact recovery and search aggregation witnesses (no model-specific planner branches)."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from sn_slicer.resume_index import capture_page,decode_pages,checkpoint_index
from sn_slicer.config import Machine,Settings,default_machine,Transform
from sn_slicer.kinematics import Kinematics
from sn_slicer.instruction_blocks import record_at,records
from sn_slicer.snapshot import StateReader,StateLog


def template():
    return dict(kind='extrude',joints=[1.,2.,3.,0.,0.,10.],point=[1.,2.,3.],normal=[0.,0.,1.],seconds=.4,extrusion=.2,chunk='c',layer=1,mode='conventional',role='wall',bead_height=.2)


def test_direct_recipe_and_database_seek(tmp_path):
    block=dict(template=[template(),{**template(),'extrusion':.3}],copies=500,height=.1,first_copy=2,layer_step=1,timing_guard=True)
    expected=list(records(block))
    for i in (0,1,42,998,999):assert record_at(block,i)==expected[i]
    with pytest.raises(IndexError):record_at(block,1000)
    log=StateLog(tmp_path/'seek.snlog')
    log.append(dict(sequence=1,stage='instruction_cycle',level='INFO',message='batch',elapsed=0.,context={},data=dict(start_index=0,count=1000,block=block)))
    log.close();reader=StateReader(tmp_path/'seek.snlog')
    try:
        for i in (999,5,444,0):assert reader.instruction_at(i)==expected[i]
        with pytest.raises(IndexError):reader.instruction_at(1000)
    finally:reader.close()


def material_fixture():
    fixture=Path(__file__).parent/'Examples'/'fixtures'/'stress04_prefix_v100.npz'
    with np.load(fixture) as f:return {n:f[n] for n in f.files}


def test_stress04_exact_material_pages_roundtrip():
    f=material_fixture();c,r,b,a,h=[f[x] for x in ('sphere_centers','sphere_radii','centers','axes','halves')]
    w=SimpleNamespace(centers=list(c),radii=list(r),has_material_geometry=lambda:True)
    support=SimpleNamespace(beads=list(zip(b,a,h)))
    pages=[];start=(0,0)
    for end in [(1111,321),(10000,1000),(len(c),len(b))]:
        ws=SimpleNamespace(centers=w.centers[:end[0]],radii=w.radii[:end[0]],has_material_geometry=lambda:True)
        pages.append(capture_page(ws,SimpleNamespace(beads=support.beads[:end[1]]),start));start=end
    for actual,expected in zip(decode_pages(pages),(c,r,b,a,h)):np.testing.assert_array_equal(actual,expected)
    with pytest.raises(ValueError):decode_pages([pages[0],pages[2]])
    bad={**pages[0],'radii':-pages[0]['radii']}
    with pytest.raises(ValueError):decode_pages([bad])


def test_checkpoint_index_requires_dimensions_and_complete_partial_state():
    commands=[SimpleNamespace(kind='extrude') for _ in range(4)]
    w=SimpleNamespace(centers=[[1.,2.,3.]],radii=[.2],has_material_geometry=lambda:True)
    support=SimpleNamespace(beads=[(np.zeros(3),np.eye(3),np.ones(3))])
    page=capture_page(w,support,(0,0));empty=capture_page(w,support,(1,1))
    checks=[dict(instructions=1,beads=[[0,.2,.4]],material_page=page),
            dict(instructions=2,beads=[[1,.2,.4]],material_page=empty,edge_position=2,path_state_id='p'),
            dict(instructions=3,beads=[],material_page=empty),
            dict(instructions=4,beads=[[2,.2,.4],[3,.2,.4]],material_page=empty)]
    rows,_,_=checkpoint_index(commands,checks,{'p':{}})
    assert [r[0] for r in rows]==[1,2,4]
    assert rows[1][2]==(0,2)
    assert [r[0] for r in checkpoint_index(commands,checks)[0]]==[1,4]
    # Legacy checkpoints remain usable, but without a direct material restore.
    assert checkpoint_index(commands,[dict(instructions=1,beads=[[0,.2,.4]])])[0][0][2] is None


def test_seed_dedup_keeps_inactive_axes_and_windings():
    k=Kinematics(default_machine());q=k.home.copy();q[0]=k.minimum[0]-1
    a=q.copy();a[0]=k.minimum[0]-2
    b=q.copy();b[-1]=360
    c=q.copy();c[1]+=1
    actual=list(k._distinct_numeric_seeds(enumerate([q,a,b,c,q]),np.array([0,2,3,4,5])))
    assert [i for i,_ in actual]==[0,2,3]


def test_joint_limit_bound_rejects_without_launching_solver(monkeypatch):
    m=default_machine()
    for ax in m.axes[3:]:ax.minimum=-1.;ax.maximum=1.
    k=Kinematics(m);calls=[]
    monkeypatch.setattr(k,'_solve_seed',lambda *a,**kw:calls.append(a))
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    result=k.solve(np.array([0.,0.,.5]),np.array([0.,0.,-1.]),np.array([1.,0.,0.]),k.home,Settings(),audit,broad=True,force_numeric=True)
    assert result==[] and not calls
    assert k.generic_ik.orientation_reach_bound(k.home)==3.


def test_nonlinear_direction_remains_unrestricted():
    m=default_machine();m.axes[3].transforms=[Transform(vector=('1','q/100','0'),amount='q')]
    k=Kinematics(m);assert k.generic_ik.orientation_reach_bound(k.home)==180.


def test_certified_angular_bound_contains_random_actual_poses():
    m=default_machine()
    for axis in m.axes[3:]:axis.minimum=-4.;axis.maximum=4.
    k=Kinematics(m);base=k.forward(k.home);p=base.frames[m.bed][:3,:3].T@base.up
    from sn_slicer.math3d import angle
    rng=np.random.default_rng(4)
    bound=k.generic_ik.orientation_reach_bound(k.home)
    for q in rng.uniform(k.minimum,k.maximum,(100,len(k.home))):
        pose=k.forward(q);actual=pose.frames[m.bed][:3,:3].T@pose.up
        assert angle(p,actual)<=bound+1e-7


def test_direct_material_and_source_edge_resume_matches_uninterrupted(tmp_path,monkeypatch):
    pytest.importorskip('manifold3d')
    import trimesh
    import sn_slicer.support as support_module
    from sn_slicer.audit import Audit
    from sn_slicer.planner import Planner
    from sn_slicer.geometry import Document
    from sn_slicer.chunks import Chunk
    from sn_slicer.field import MappedPath
    from sn_slicer.conventional import PathSegment
    from sn_slicer.recovery import load_saved_slice
    # Independent exhaustive AABB adapter exercises actual support and collision
    # predicates, while requiring no particular native R-tree build.
    class Index:
        def __init__(self,entries=None):self.entries={} if entries is None else {i:np.array(b) for i,b,_ in entries}
        def insert(self,i,b):self.entries[i]=np.array(b)
        def intersection(self,b):
            return iter([i for i,box in self.entries.items() if np.all(box[:3]<=b[3:]) and np.all(box[3:]>=b[:3])])
        def close(self):pass
    monkeypatch.setattr(support_module,'_new_spatial_index',Index)
    settings=Settings(layer_height=.2,record_state=True,record_replay=False,visual_enabled=False,smoothing=False,parallel_slicing=False,fast_slicing=False)
    mesh=trimesh.creation.box([5,5,.2]);mesh.apply_translation([0,0,.1]);doc=Document(mesh,'resume-fixture','test',np.zeros(3));machine=default_machine()
    chunk=Chunk('c',mesh,np.eye(4));points=np.array([[0.,0.,.2],[1.,0.,.2],[1.,1.,.2],[2.,1.,.2]])
    path=PathSegment(points,0,'wall',.2);mapped=MappedPath(points,np.tile([0.,0.,1.],(len(points),1)),np.ones(len(points)),points.copy())
    audit=Audit(settings,tmp_path/'source');p=Planner(doc,machine,settings,audit);p._context['chunk']='c'
    base=dict(version=3,chunk='c',contour=0,path_hash='fixture',printable_paths=0,fallbacks=0,path_blocks=[],schedule_count=0,chunk_counts={'c':0})
    p._resume_path_boundary=base
    try:assert p._plan_path(chunk,path,mapped,np.pi*(machine.filament_diameter/2)**2,0)
    finally:audit.close()
    saved=load_saved_slice(audit.state_path)
    edge=next(c for c in saved.checkpoints if c.get('edge_position')==1)
    resume=saved.at(edge['instructions']);assert resume.path_state is not None
    a2=Audit(settings,tmp_path/'restored');p2=Planner(doc,machine,settings,a2);p2._context['chunk']='c'
    p2._resume_path_boundary=base
    try:
        original=p2.kinematics.forward
        monkeypatch.setattr(p2.kinematics,'forward',lambda *a,**kw:pytest.fail('historical FK on direct restore'))
        assert p2._restore_material_pages(resume)
        monkeypatch.setattr(p2.kinematics,'forward',original)
        assert p2._continue_saved_edges(chunk,resume,0)
        assert p2.plan.instructions==p.plan.instructions
        np.testing.assert_array_equal(p2.world.centers,p.world.centers)
        np.testing.assert_array_equal(p2.world.radii,p.world.radii)
        for actual,expected in zip(p2.support.beads,p.support.beads):
            for x,y in zip(actual,expected):np.testing.assert_array_equal(x,y)
    finally:a2.close()


def test_frontier_defers_unneeded_seeds_and_keeps_fallback_order():
    from contextlib import contextmanager
    from sn_slicer.search_frontier import prioritized_affine_frontier
    from sn_slicer.kinematics import Candidate
    k=Kinematics(default_machine());calls=[];inside=[]
    @contextmanager
    def deadline(_):
        inside.append(True)
        try:yield
        finally:inside.pop()
    audit=SimpleNamespace(optional_search_deadline=deadline,checkpoint=lambda:None)
    def candidates():
        for i,score in enumerate(((0.,.2,0.,1.,1),(0.,0.,0.,1.,1),(0.,.1,0.,1.,1),(0.,0.,0.,1.,1))):
            calls.append(i);q=k.home.copy();q[0]+=i
            yield Candidate(k.forward(q),score,0.,0.,0.,False)
    frontier=prioritized_affine_frontier(candidates(),audit)
    first=next(frontier);assert calls==[0,1] and not inside and first.score[:3]==(0.,0.,0.)
    # If the caller rejects that motion, all distinct remaining choices survive.
    rest=list(frontier);assert calls==[0,1,2,3] and [c.score[1] for c in rest]==[0.,.1,.2]
