from types import SimpleNamespace
import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit,PlanningError
from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings,Machine,Axis,Transform,default_machine
from sn_slicer.layer_schedule import SiblingScheduler,LayerStream,fork_world,forecast_bead_dimensions
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import unit


def stress_machine():
    machine=default_machine()
    next(c for c in machine.components if c.name=='nozzle').parent='arm'
    for letter in 'XYZ':
        vector=['0']*3;vector['XYZ'.index(letter)]='1'
        machine.axes.append(Axis(name='Head'+letter,component='arm',speed=30.,transforms=[Transform(vector=tuple(vector))]))
    return machine


def setup(tmp_path):
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    p=SimpleNamespace(settings=settings,audit=audit)
    chunks=[Chunk('base',trimesh.creation.box(),np.eye(4)),
            Chunk('a',trimesh.creation.box(),np.eye(4),parent='base'),
            Chunk('b',trimesh.creation.box(),np.eye(4),parent='base'),
            Chunk('cap',trimesh.creation.box(),np.eye(4),parent='base',after=('a','b'))]
    def paths(chunk):
        for layer in range(3):
            yield SimpleNamespace(layer=layer,height=(layer+1)*.4),SimpleNamespace(points=np.array([[0.,0.,(layer+1)*.4]]),normals=np.array([[0.,0.,1.]]))
    return p,chunks,paths,audit


def test_bounded_sibling_geometry_error_leaves_other_branch_and_dependencies_intact(tmp_path, monkeypatch):
    p, chunks, paths, audit = setup(tmp_path)
    p.settings.parallel_slicing = False
    unavailable = PlanningError('FIELD_CELL_LIMIT', 'Too many tetrahedra', count=83651, limit=50000)

    def prepare(chunk):
        if chunk.id == 'b':
            with audit.scope(chunk=chunk.id, evaluation='geometry_preflight'):
                raise unavailable
        yield from paths(chunk)

    monkeypatch.setattr(SiblingScheduler, 'score', lambda self, chunk, *args: (0, 0, 0, 0, 0, 0, 0, chunk.id))
    scheduler = SiblingScheduler(p, chunks, prepare)
    completed = []
    try:
        with pytest.raises(PlanningError) as error:
            for task in scheduler:
                assert audit.in_memory_failure is None
                list(task.cursor)
                if task.final:
                    completed.append(task.chunk.id)
        assert error.value is unavailable
        assert error.value.details['chunk'] == 'b'
        assert completed == ['base', 'a']
        assert scheduler.done == {'base', 'a'}
    finally:
        audit.close()


def test_lone_front_needs_no_hypothetical_material(tmp_path, monkeypatch):
    p, chunks, paths, audit = setup(tmp_path)
    scheduler = SiblingScheduler(p, chunks, paths)
    front = chunks[1]
    monkeypatch.setattr('sn_slicer.layer_schedule.fork_world',
                        lambda world: pytest.fail('No other front can be affected'))
    try:
        scheduler.stream(front).fill(1)
        assert scheduler.score(front, [front], 1.) == (0, 0, 0, 0, 0., 0., 0, 'a')
        assert scheduler.probe_coverage['a'] == {}
    finally:
        audit.close()


def test_side_front_distinguishes_common_axis_sections_from_a_turn():
    chunk=Chunk('c',trimesh.creation.box(),np.eye(4))
    def batches(normal):return [[(0,(SimpleNamespace(layer=0),SimpleNamespace(normals=np.asarray([normal]))))]]
    assert SiblingScheduler.side_front(chunk,batches([0.,0.,1.]))==0.
    assert SiblingScheduler.side_front(chunk,batches([0.,.5,np.sqrt(.75)]))==pytest.approx(.5)


def test_side_front_measures_sections_even_with_unchanged_axial_normals():
    chunk=Chunk('c',trimesh.creation.box(),np.eye(4))
    square=np.array([[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])
    def batch(points):
        mapped=SimpleNamespace(points=points,normals=np.tile([0.,0.,1.],(len(points),1)))
        return [(0,(SimpleNamespace(layer=0),mapped))]
    straight=[batch(square+[0.,0.,z]) for z in (0.,.4)]
    assert SiblingScheduler.side_front(chunk,straight)==0.
    drifting=[batch(square),batch(square+[.3,0.,.4])]
    assert SiblingScheduler.side_front(chunk,drifting)==pytest.approx(.6)
    tilted=square.copy();tilted[:,2]=tilted[:,0]*.5
    assert SiblingScheduler.side_front(chunk,[batch(tilted)])>0.


def test_forecast_options_count_certified_endpoints_not_euler_aliases(tmp_path):
    p,chunks,paths,audit=setup(tmp_path)
    first=SimpleNamespace(endpoint_key=(b'bed',b'head',b'xyz'))
    alias=SimpleNamespace(endpoint_key=first.endpoint_key)
    alternative=SimpleNamespace(endpoint_key=(b'other',b'head',b'xyz'))
    generic1=SimpleNamespace(endpoint_key=None);generic2=SimpleNamespace(endpoint_key=None)
    p.kinematics=SimpleNamespace(home=np.zeros(9),solve=lambda *a,**k:[first,alias,alternative,generic1,generic2])
    try:
        scheduler=SiblingScheduler(p,chunks,paths)
        result=scheduler.options(chunks[1],0,0,(np.zeros(3),[0.,0.,1.],[1.,0.,0.]))
        assert len(result)==4
        assert result[0] is first and result[1] is alternative
        assert result[2] is generic1 and result[3] is generic2
    finally:audit.close()


def test_access_probes_cover_all_siblings_before_deeper_witnesses(tmp_path):
    p,chunks,paths,audit=setup(tmp_path)
    siblings=[Chunk(name,trimesh.creation.box(),np.eye(4),parent='base') for name in ('a','b','c','d')]
    def sections(chunk):
        for layer in range(2):
            points=np.array([[-1.,0.,layer*.4],[0.,1.,layer*.4],[1.,0.,layer*.4]])
            yield SimpleNamespace(layer=layer,height=(layer+1)*.4),SimpleNamespace(points=points,normals=np.tile([0.,0.,1.],(3,1)))
    try:
        scheduler=SiblingScheduler(p,siblings,sections)
        for chunk in siblings:scheduler.stream(chunk).fill(2)
        work=list(scheduler.access_probes(siblings[0],siblings))
        assert [c.id for c,_,_,_ in work[:3]]==['b','c','d']
        assert all(number==0 for _,_,number,_ in work[:3])
        assert [c.id for c,_,_,_ in work[3:6]]==['b','c','d']
        assert all(number==1 for _,_,number,_ in work[3:6])
    finally:audit.close()


def test_timed_out_access_probe_is_unknown_not_blocked(tmp_path,monkeypatch):
    import sn_slicer.layer_schedule as scheduling
    p,chunks,_,audit=setup(tmp_path)
    p.kinematics=Kinematics(stress_machine());p.world=CollisionWorld(p.kinematics,p.settings,audit)
    def sections(chunk):
        points=np.array([[0.,0.,20.],[1.,0.,20.]])
        yield SimpleNamespace(layer=0,height=.4),SimpleNamespace(points=points,normals=np.tile([0.,0.,1.],(2,1)))
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(scheduling,'time',SimpleNamespace(monotonic=lambda:clock.now))
    try:
        scheduler=SiblingScheduler(p,chunks[1:3],sections)
        for c in chunks[1:3]:scheduler.stream(c).fill(1)
        def slow_options(*a):
            clock.now=2.;return [object()]
        monkeypatch.setattr(scheduler,'options',slow_options)
        score=scheduler.score(chunks[1],chunks[1:3],1.)
        assert score[0]==0 and score[2]==0 and score[3]>0
        assert scheduler.probe_coverage['a']['b']['checked_witnesses']==0
        assert scheduler.probe_coverage['a']['b']['unresolved_witnesses']>0
    finally:audit.close()


@pytest.mark.parametrize('previous',[[0.,0.,1.],[-1.,0.,0.]])
def test_prepared_source_references_do_not_depend_on_previous_contour(tmp_path,monkeypatch,previous):
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False)
    audit=Audit(settings,tmp_path)
    try:
        mesh=trimesh.creation.box();p=Planner(Document(mesh,'references','references',np.zeros(3)),stress_machine(),settings,audit)
        points=np.array([[0.,0.,.4],[1.,0.,.4],[2.,0.,.4]])
        normals=unit(np.array([[0.,0.,1.],[.01,0.,1.],[.02,0.,1.]]))
        path=PathSegment(points,0,'wall',.4,thickness=.4)
        mapped=MappedPath(points,normals,np.ones(3),points)
        p._target_start_normal=np.asarray(previous);observed=[]
        monkeypatch.setattr(p.support,'check_path',lambda *a,**k:object())
        monkeypatch.setattr(p,'travel_to',lambda *a,**k:None)
        monkeypatch.setattr(p,'print_segment',lambda *a,**k:observed.append(p._target_start_normal.copy()))
        p._plan_path(Chunk('c',mesh,np.eye(4)),path,mapped,np.pi*(p.machine.filament_diameter/2)**2,0)
        np.testing.assert_allclose(observed,normals[:-1],atol=1e-12)
    finally:audit.close()


def test_balanced_sibling_fronts_and_support_dependencies_replay(tmp_path,monkeypatch):
    p,chunks,paths,audit=setup(tmp_path)
    def score(self,chosen,siblings,deadline):return (0,chosen.id)
    monkeypatch.setattr(SiblingScheduler,'score',score)
    try:
        scheduler=SiblingScheduler(p,chunks,paths)
        order=[]
        for task in scheduler:
            order.append((task.chunk.id,[i for i,_ in task.cursor]))
        assert order==[('base',[0,1,2]),('a',[0]),('b',[0]),('a',[1]),('b',[1]),('a',[2]),('b',[2]),('cap',[0,1,2])]
        forced=SiblingScheduler(p,chunks,paths,scheduler.history)
        def forbidden(*args):raise AssertionError('recovery must replay actual saved choices')
        monkeypatch.setattr(SiblingScheduler,'score',forbidden)
        assert [(t.chunk.id,[i for i,_ in t.cursor]) for t in forced]==order
    finally:audit.close()


def test_changed_saved_schedule_is_not_silently_reordered(tmp_path):
    p,chunks,paths,audit=setup(tmp_path)
    try:
        with pytest.raises(PlanningError,match='dependency graph'):
            list(SiblingScheduler(p,chunks,paths,[{'chunk':'cap','whole':True,'layer':None}]))
    finally:audit.close()


def test_artificial_chart_stretch_does_not_advance_a_physical_sibling(tmp_path,monkeypatch):
    p,chunks,_,audit=setup(tmp_path)
    for chunk in chunks:chunk.support_points=np.array([[0.,0.,0.]])
    def paths(chunk):
        for layer in range(4):
            physical=(layer+1)*(.1 if chunk.id=='a' else .4)
            points=np.array([[-1.,0.,physical],[1.,0.,physical]])
            yield SimpleNamespace(layer=layer,height=(layer+1)*.4),SimpleNamespace(points=points,normals=np.tile([0.,0.,1.],(2,1)))
    # The more advanced sibling would otherwise win every travel/access tie.
    monkeypatch.setattr(SiblingScheduler,'score',lambda self,c,*args:(0 if c.id=='b' else 1,))
    try:
        scheduler=SiblingScheduler(p,chunks[1:3],paths)
        order=[]
        for task in scheduler:
            order.append(task.chunk.id);list(task.cursor)
        assert order[0]=='a' and order.index('b')>=1
        replay=SiblingScheduler(p,chunks[1:3],paths,scheduler.history)
        assert [task.chunk.id for task in replay]==order
    finally:audit.close()


def test_source_front_keeps_progress_on_a_returning_curve_and_ignores_sampling():
    def paths(dense=False,rotate=False):
        matrix=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]) if rotate else np.eye(3)
        for layer,center in enumerate(([0.,0.,1.],[1.,0.,1.],[1.,0.,0.])):
            points=np.array([[-.2,0.,0.],[.2,0.,0.]])+center
            if dense:points=np.vstack((points,np.repeat(points[:1],100,axis=0)))
            yield SimpleNamespace(layer=layer,height=layer*10.),SimpleNamespace(points=points@matrix.T)
    results=[]
    for dense,rotate in ((False,False),(True,False),(True,True)):
        stream=LayerStream(paths(dense,rotate),np.array([[0.,0.,0.]]));stream.fill(3)
        results.append([stream.fronts[i] for i in range(3)])
    for result in results:np.testing.assert_allclose(result,[1.,2.,3.])


def test_forecast_world_does_not_install_speculative_material(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        world=CollisionWorld(Kinematics(stress_machine()),settings,audit)
        world.deposit([0,0,1],[1,0,1]);world._index_pending()
        centers=np.asarray(world.centers).copy();blocks=dict(world._index_blocks)
        future=fork_world(world);future.deposit([20,0,1],[21,0,1]);future._index_pending()
        np.testing.assert_array_equal(world.centers,centers)
        assert world._index_blocks.keys()==blocks.keys()
        assert len(future.centers)>len(world.centers)
    finally:audit.close()


def test_future_access_uses_mapped_physical_height_and_volume_flow():
    settings=Settings()
    path=SimpleNamespace(thickness=.4,widths=None,extrusion=None)
    mapped=SimpleNamespace(points=np.array([[0.,0.,0.],[1.,0.,0.]]),
        source_points=np.array([[0.,0.,0.],[2.,0.,0.]]),volume_scales=np.array([2.,2.]),
        thickness_scales=np.array([.5,.5]))
    height,width=forecast_bead_dimensions(path,mapped,settings,2.4)
    assert height>=.2 and width>=3.6-1e-12
    mapped.thickness_scales=np.array([4.,4.]);height,width=forecast_bead_dimensions(path,mapped,settings,2.4)
    assert height>=1.6  # Nominal .4 mm must not hide a tall future field bead.


def test_unrestricted_resume_keeps_prefix_quality_and_removes_old_limit(tmp_path):
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner
    settings=Settings(record_state=False,override_quality_limit=True,override_normal_deviation_deg=20.)
    audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'policy','policy',np.zeros(3)),stress_machine(),settings,audit)
        resume=SimpleNamespace(instructions=[],beads={},checkpoint={'fallbacks':0,
            'quality_degradation':{'segments':3,'maximum_degrees':9.75,'limit_degrees':12.,'override':False}})
        p._restore_prefix(resume)
        quality=p.plan.stats['quality_degradation']
        assert quality['segments']==3 and quality['maximum_degrees']==9.75
        assert quality['prefix_limit_degrees']==12. and quality['limit_degrees'] is None and quality['posture_policy']=='unrestricted'
    finally:audit.close()


def test_actual_stress01_stop_needs_bounded_normal_adjustment(tmp_path):
    # Exact target/profile from the user's preserved 20261113T201453 run.
    settings=Settings(record_state=False,visual_enabled=False);audit=Audit(settings,tmp_path)
    point=np.array([-1.7751861912573277,16.0418643694164,16.85800996244486])
    normal=unit([-.07617366211806757,.9649677191768782,-.25106746931073337])
    tangent=np.array([9.611238582477967e-7,-.5152603175861619,-.8570337246106968])
    guide=unit(np.array([0.,0.,1.])-normal*normal[2])
    try:
        kin=Kinematics(stress_machine());world=CollisionWorld(kin,settings,audit)
        for degrees,expected in ((0,False),(3,False),(6,True)):
            target=normal*np.cos(np.deg2rad(degrees))+guide*np.sin(np.deg2rad(degrees))
            candidates=kin.solve(point,target,tangent,kin.home,settings,audit,rotary=False,broad=True)
            assert bool(any(world.check_pose(c.pose,point).clear for c in candidates))==expected
    finally:audit.close()


@pytest.mark.parametrize('fallback,override,degrees', [(False,False,0.),(True,False,12.),(True,True,20.)])
def test_saved_quality_controls_cannot_restrict_orientation(fallback,override,degrees):
    from sn_slicer.quality import normal_quality_limit
    settings=Settings(quality_fallback=fallback,override_quality_limit=override,
                      normal_degradation_limit_deg=degrees,override_normal_deviation_deg=degrees)
    assert normal_quality_limit(settings)==180.


@pytest.mark.parametrize('degrees',[0.,60.,90.,120.,180.])
def test_bead_height_proposal_remains_finite_at_perpendicular_and_inverted_postures(degrees):
    from sn_slicer.quality import deposition_height
    height=deposition_height(.4,degrees)
    assert np.isfinite(height) and .4-1e-12<=height<=1.2+1e-12
    if degrees==180.:assert height==.4


def test_lookahead_prints_endangered_branch_before_obstructing_material(tmp_path):
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,
                      schedule_choice_seconds=10.,schedule_lookahead_layers=1,schedule_pose_samples=1)
    audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(stress_machine());world=CollisionWorld(kin,settings,audit)
        p=SimpleNamespace(settings=settings,audit=audit,kinematics=kin,world=world)
        chunks=[Chunk('obstructor',trimesh.creation.box(),np.eye(4),parent='base'),
                Chunk('endangered',trimesh.creation.box(),np.eye(4),parent='base')]
        def paths(chunk):
            z=46. if chunk.id=='obstructor' else 20.
            points=np.array([[-.2,0.,z],[.2,0.,z]])
            yield SimpleNamespace(layer=0,height=.4),SimpleNamespace(points=points,normals=np.tile([0.,0.,1.],(2,1)))
        scheduler=SiblingScheduler(p,chunks,paths)
        tasks=iter(scheduler);first=next(tasks)
        assert first.chunk.id=='endangered'
        assert not world.centers  # Lookahead cannot install future plastic.
    finally:audit.close()


def test_real_interleaved_native_job_resumes_same_material_and_commands(tmp_path):
    from sn_slicer.geometry import Document
    from sn_slicer.math3d import translation
    from sn_slicer.planner import Planner
    from sn_slicer.recovery import load_saved_slice
    base=trimesh.creation.box([32.,4.,.8]);base.apply_translation([0.,0.,.4])
    chunks=[Chunk('base',base,np.eye(4))];solids=[base]
    for name,x in (('a',-12.),('b',12.)):
        post=trimesh.creation.box([3.,3.,1.2]);post.apply_translation([0.,0.,.6])
        matrix=translation([x,0.,.8]);part=post.copy();part.apply_transform(matrix);solids.append(part)
        support=post.vertices[np.abs(post.vertices[:,2])<1e-8]
        chunks.append(Chunk(name,post,matrix,parent='base',support_points=support))
    document=Document(trimesh.util.concatenate(solids),'two-posts','two-posts',np.zeros(3))
    settings=Settings(record_state=True,record_replay=False,visual_enabled=False,fast_slicing=False,
                      walls=1,infill=1.,solid_layers=0,output_directory=str(tmp_path/'out'))
    first=Audit(settings,tmp_path/'first')
    try:original=Planner(document,stress_machine(),settings,first).run(chunks=chunks)
    finally:first.close()
    saved=load_saved_slice(first.state_path)
    checkpoint=next(c for c in saved.checkpoints if c['chunk']=='b' and c['contour']>0 and c['schedule_count']>=3)
    resume=saved.at(checkpoint['instructions'])
    assert len(resume.selection_history)>=3
    second=Audit(settings,tmp_path/'second')
    try:
        p=Planner(saved.document,saved.machine,saved.settings,second)
        restored=p.run(chunks=chunks,resume=resume)
        assert restored.instructions==original.instructions
    finally:second.close()


def test_saved_partial_parent_schedule_walks_geometry_before_material_is_restored(tmp_path, monkeypatch):
    settings = Settings(parallel_slicing=True, record_state=False)
    audit = Audit(settings, tmp_path)
    planner = SimpleNamespace(settings=settings, audit=audit)
    chunks = [Chunk('base', trimesh.creation.box(), np.eye(4)),
              Chunk('branch', trimesh.creation.box(), np.eye(4), parent='base')]
    def paths(chunk):
        layers = (0,1) if chunk.id == 'base' else (0,)
        for layer in layers:
            points = np.array([[0.,0.,float(layer)],[1.,0.,float(layer)]])
            yield SimpleNamespace(layer=layer, height=float(layer)), SimpleNamespace(points=points)
    def too_early(*_):
        raise AssertionError("Saved material should be restored before probing live contact")
    monkeypatch.setattr(SiblingScheduler, '_attachment_ready', too_early)
    schedule = [{'chunk': 'base', 'whole': False, 'layer': 0},
                {'chunk': 'branch', 'whole': False, 'layer': 0},
                {'chunk': 'base', 'whole': False, 'layer': 1}]
    try:
        tasks = list(SiblingScheduler(planner, chunks, paths, schedule))
        assert [task.chunk.id for task in tasks] == ['base','branch','base']
        with pytest.raises(PlanningError, match="dependency graph"):
            next(iter(SiblingScheduler(planner, chunks, paths, schedule[1:])))
    finally:
        audit.close()


def test_subdivision_cannot_redefine_a_degraded_pose_as_the_intended_source(tmp_path,monkeypatch):
    from sn_slicer.geometry import Document
    from sn_slicer.kinematics import Candidate
    from sn_slicer.planner import Planner
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        p=Planner(Document(trimesh.creation.box(),'reference','reference',np.zeros(3)),stress_machine(),settings,audit)
        p.q[:3]=[1.,0.,40.];p.q[7]=10.;p.current_point=np.array([1.,0.,40.])
        intended=np.array([0.,0.,1.]);p._target_start_normal=intended.copy()
        q=p.q.copy();q[:3]=[0.,2.,40.];q[5]=90.;q[7]=0.
        candidate=Candidate(p.kinematics.forward(q),(0.,0.,0.,1.,1),0.,0.,0.,False)
        monkeypatch.setattr(p,'_deposition_candidate_groups',lambda *args:iter([([candidate],'conventional')]))
        monkeypatch.setattr(p,'_align_clearance_pose',lambda *args:False)
        # Isolate source-reference subdivision; real contact screening has
        # separate accepted/rejected-material regressions.
        monkeypatch.setattr(p,'_aligned_support',lambda *args:None)
        ordinary=p._print_segment;children=[]
        class ObservedChild(Exception):pass
        def observe(point,normal,tangent,rotary,extrusion,depth,budget):
            if depth:
                children.append(normal.copy());raise ObservedChild()
            return ordinary(point,normal,tangent,rotary,extrusion,depth,budget)
        monkeypatch.setattr(p,'_print_segment',observe)
        with pytest.raises(ObservedChild):p.print_segment(np.array([2.,0.,40.]),intended,np.array([1.,0.,0.]),False,.1)
        np.testing.assert_allclose(children[0],intended,atol=1e-12)
        assert not p.plan.instructions
    finally:audit.close()


def test_known_all_choices_block_sibling_access_fails_closed(tmp_path, monkeypatch):
    p, chunks, paths, audit = setup(tmp_path)
    try:
        def confirmed_blockage(self, chosen, siblings, deadline):
            return (1, 1, 1, 0, 0, 0, 0, chosen.id)
        monkeypatch.setattr(SiblingScheduler, 'score', confirmed_blockage)
        with pytest.raises(PlanningError) as raised:
            for task in SiblingScheduler(p, chunks, paths):
                list(task.cursor)
        assert raised.value.code == 'SCHEDULE_ACCESS_RISK'
    finally:
        audit.close()
