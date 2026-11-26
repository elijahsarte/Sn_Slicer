import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings, default_machine
from sn_slicer.geometry import Document, geometry_mesh
from sn_slicer.planner import Planner
from sn_slicer.snapshot import StateReader
from sn_slicer.solid_boolean import boolean
from sn_slicer.support import MaterialSupport, verify_program_support


@pytest.mark.parametrize('actual_supported',[True,False])
def test_nominal_support_failure_defers_to_mandatory_executed_contact(tmp_path,monkeypatch,actual_supported):
    from sn_slicer.chunks import Chunk
    from sn_slicer.conventional import PathSegment
    from sn_slicer.field import MappedPath
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,fast_slicing=False)
    audit=Audit(settings,tmp_path)
    try:
        mesh=trimesh.creation.box();p=Planner(Document(mesh,'nominal','nominal',np.zeros(3)),default_machine(),settings,audit)
        points=np.array([[-1.,0.,.4],[1.,0.,.4]])
        path=PathSegment(points,0,'wall',.4,thickness=.4)
        mapped=MappedPath(points,np.tile([0.,0.,1.],(2,1)),np.ones(2),points)
        chunk=Chunk('c',mesh,np.eye(4));p._context.update(chunk='c',layer=0,role='wall')
        actual=p.support.check_path;calls=[]
        def assess(*args,**kwargs):
            calls.append(1)
            if len(calls)==1 or not actual_supported:
                raise PlanningError('UNSUPPORTED_DEPOSITION','Nominal or executed contact fails',unsupported_samples=1)
            return actual(*args,**kwargs)
        monkeypatch.setattr(p.support,'check_path',assess)
        if actual_supported:
            assert p._plan_path(chunk,path,mapped,np.pi*(p.machine.filament_diameter/2)**2,0)
            assert any(i.kind=='extrude' for i in p.plan.instructions)
        else:
            with pytest.raises(PlanningError) as failure:p._plan_path(chunk,path,mapped,np.pi*(p.machine.filament_diameter/2)**2,0)
            assert failure.value.code=='UNSUPPORTED_DEPOSITION'
            assert not any(i.kind=='extrude' for i in p.plan.instructions)
        assert len(calls)>1
    finally:audit.close()


def test_rounded_track_end_supports_exactly_its_deposited_footprint():
    support=MaterialSupport(Settings(layer_height=.4,line_width=.45),None)
    support.add(np.array([0.,0.,.4]),np.array([1.,0.,.4]),np.array([0.,0.,1.]),.4)
    # At .1 layer height, the old uncapped box has a .20mm gap > .12
    # allowance. The modeled circular join reaches to X=1.225 itself.
    assert support.contacts([[1.2,0.,.5]],[[0.,0.,1.]],.1)[0]
    assert not support.contacts([[1.36,0.,.5]],[[0.,0.,1.]],.1)[0]
    support.planar_layers={}
    assert support.contacts([[1.2,0.,.5]],[[0.,0.,1.]],.1)[0]
    support.copy_material(0,[1.])
    assert support.contacts([[1.2,0.,1.5]],[[0.,0.,1.]],.1)[0]


def test_contact_directed_normal_uses_real_material_without_mutating_it():
    support=MaterialSupport(Settings(layer_height=.4,line_width=.45),None)
    support.add(np.array([0.,-.9,.4]),np.array([1.,-.9,.4]),np.array([0.,0.,1.]),.4)
    point=np.array([.5,0.,.8]);reference=np.array([0.,0.,1.]);height=.4
    assert not support.contacts([point],[reference],height)[0]
    before=len(support.beads)
    normals=support.normal_proposals(point,reference,height)
    assert normals and len(support.beads)==before
    from sn_slicer.quality import deposition_height
    for normal in normals:
        error=np.degrees(np.arccos(np.clip(normal@reference,-1.,1.)))
        assert support.contacts([point],[normal],deposition_height(height,error))[0]


def test_contact_directed_normals_admit_an_inverted_deposition():
    support=MaterialSupport(Settings(layer_height=.4),None)
    support.add(np.array([0.,0.,.4]),np.array([1.,0.,.4]),np.array([0.,0.,1.]),.4)
    point=np.array([.5,0.,-.4]);reference=np.array([0.,0.,1.])
    assert not support.contacts([point],[reference],.4)[0]
    normals=support.normal_proposals(point,reference,.4)
    assert any(n@reference<-.999999 for n in normals)


@pytest.mark.parametrize('capsule',[False,True])
def test_batched_slab_geometry_matches_scalar_rotated_solids(capsule):
    from scipy.spatial.transform import Rotation
    from sn_slicer.support import _slab_lateral_distances,_box_slab_lateral_distance,_capsule_slab_lateral_distance
    from sn_slicer.math3d import unit
    rng=np.random.default_rng(4182);count=137
    centers=rng.uniform(-2.,2.,(count,3));axes=Rotation.random(count,random_state=rng).as_matrix()
    halves=rng.uniform(.05,.7,(count,3));point=np.array([.2,-.4,.1]);normal=unit([-.2,.4,.9])
    actual=_slab_lateral_distances(centers,axes,halves,point,normal,.02,capsule)
    scalar=_capsule_slab_lateral_distance if capsule else _box_slab_lateral_distance
    expected=np.array([scalar(c,a,h,point,normal,.02) for c,a,h in zip(centers,axes,halves)])
    np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-11)
    assert np.isfinite(actual).any() and np.isinf(actual).any()


def test_contact_witnesses_are_lazy_and_list_prefix_does_not_hide_later_geometry(monkeypatch):
    support=MaterialSupport(Settings(layer_height=.4),None)
    for y in (-.9,-.7,-.5,.5,.7,.9):support.add(np.array([0.,y,.4]),np.array([1.,y,.4]),np.array([0.,0.,1.]),.4)
    point=np.array([.5,0.,.8]);reference=np.array([0.,0.,1.]);calls=[];original=support.contacts
    def counted(*a,**k):calls.append(1);return original(*a,**k)
    monkeypatch.setattr(support,'contacts',counted)
    stream=support.iter_normal_proposals(point,reference,.4)
    assert not calls
    complete=list(stream);prefix=support.normal_proposals(point,reference,.4,limit=12)
    assert len(complete)>12
    np.testing.assert_array_equal(prefix,complete[:12])
    rejected=list(support.iter_normal_proposals(point,reference,.4,admissible=lambda n:False))
    assert rejected==[]


def test_rounded_end_has_a_tilted_slab_witness_when_nearest_point_is_outside():
    support=MaterialSupport(Settings(layer_height=.4,line_width=.45),None)
    support.add(np.array([0.,0.,.4]),np.array([1.,0.,.4]),np.array([0.,0.,1.]),.4)
    # Query underside X=1.2,Y=.2 intersects the round end through the
    # contact slab, even though the unconstrained nearest circle point's
    # X gap exceeds .02mm. This exercises the inscribed-prism fallback.
    assert support.contacts([[1.3,.2,.2]],[[1.,0.,0.]],.1)[0]
    assert not support.contacts([[1.3,.5,.2]],[[1.,0.,0.]],.1)[0]


def test_tilted_bead_uses_an_existing_slab_witness_not_only_nearest_point():
    from sn_slicer.support import _box_slab_lateral_distance
    c=np.sqrt(.5)
    axes=np.array([[1.,0.,0.],[0.,c,-c],[0.,c,c]])
    center=np.array([0.,.3,-.1]);half=np.array([.5,.2,.05])
    p=np.zeros(3);n=np.array([0.,0.,1.])
    nearest=center+axes@np.clip(axes.T@(p-center),-half,half)
    assert abs(nearest@n)>.16 # The former single witness rejects this box.
    witness=center+axes@np.array([0.,.1/c-.05,.05])
    assert abs(witness@n)<1e-12 and np.linalg.norm(witness)<.4
    distance=_box_slab_lateral_distance(center,axes,half,p,n,.02)
    assert .29<distance<.34
    settings=Settings(layer_height=.4,max_overhang=45)
    material=MaterialSupport(settings,None)
    material.beads.append((center,axes,half))
    extent=np.abs(axes)@half
    material.index.insert(0,tuple(center-extent)+tuple(center+extent))
    assert material.contacts([[0.,0.,.4]],[n],.4)[0]
    assert not material.contacts([[0.,0.,.2]],[n],.2)[0] # Lateral bound unchanged.
    assert not material.contacts([[0.,0.,1.]],[n],.4)[0] # No axial slab contact.


def test_box_slab_rejects_empty_intersection_and_handles_degenerate_projection():
    from sn_slicer.support import _box_slab_lateral_distance
    n=np.array([0.,0.,1.]);origin=np.zeros(3)
    assert np.isinf(_box_slab_lateral_distance(np.array([0.,0.,-1.]),np.eye(3),np.full(3,.1),origin,n,.02))
    # The slab touches exactly one face. Its planar square is still valid.
    assert _box_slab_lateral_distance(np.array([.4,0.,-.12]),np.eye(3),np.full(3,.1),origin,n,.02)==pytest.approx(.3)


def test_overhang_scan_does_not_hide_a_steep_first_attachment_layer():
    from sn_slicer.chunks import _support_transition
    mesh = trimesh.creation.box([2, 2, 1])
    mesh.apply_translation([0, 0, .5])
    mesh.vertices[mesh.vertices[:, 2] > .5, 0] *= 2.5
    assert _support_transition(mesh, Settings(layer_height=.25)) is not None


def test_bulk_recovery_index_preserves_oriented_material_contacts():
    settings=Settings(layer_height=.4)
    normal=MaterialSupport(settings,None);bulk=MaterialSupport(settings,None)
    bulk.bulk_loading=True
    for height in (.4,.8,1.2):
        for y in (-1.,0.,1.):
            for target in (normal,bulk):
                target.add(np.array([-2.,y,height]),np.array([2.,y,height+.1]),np.array([.02,0.,1.]),.4,.5)
    bulk.finish_bulk_load()
    rng=np.random.default_rng(941)
    points=rng.uniform([-3.,-2.,.1],[3.,2.,1.8],(1000,3))
    normals=np.tile([.02,0.,1.],(len(points),1))
    np.testing.assert_array_equal(normal.contacts(points,normals,.4),bulk.contacts(points,normals,.4))


def test_planar_footprint_cache_matches_general_material_queries():
    settings = Settings(layer_height=.4)
    support = MaterialSupport(settings, None)
    normal = np.array([0., 0., 1.])
    for top in (.4, .8, 1.2):
        for y in (-1., 0., 1.):
            support.add(np.array([-2., y, top]), np.array([2., y, top]), normal, .4, width=.5)
    rng = np.random.default_rng(21)
    points = rng.uniform([-3., -2., .2], [3., 2., 1.8], (2000, 3))
    normals = np.tile(normal, (len(points), 1))
    cached = support.contacts(points, normals, .4)
    layers = support.planar_layers
    support.planar_layers = {}
    np.testing.assert_array_equal(cached, support.contacts(points, normals, .4))
    support.planar_layers = layers
    # New material on an already-queried plane invalidates its footprint cache.
    support.add(np.array([3., 3., .8]), np.array([4., 3., .8]), normal, .4)
    probe = np.array([[3.5, 3., 1.2]])
    assert support.contacts(probe, normal[None], .4)[0]


def test_indexed_curved_bead_footprints_match_general_box_distances():
    settings = Settings(layer_height=.25)
    support = MaterialSupport(settings, None)
    normal = np.array([0., 0., 1.])
    theta = np.linspace(0, 2*np.pi, 257)
    ring = np.column_stack((3*np.cos(theta), 2*np.sin(theta), np.full(len(theta), .25)))
    for a, b in zip(ring[:-1], ring[1:]):
        support.add(a, b, normal, .25)
    rng = np.random.default_rng(10)
    probes = rng.uniform([-4., -3., .3], [4., 3., .6], (5000, 3))
    normals = np.tile(normal, (len(probes), 1))
    indexed = support.contacts(probes, normals, .25)
    support.planar_layers = {}
    np.testing.assert_array_equal(indexed, support.contacts(probes, normals, .25))


def test_planar_support_distance_keeps_round_corner_allowance():
    settings = Settings(layer_height=.25)
    support = MaterialSupport(settings, None)
    normal = np.array([0., 0., 1.])
    support.add(np.array([0., 0., .25]), np.array([1., 0., .25]), normal, .25)
    radius = .25*np.tan(np.deg2rad(settings.max_overhang))+support.tolerance
    # Between vertices of a polygonal buffer approximation, but inside the
    # true distance allowance around the accepted bead's corner.
    offset = radius*(1-1e-5)*np.array([np.cos(np.pi/64), np.sin(np.pi/64)])
    probe = np.array([[1+offset[0], settings.line_width/2+offset[1], .5]])
    assert support.contacts(probe, normal[None], .25)[0]
    support.planar_layers = {}
    assert support.contacts(probe, normal[None], .25)[0]


def test_unsupported_cantilever_blocks_export_and_proposes_supports(tmp_path):
    stem = trimesh.creation.box([2, 2, 2]); stem.apply_translation([0, 0, 1])
    cap = trimesh.creation.box([6, 2, 1]); cap.apply_translation([0, 0, 2.5])
    mesh = boolean([stem, cap], 'union')
    settings = Settings(layer_height=.5, walls=1, infill=1, solid_layers=0, chunking=False,
                        field_enabled=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, 'cantilever', 'cantilever', np.zeros(3)), default_machine(), settings, audit)
    try:
        with pytest.raises(PlanningError) as error:
            planner.run()
        assert error.value.code == 'UNSUPPORTED_DEPOSITION'
        assert error.value.details['role'] == 'wall'
        assert error.value.details['rejected_spans'][0]['reason'] == 'role_ineligible'
        assert not planner.plan.complete
    finally:
        audit.close()
    reader = StateReader(audit.state_path)
    try:
        report = reader.state('support_proposal')
        assert len(report['contacts']) > 0
        assert report['trigger'] == 'UNSUPPORTED_DEPOSITION'
        assert not report['supports_proven_necessary']
        assert report['columns'] == report['bed_plane_anchors'] + report['model_surface_anchors']
        assert report['first_blocked_contact']['underside_mm'] is not None
        assert np.all(np.asarray(report['contacts'])[:, 2] > np.asarray(report['anchors'])[:, 2])
        assert np.all(np.asarray(report['anchors'])[:, 2] >= 0)
    finally:
        reader.close()
    assert not list(tmp_path.glob('sliced_models/*.snjob'))


def test_terminal_fill_gap_reports_which_anchor_is_missing(tmp_path):
    settings = Settings(layer_height=.4, record_state=False, record_replay=False)
    support = MaterialSupport(settings, None)
    normal = np.array([0., 0., 1.])
    support.add([0., 0., .4], [1., 0., .4], normal, .4)
    audit = Audit(settings, tmp_path)
    try:
        with pytest.raises(PlanningError) as failure:
            support.check_path(np.array([[.5, 0., .8], [2., 0., .8]]), np.tile(normal, (2, 1)), .4, 'solid', audit,
                               {"chunk": "chunk-001", "layer": 7, "contour": 222})
        error = failure.value
        assert error.code == 'UNSUPPORTED_DEPOSITION'
        assert "chunk-001, layer 8, path 223 (solid)" in str(error)
        assert "no end anchor" in str(error)
        assert error.details["first_bead_underside_mm"][2] == pytest.approx(.4)
        assert error.details["lateral_overhang_allowance_mm"] == pytest.approx(.42)
        assert error.details["closest_horizontal_bead"]["footprint_distance_mm"] > .42
        assert error.details["rejected_spans"][0]["reason"] == "missing_end_anchor"
    finally:
        audit.close()


def test_only_bounded_straight_fill_can_bridge_existing_anchors(tmp_path):
    settings = Settings(layer_height=.4, record_state=False, record_replay=False)
    bed = geometry_mesh(default_machine().components[0].geometry)
    support = MaterialSupport(settings, bed)
    normal = np.array([0., 0, 1.])
    for x in (0., 4.):
        support.add([x, -1, .8], [x, 1, .8], normal, .4)
    points = np.array([[0., 0., 1.2], [4., 0., 1.2]])
    normals = np.tile(normal, (2, 1))
    audit = Audit(settings, tmp_path)
    try:
        assert support.check_path(points, normals, .4, 'infill', audit).bridges
        with pytest.raises(PlanningError):
            support.check_path(points, normals, .4, 'wall', audit)
        settings.max_bridge_span = 0
        with pytest.raises(PlanningError):
            support.check_path(points, normals, .4, 'infill', audit)
        support.add([0., 0., 5.], [2., 0., 5.], normal, .4)
        with pytest.raises(PlanningError):
            support.check_path(np.array([[2., 0., 5.], [4., 0., 5.]]), normals, .4, 'wall', audit)
    finally:
        audit.close()


def test_unreachable_tilt_is_reported_with_axis_limits(tmp_path):
    machine = default_machine(); machine.axes = machine.axes[:3]
    mesh = trimesh.creation.box([2, 2, 1]); mesh.apply_translation([0, 0, .5])
    settings = Settings(ik_seeds=1, ik_evaluations=10, record_state=False, record_replay=False)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(mesh, 'box', 'box', np.zeros(3)), machine, settings, audit)
        with pytest.raises(PlanningError) as error:
            planner.travel_to(np.array([0., 0., 1.]), np.array([0., 1., 0.]), np.array([1., 0., 0.]), False)
        assert error.value.code == 'BUILD_DIRECTION_UNREACHABLE'
        assert len(error.value.details['axes']) == 3
    finally:
        audit.close()


def test_saved_joint_commands_verify_independently_of_target_points(tmp_path):
    mesh = trimesh.creation.box([3, 3, 1.2]); mesh.apply_translation([0, 0, .6])
    settings = Settings(layer_height=.4, walls=1, infill=.2, record_state=False, record_replay=False)
    audit = Audit(settings, tmp_path)
    try:
        plan = Planner(Document(mesh, 'box', 'box', np.zeros(3)), default_machine(), settings, audit).run()
        for instruction in plan.instructions:
            instruction.point = [100, 100, 100]
        assert verify_program_support(plan, settings, audit)['checked']
        for instruction in plan.instructions:
            instruction.joints[2] += 10
        assert not verify_program_support(plan, settings, audit)['checked']
    finally:
        audit.close()


def test_short_rotary_transition_aligns_before_extruding(tmp_path):
    settings = Settings(layer_height=.25, instruction_math=True, record_state=False, record_replay=False,
                        allow_planar_fallback=False)
    mesh = trimesh.creation.box([8, 8, .25]); mesh.apply_translation([0, 0, .125])
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(mesh, 'short move', 'short move', np.zeros(3)), default_machine(), settings, audit)
        start = np.array([2., 0., .25])
        normal = np.array([0., 0., 1.])
        planner.travel_to(start, normal, np.array([0., 1., 0.]), True)
        end = start+[.003, 0., 0.]
        tangent = np.array([.5, np.sqrt(3)/2, 0.])
        amount = .003*.25*.45/(np.pi*(1.75/2)**2)
        planner.print_segment(end, normal, tangent, True, amount)
        moves = planner.plan.instructions
        assert sum(i.kind == 'extrude' for i in moves) == 1
        assert sum(i.kind == 'retract' for i in moves) >= 2
        assert moves[-1].extrusion == pytest.approx(amount, rel=1e-6)
        result = verify_program_support(planner.plan, settings, audit)
        assert result['checked']
    finally:
        audit.close()


@pytest.mark.parametrize('tilt',[0.,42.5])
def test_frozen_material_excludes_new_beads_and_survives_planar_cache_eviction(tilt):
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler('Y',tilt,degrees=True).as_matrix();normal=rotation@np.array([0.,0.,1.])
    support=MaterialSupport(Settings(layer_height=.4),None)
    old=np.array([[0.,0.,.4],[1.,0.,.4]])@rotation.T
    late=np.array([[10.,0.,.4],[11.,0.,.4]])@rotation.T
    support.add(*old,normal,.4);frozen=support.frozen()
    support.add(*late,normal,.4)
    probes=np.array([[.5,0.,.8],[10.5,0.,.8]])@rotation.T
    normals=np.tile(normal,(2,1))
    np.testing.assert_array_equal(frozen.contacts(probes,normals,.4),[True,False])
    np.testing.assert_array_equal(support.contacts(probes,normals,.4),[True,True])
    # Evict the original optional planar fast-cache entry in the live object.
    # The frozen view must retain precisely its original prefix either way.
    for z in np.arange(1.,5.,.4):support.add([20.,0.,z],[21.,0.,z],[0.,0.,1.],.4)
    np.testing.assert_array_equal(frozen.contacts(probes,normals,.4),[True,False])
    assert frozen._bead_limit==1 and len(support.beads)>2
    with pytest.raises(ValueError):frozen.add(*late,normal,.4)
    with pytest.raises(ValueError):frozen.finish_bulk_load()


def test_frozen_contact_witnesses_cannot_use_new_source_path_beads():
    support=MaterialSupport(Settings(layer_height=.4),None);frozen=support.frozen()
    support.add([0.,0.,.4],[1.,0.,.4],[0.,0.,1.],.4)
    point=np.array([.5,0.,.8]);normal=np.array([0.,0.,1.])
    assert support.normal_proposals(point,normal,.4)
    assert frozen.normal_proposals(point,normal,.4)==[]
@pytest.mark.parametrize('rotation',[0.,42.5])
def test_contact_is_invariant_to_splitting_bead_whose_center_is_above_query(rotation):
    from scipy.spatial.transform import Rotation
    from sn_slicer.support import MaterialSupport
    from sn_slicer.config import Settings
    matrix=Rotation.from_euler('Y',rotation,degrees=True).as_matrix()
    normal=matrix@np.array([1.,0.,0.]);bead_normal=matrix@np.array([0.,0.,1.])
    whole=MaterialSupport(Settings(),None);split=MaterialSupport(Settings(),None)
    ends=np.array([[-.3,0.,.05],[.7,0.,.05]])@matrix.T
    whole.add(*ends,bead_normal,.1,.4)
    points=np.linspace(ends[0],ends[1],6)
    for a,b in zip(points[:-1],points[1:]):split.add(a,b,bead_normal,.1,.4)
    top=normal*.4
    for material in (whole,split):
        assert material.contacts(top[None,:],normal[None,:],.4)[0]
        # Entire solid above the slab cannot support this query.
        outside=top-matrix@np.array([2.,0.,0.])
        assert not material.contacts(outside[None,:],normal[None,:],.4)[0]

def test_contact_witness_order_is_independent_of_spatial_index_tie_order():
    from types import SimpleNamespace
    from sn_slicer.support import MaterialSupport
    material=MaterialSupport(Settings(),None)
    material.add(np.array([-1.5,0.,0.]),np.array([-.5,0.,0.]),[0.,0.,1.],.2,.2)
    material.add(np.array([.5,0.,0.]),np.array([1.5,0.,0.]),[0.,0.,1.],.2,.2)
    original=material.index;sequences=[]
    try:
        for reverse in (False,True):
            def query(bounds,reverse=reverse):
                ids=list(original.intersection(bounds));return ids[::-1] if reverse else ids
            material.index=SimpleNamespace(intersection=query)
            sequences.append(list(material.iter_normal_proposals(np.array([0.,0.,.2]),np.array([0.,0.,1.]),.2)))
        assert sequences[0] and sequences[0][0][0]>0
        np.testing.assert_array_equal(sequences[0],sequences[1])
    finally:material.index=original;original.close()

def test_capsule_projection_keeps_all_clipped_support_witnesses():
    from scipy.spatial.transform import Rotation
    from sn_slicer.support import _capsule_projection, _possible_slab_contacts, _slab_lateral_distances

    random = np.random.default_rng(9429)
    centers = random.uniform(-1., 1., (128, 3))
    axes = Rotation.from_rotvec(random.normal(size=(len(centers), 3))).as_matrix()
    halves = random.uniform(.08, .35, (len(centers), 3))
    point = np.array([.05, .03, .1])
    tolerance, radius = .03, .21
    for normal in (np.array([0., 0., 1.]), np.array([2., 1., 3.])/np.sqrt(14.)):
        extent = _capsule_projection(np.einsum('nji,j->ni', axes, normal), halves)
        possible = _possible_slab_contacts(centers, axes, halves, point, normal,
                                           (centers-point)@normal, extent, radius, tolerance)
        box = _slab_lateral_distances(centers, axes, halves, point, normal, tolerance)
        cap = _slab_lateral_distances(centers, axes, halves, point, normal, tolerance, capsule=True)
        witnesses = (box <= radius) | (cap <= radius)
        assert witnesses.any() and not possible.all()
        assert possible[witnesses].all()
