import numpy as np
import trimesh

from sn_slicer.config import Settings
from sn_slicer.conventional import conventional_paths
from sn_slicer.deposition_routes import BeadRouteSpace, TargetRouteSpace


def test_target_route_space_spans_transverse_normals_and_independent_roll():
    space = TargetRouteSpace.at(np.array([2., 3., 5.]), np.array([0., 1., 0.]), np.array([1., 0., 0.]))
    n, heading = space.frame(np.pi/2, np.pi/2, .37)
    n2, heading2 = space.frame(np.pi/2, np.pi/2, .37+np.pi/2)
    np.testing.assert_allclose(n, [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(n2, n)
    assert abs(heading@n) < 1e-12 and abs(heading@heading2) < 1e-12
    np.testing.assert_allclose(space.frame(np.pi, .73)[0], -space.up, atol=1e-12)


def test_deposition_proposals_try_small_tilts_and_keep_both_sideways_directions():
    space = TargetRouteSpace.at(np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]))
    poses = list(space.samples(10, near_spacing=np.deg2rad(3.)))
    normals = np.array([normal for normal, _ in poses])
    closeness = normals @ space.up
    assert np.all(np.diff(closeness) <= 1e-12)
    np.testing.assert_allclose(closeness[:4], np.cos(np.deg2rad(3.)))
    assert any(np.allclose(n, [0, 1, 0]) for n in normals)
    assert any(np.allclose(n, [0, -1, 0]) for n in normals)
    assert closeness[-1] < 0


def test_sideways_route_preserves_bead_center_and_volume_at_continuous_tilts():
    centers = np.array([[1., -3., 4.], [1., 7., 4.]])
    space = BeadRouteSpace(centers, np.array([0., 0., 1.]), np.array([1., 0., 0.]), .32, .46)
    for tilt in np.deg2rad([0., 17.3, 65.5, 90., -90.]):
        normal, height, width = space.section(tilt)
        np.testing.assert_allclose(height*width, .32*.46)
        np.testing.assert_allclose(space.point(.37, tilt)-normal*height/2, centers[0]+.37*(centers[1]-centers[0]))
    np.testing.assert_allclose(space.section(np.pi/2)[0], [1, 0, 0], atol=1e-15)
    assert space.envelope_error(np.pi/2) < 1e-15


def test_cavity_closure_rows_advance_from_rim_in_source_order():
    class Audit:
        def emit(self, *args, **kwargs): pass
        def checkpoint(self): pass
    mesh = trimesh.creation.box([12, 12, 8])
    mesh.apply_translation([0, 0, 4])
    for fast in (True, False):
        paths = list(conventional_paths(mesh, Settings(hollow=True, fast_slicing=fast, solid_layers=3),
                                        Audit(), centered_sections=True))
        rows = [path for path in paths if path.front is not None]
        assert {p.layer for p in rows} == {17}
        positions = [p.points[0, :2]@p.front for p in rows]
        assert len(rows) > 10 and np.all(np.diff(positions) > 0)


def test_joint_circle_uses_declared_period_and_checks_whole_turn(tmp_path):
    from sn_slicer.audit import Audit
    from sn_slicer.circle_path import joint_circle
    from sn_slicer.config import default_machine
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner

    machine = default_machine()
    yaw = machine.axes.pop()
    yaw.name = 'platter'
    yaw.transforms[0].amount = '19-2*q'
    machine.axes.insert(0, yaw)
    mesh = trimesh.creation.cylinder(radius=6, height=4)
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        planner = Planner(Document(mesh, 'round', 'test', np.zeros(3)), machine, settings, audit)
        kin = planner.kinematics
        assert kin.generic_ik.single_turn_periods == {0: 180.}
        center = np.array([0., 0., 1.])
        up = np.array([0., 0., 1.])
        radius = 5.
        orbit = joint_circle(planner, center, up, center+[radius, 0, 0], 1., .004)
        assert orbit is not None and orbit.axis == 0 and abs(orbit.turn) == 180.
        assert orbit.arrival
        for fraction in np.linspace(0, 1, 43):
            t = fraction*2*np.pi
            point = center + radius*np.array([np.cos(t), np.sin(t), 0.])
            tangent = np.array([-np.sin(t), np.cos(t), 0.])
            endpoint = orbit.candidate(kin, fraction, point, up, tangent, planner.q)
            assert endpoint.position_error < 1e-6 and endpoint.tangent_error < 1e-4
            assert (endpoint.pose.q >= kin.minimum).all() and (endpoint.pose.q <= kin.maximum).all()
        # An offset contour needs other joints to move as well.
        off_center = center+[3., 2., 0.]
        assert joint_circle(planner, off_center, up, off_center+[radius, 0, 0], 1., .004) is None
    finally:
        audit.close()


def test_coupled_rotation_expression_cannot_certify_single_joint_orbit():
    from sn_slicer.config import default_machine, Transform
    from sn_slicer.kinematics import Kinematics
    machine = default_machine()
    machine.axes[-1].transforms.append(Transform(kind='translate', vector=('q*q/10000','0','0')))
    assert Kinematics(machine).generic_ik.single_turn_periods == {}


def test_split_terrace_advances_from_both_supported_sides():
    from shapely.geometry import box
    from sn_slicer.conventional import PathSegment, _closing_row_order
    class Audit:
        def checkpoint(self): pass
    substrate = box(-3.5,-5.,-2.9,5.).union(box(2.9,-5.,3.5,5.))
    rows = []
    for x in range(-3,4):
        gap = 3-abs(x)
        intervals = [(-4,4)] if not gap else [(-4,-gap), (gap,4)]
        for a,b in intervals:
            rows.append(PathSegment(np.array([[x,a,1.],[x,b,1.]]), 1, 'solid', 1., front=(1.,0.)))
    order = _closing_row_order(rows, 0, substrate, 1., Audit())
    assert len(set(order.values())) == len(rows)
    for row in rows:
        x = row.points[0,0]
        if 0 < abs(x) < 3:
            assert row.front == (-np.sign(x),0.)
            assert any(order[id(earlier)] < order[id(row)] and earlier.points[0,0] == x+np.sign(x)
                       for earlier in rows)


def test_new_inner_perimeters_follow_fill_from_deepest_to_shallowest():
    from itertools import groupby
    class Audit:
        def checkpoint(self): pass
        def emit(self, *args, **kwargs): pass
    base = trimesh.creation.box([16., 16., 4.])
    base.apply_translation([0.,0.,2.])
    column = trimesh.creation.box([6.,6.,4.])
    column.apply_translation([0.,0.,6.])
    mesh = trimesh.boolean.union([base, column], engine="manifold")
    settings = Settings(hollow=True, layer_height=.4, line_width=.45, walls=2, solid_layers=3)
    paths = conventional_paths(mesh, settings, Audit(), centered_sections=True)
    for _, group in groupby(paths, key=lambda p: p.layer):
        layer = list(group)
        active = [i for i,p in enumerate(layer) if p.front is not None]
        if active and layer[-1].role == "wall":
            inner = [np.max(np.abs(p.points[:, :2])) for p in layer[max(active)+1:] if p.role == "wall"]
            opening = 3.-2*settings.walls*settings.line_width
            np.testing.assert_allclose(inner, [opening+.45*1.5, opening+.45*.5], atol=1e-8)
            return
    raise AssertionError("The terrace contained no closing inner perimeter")


def test_mapped_field_tries_direct_general_joint_motion_before_broad_search(tmp_path, monkeypatch):
    from sn_slicer.audit import Audit
    from sn_slicer.config import Axis, Transform, default_machine
    from sn_slicer.geometry import Document
    from sn_slicer.kinematics import Candidate
    from sn_slicer.planner import Planner
    from sn_slicer.quality import pose_quality

    machine = default_machine()
    machine.axes.append(Axis(name='HeadPitch', component='nozzle',
                             transforms=[Transform(vector=('1','0','0'))]))
    settings = Settings(record_state=False)
    audit = Audit(settings, tmp_path)
    try:
        mesh = trimesh.creation.box()
        planner = Planner(Document(mesh, 'field', 'field', np.zeros(3)), machine, settings, audit)
        kin = planner.kinematics
        start = np.array([0.,0.,2.])
        point = start+[1.,0.,0.]
        normal = np.array([0.,0.,1.])
        tangent = np.array([1.,0.,0.])
        planner.q[3], planner.q[-1] = 11., 10.
        bed = kin.forward(planner.q).frames[machine.bed]
        planner.q[:3] = bed[:3,:3]@start
        planner.current_point = start
        planner._field_active = True
        planner._target_start_normal = normal
        q = planner.q.copy()
        q[0], q[-1] = 1., 11.
        pose = kin.forward(q)
        candidate = Candidate(pose, pose_quality(kin, pose, bed[:3,:3]@point, planner.q), 0., 0., 0., False)
        def candidates(*_, broad=False, expand=True):
            assert not broad and not expand
            return [candidate]
        monkeypatch.setattr(planner, '_candidates', candidates)
        groups = planner._deposition_candidate_groups(point, normal, tangent, False)
        # Local affine and normal-following options precede the narrow IK
        # result. Both improve the approach angle at equal displacement and TCP.
        held, moving, narrow = (next(groups)[0] for _ in range(3))
        assert len(held) == len(moving) == len(narrow) == 1
        assert narrow[0] is candidate
        assert held[0].score[:3] < moving[0].score[:3] < candidate.score[:3]
        for option in (held[0], moving[0]):
            np.testing.assert_allclose([option.score[0], option.score[2]],
                                       [candidate.score[0], candidate.score[2]], atol=1e-10)
    finally:
        audit.close()
