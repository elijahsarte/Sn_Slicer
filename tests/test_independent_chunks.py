import copy

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.chunks import decompose, plane_test_chunks
from sn_slicer.config import Settings, default_machine
from sn_slicer.contours import classify_contour
from sn_slicer.export import export_program
from sn_slicer.geometry import Document
from sn_slicer.examples import demo_mesh
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Plan, Planner
from sn_slicer.preparation import certify_chunks, chunk_paths, prepare_parallel, read_paths


def quiet_settings(**kwargs):
    return Settings(record_state=False, record_replay=False, visual_enabled=False, log_steps=False, **kwargs)


def test_boundary_detection_invariant_to_tessellation_and_seam():
    for count in (24, 80, 1000):
        theta = np.linspace(.31, 2*np.pi+.31, count, endpoint=False)
        ring = np.c_[10*np.cos(theta), 6*np.sin(theta)]
        for shift in (0, count//3):
            points = np.roll(ring, shift, axis=0)
            points = np.vstack((points, points[0]))
            result = classify_contour(points)
            assert result.curved and result.segment_rotary.all()
            assert not classify_contour(points, intent="faceted").segment_rotary.any()
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
    assert not classify_contour(square).curved
    teeth = np.c_[np.arange(30), np.arange(30) % 2]
    assert not classify_contour(teeth).curved
    # Never close a straight open infill path into an artificial contour.
    assert not classify_contour(np.c_[np.arange(100), np.zeros(100)]).curved


def test_default_smoothing_bridges_short_mode_gaps_without_moving_points():
    theta = np.linspace(0, 2*np.pi, 240, endpoint=False)
    ring = np.c_[10*np.cos(theta), 10*np.sin(theta)]
    ring[4] *= 1.008
    ring = np.vstack((ring, ring[0])); saved = ring.copy()
    off = classify_contour(ring, smoothing=False)
    on = classify_contour(ring, smoothing=True, smoothing_length=2)
    assert on.segment_rotary.all()
    assert np.count_nonzero(on.segment_rotary) >= np.count_nonzero(off.segment_rotary)
    assert np.array_equal(ring, saved)


def test_mixed_perimeter_releases_winding_between_curved_runs(tmp_path):
    from shapely import union_all
    from shapely.geometry import Point, box
    from sn_slicer.geometry import mesh_from_polygon
    from sn_slicer.snapshot import StateReader

    holes = union_all([Point(x, y).buffer(.65, quad_segs=16) for x in (-4.9, 4.9) for y in (-4.9, 4.9)])
    mesh = mesh_from_polygon(box(-6, -6, 6, 6).difference(holes), 0, .25)
    s = quiet_settings(layer_height=.25, line_width=.45, walls=2, infill=0, solid_layers=0,
                       segment_length=1., chord_tolerance=.03)
    s.record_state = True
    audit = Audit(s, tmp_path)
    try:
        plan = Planner(Document(mesh, "mixed rim", "mixed", np.zeros(3)), default_machine(), s, audit).run()
    finally:
        audit.close()
    # The second offset wall joins four circular notches with long flat sides.
    # A whole-contour rotary lookahead rejected it before any collision check.
    reader = StateReader(audit.state_path)
    try:
        events = [reader.event(row[0]) for row in reader.db.execute(
            "SELECT sequence FROM events WHERE stage IN ('instruction','lookahead') ORDER BY sequence")]
        mixed = [e['data']['instruction'] for e in events if e['stage'] == 'instruction'
                 and e['context'].get('contour') == 1 and e['data']['instruction']['kind'] == 'extrude']
        assert any(i['mode'] == 'rotary' for i in mixed)
        assert any(i['mode'] == 'conventional' for i in mixed)
    finally:
        reader.close()
    assert plan.complete


def test_parallel_chunk_paths_equal_serial_and_fail_closed(tmp_path):
    s = quiet_settings(layer_height=2, walls=1, infill=.2, solid_layers=1, field_enabled=False, parallel_slicing=True)
    s.visual_enabled = True
    previews = []

    def capture(event):
        if "parallel_preparation" in event.get("visual", {}):
            previews.append(event["visual"]["parallel_preparation"])

    audit = Audit(s, tmp_path, callback=capture)
    try:
        mesh = demo_mesh("mushroom")
        chunks = decompose(mesh, s, audit)
        report = certify_chunks(chunks, mesh, s, audit)
        assert all(r["eligible"] for r in report["chunks"])
        parallel = prepare_parallel(chunks, s, audit, report)
        assert set(parallel) == {c.id for c in chunks}
        active = {}
        maximum = 0
        for update in previews:
            slot, chunk_id = update["slot"], update["chunk"]
            if update["action"] == "start":
                assert slot not in active
                active[slot] = chunk_id
                maximum = max(maximum, len(active))
            elif update["action"] == "done":
                assert active.pop(slot) == chunk_id
            else:
                assert active[slot] == chunk_id
                assert update["action"] in ("progress", "stage")
        assert maximum == 2 and not active
        for chunk in chunks:
            serial_paths = list(chunk_paths(chunk, s, audit))
            parallel_paths = list(read_paths(parallel[chunk.id]))
            assert len(serial_paths) == len(parallel_paths)
            for (a, am), (b, bm) in zip(serial_paths, parallel_paths):
                assert (a.layer, a.role, a.height, a.thickness) == (b.layer, b.role, b.height, b.thickness)
                for x, y in ((a.points,b.points), (am.points,bm.points), (am.normals,bm.normals), (am.volume_scales,bm.volume_scales)):
                    np.testing.assert_array_equal(x, y)
        bad = copy.deepcopy(chunks); bad[-1].parent = "missing"
        assert not any(r["eligible"] for r in certify_chunks(bad, mesh, s, audit)["chunks"])
        external = s.model_copy(update={"backend": "prusa"})
        assert not any(r["eligible"] for r in certify_chunks(chunks, mesh, external, audit)["chunks"])
    finally:
        audit.close()


def test_parallel_recovery_reuses_complete_worker_archives(tmp_path):
    s = quiet_settings(layer_height=2, walls=1, infill=.2, solid_layers=1,
                       field_enabled=False, parallel_slicing=True)
    mesh = demo_mesh("mushroom")
    original = Audit(s, tmp_path / "original")
    try:
        chunks = decompose(mesh, s, original)
        report = certify_chunks(chunks, mesh, s, original)
        prepared = prepare_parallel(chunks, s, original, report)
    finally:
        original.close()

    resumed = Audit(s, tmp_path / "resumed")
    try:
        producer = prepare_parallel(chunks, s, resumed, report, stream=True,
                                    resume_source=original.directory / "session.snlog")
        try:
            assert set(producer.results) == set(prepared)
            for chunk_id, path in prepared.items():
                assert producer.wait_for(chunk_id).read_bytes() == path.read_bytes()
                assert list(producer.iter_paths(chunk_id))
            assert not producer.chunk_slots
        finally:
            producer.close()
    finally:
        resumed.close()


def test_exact_stock_kinematics_and_custom_chain_uses_general_solver(tmp_path):
    s = quiet_settings(); audit = Audit(s, tmp_path)
    try:
        machine = default_machine(); kin = Kinematics(machine)
        assert kin.analytic_cartesian
        rng = np.random.default_rng(913)
        for _ in range(15):
            q = np.r_[rng.uniform(-20,20,3), rng.uniform(-80,80,2), rng.uniform(-200,200)]
            pose = kin.forward(q); bed = pose.frames[machine.bed]
            point = trimesh.transform_points([pose.tip], np.linalg.inv(bed))[0]
            normal = bed[:3,:3].T @ pose.up
            tangent = bed[:3,:3].T @ kin.tool_tangent
            candidates = kin.solve(point, normal, tangent, kin.home, s, audit, rotary=True, broad=True)
            assert candidates and candidates[0].position_error < 1e-8
            assert candidates[0].orientation_error < 1e-4 and candidates[0].tangent_error < 1e-4
        machine.axes[0].transforms[0].vector = ("q+sin(q)", "0", "0")
        assert not Kinematics(machine).analytic_cartesian
    finally:
        audit.close()


def test_isolated_chunk_installs_support_and_cannot_export(tmp_path, monkeypatch):
    s = quiet_settings(layer_height=2, walls=1, infill=0, solid_layers=0, field_enabled=False)
    audit = Audit(s, tmp_path)
    try:
        mesh = demo_mesh("mushroom"); doc = Document(mesh, "mushroom", "test", np.zeros(3))
        chunks = decompose(mesh, s, audit)
        planner = Planner(doc, default_machine(), s, audit)
        # Inspect before the first motion: no prerequisite toolpaths are computed.
        def stop_at_arrival(*args, **kwargs):
            assert planner.plan.preview
            assert len(planner.world.assumed_solids) == 1
            assert planner.world.assumed_solids[0][0] == chunks[0].id
            assert not planner.plan.instructions
            raise PlanningError("TEST_STOP", "Observed isolated start")
        monkeypatch.setattr(planner, "travel_to", stop_at_arrival)
        with pytest.raises(PlanningError, match="Observed isolated start"):
            planner.run([chunks[1].id], chunks)
        plan = Plan({}, {}, "", "", complete=True, preview=True)
        with pytest.raises(PlanningError, match="prerequisite"):
            export_program(plan, tmp_path/"must-not-exist.gcode")
        assert not (tmp_path/"must-not-exist.gcode").exists()
    finally:
        audit.close()


def test_custom_plane_partition_is_exact_and_keeps_fixed_support(tmp_path):
    settings=quiet_settings(); audit=Audit(settings,tmp_path)
    try:
        mesh=demo_mesh("mushroom")
        chunks=plane_test_chunks(mesh,[0,0,10],[0,0,1],settings,audit)
        assert len(chunks)==2
        assert sum(c.mesh.volume for c in chunks)==pytest.approx(mesh.volume,abs=1e-8)
        report=certify_chunks(chunks,mesh,settings,audit)
        assert all(c["eligible"] for c in report["chunks"])
        assert report["chunks"][1]["prerequisites"]==["test-base"]
        assert np.max(abs(chunks[1].support_points[:,2])) < 1e-8
        with pytest.raises(PlanningError,match="interior"):
            plane_test_chunks(mesh,[0,0,100],[0,0,1],settings,audit)
    finally:audit.close()
