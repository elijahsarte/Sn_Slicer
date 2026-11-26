import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError, json_value
from sn_slicer.config import Settings, default_machine
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.snapshot import StateReader


@pytest.mark.parametrize("log_math,instruction_math", [(False, False), (False, True), (True, False)])
def test_streamed_replay_matches_full_event_projection(tmp_path, log_math, instruction_math):
    audit = Audit(Settings(), tmp_path)
    points = np.arange(900.).reshape(300, 3)
    with audit.scope(chunk="test"):
        audit.emit("prepared_path", "Prepared points", level="DEBUG",
                   data={"points": points}, math={"details": points + 1})
        audit.emit("irrelevant_debug", "Skipped for replay", level="DEBUG")
        audit.emit("strategy", "Selected strategy", math={"array": points})
    audit.close()
    reader = StateReader(audit.state_path)
    try:
        expected = [reader.event(sequence) for sequence, in reader.db.execute(
            "SELECT sequence FROM events WHERE level != 'DEBUG' OR stage='prepared_path' ORDER BY sequence")]
        for event in expected:
            if not log_math and not (instruction_math and event["stage"] == "instruction"):
                event.pop("math", None)
        actual = list(reader.replay_events(log_math=log_math, instruction_math=instruction_math))
        assert json_value(actual) == json_value(expected)
    finally:
        reader.close()


def test_single_file_contains_model_material_all_evaluations_and_pending_failure(tmp_path):
    settings = Settings(layer_height=.5, walls=1, infill=0, solid_layers=0, record_replay=False, log_steps=False, log_math=False, visual_enabled=False, ik_seeds=2)
    mesh = trimesh.creation.box([2,2,.5]); mesh.apply_translation([0,0,.25])
    audit = Audit(settings, tmp_path)
    large = np.arange(1000).reshape(100,10)
    audit.set_state("large_array", large)
    audit.set_state("same_array_again", large)
    machine = default_machine()
    # A genuinely nonlinear displacement requires numerical solver evaluations.
    # An affine expression such as q+0 can be solved exactly with no iterations.
    machine.axes[0].transforms[0].vector = ("q+0.00001*q*q", "0", "0")
    planner = Planner(Document(mesh, "self-contained", "test", np.zeros(3)), machine, settings, audit)
    plan = planner.run()
    with pytest.raises(PlanningError):
        with audit.scope(evaluation="intentional_test_failure", instruction=len(plan.instructions)):
            audit.set_state("pending_segment", {"point": [1,2,3], "normal": [0,0,1]})
            raise PlanningError("TEST", "Known diagnostic test")
    audit.close()
    target = tmp_path/"only-file.snlog"
    audit.save_snapshot(target, {"camera_position": [[1,2,3],[0,0,0],[0,0,1]]})
    reader = StateReader(target)
    try:
        assert np.allclose(reader.state("document")["vertices"], mesh.vertices)
        assert np.array_equal(reader.state("large_array"), large)
        assert np.array_equal(reader.state("same_array_again"), large)
        assert len(list(reader.instructions())) == len(plan.instructions)
        assert reader.state("pending_segment")["point"] == [1,2,3]
        assert reader.state("result")["data"]["code"] == "TEST"
        assert reader.state("interface")["camera_position"][0] == [1,2,3]
        assert reader.db.execute("SELECT count(*) FROM material").fetchone()[0] > 0
        assert reader.db.execute("SELECT count(*) FROM events WHERE stage='ik_iteration'").fetchone()[0] > 0
        seq = reader.db.execute("SELECT sequence FROM events WHERE stage='ik_candidate' LIMIT 1").fetchone()[0]
        assert "frames" in reader.event(seq)["math"]
    finally:
        reader.close()
    assert not target.with_name(target.name+"-wal").exists()


def test_segment_work_limit_stops_exponential_subdivision(tmp_path, monkeypatch):
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False, segment_work_limit=8)
    mesh = trimesh.creation.box([2,2,.5]); mesh.apply_translation([0,0,.25])
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, "work-limit", "test", np.zeros(3)), default_machine(), settings, audit)
    # Every proposed endpoint has large interpolation error. Bound work across
    # the entire source segment, not separately for each recursive child.
    kin = planner.kinematics
    from sn_slicer.kinematics import Candidate
    monkeypatch.setattr(planner, "_candidates", lambda *a, **k: [Candidate(kin.forward(kin.home.copy()),(0.,0.,0.,0.,0),0.,0.,0.,False)])
    try:
        with pytest.raises(PlanningError) as error:
            planner.print_segment(np.array([10.,0,1]), np.array([0.,0,1]), np.array([1.,0,0]), False, 1)
        assert error.value.code == "SEGMENT_WORK_LIMIT"
        assert not planner.plan.complete
    finally:
        audit.close()


def test_direct_pose_alternative_precedes_subdivision_with_real_motion_checks(tmp_path, monkeypatch):
    from sn_slicer.kinematics import Candidate

    settings = Settings(record_state=False, record_replay=False, visual_enabled=False)
    mesh = trimesh.creation.box([4,4,1]); mesh.apply_translation([0,0,.5])
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, 'direct-alternative', 'test', np.zeros(3)),default_machine(),settings,audit)
    normal, tangent = np.array([0.,0.,1.]), np.array([1.,0.,0.])
    try:
        planner.travel_to(np.array([0.,0.,.4]),normal,tangent,False)
        start_count = len(planner.plan.instructions)
        bad = planner.q.copy();bad[:3]=[-1,0,.4];bad[5]=180
        good = planner.q.copy();good[:3]=[1,0,.4];good[3:]=0
        candidates = [Candidate(planner.kinematics.forward(q),(),0.,0.,0.,False) for q in (bad,good)]
        monkeypatch.setattr(planner,'_deposition_candidate_groups',lambda *a:iter([(candidates,'conventional')]))
        planner.print_segment(np.array([1.,0.,.4]),normal,tangent,False,.02)
        assert len(planner.plan.instructions)==start_count+1
        np.testing.assert_allclose(planner.q,good)
    finally:
        audit.close()


def test_contour_fallback_does_not_retry_rotary_on_each_child(tmp_path, monkeypatch):
    machine = default_machine(); machine.axes = machine.axes[:3]
    settings = Settings(layer_height=.5, record_state=False, record_replay=False, visual_enabled=False, ik_seeds=2)
    mesh = trimesh.creation.box([2,2,1]); mesh.apply_translation([0,0,.5])
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, "fallback-continuity", "test", np.zeros(3)), machine, settings, audit)
    try:
        mode = planner.travel_to(np.array([0.,0,.5]), np.array([0.,0,1]), np.array([1.,0,0]), True)
        assert mode == "planar_fallback" and planner._contour_fallback
        calls = []; solve = planner.kinematics.solve
        def capture(*args, **kwargs):
            calls.append(kwargs.get("rotary",False)); return solve(*args, **kwargs)
        monkeypatch.setattr(planner.kinematics, "solve", capture)
        planner.print_segment(np.array([0.,1,.5]), np.array([0.,0,1]), np.array([1.,0,0]), True, .02)
        assert calls and not any(calls)
        assert planner.plan.instructions[-1].mode == "planar_fallback"
    finally:
        audit.close()


def test_rotary_search_leaves_time_for_checked_conventional_move(tmp_path, monkeypatch):
    from types import SimpleNamespace

    machine = default_machine()
    machine.axes = machine.axes[:3]
    settings = Settings(record_state=False, segment_time_limit=30)
    mesh = trimesh.creation.box([2, 2, 1])
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, "rotary-timeout", "test", np.zeros(3)), machine, settings, audit)
    normal = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    try:
        planner.travel_to(np.array([0., 0., .4]), normal, tangent, False)
        candidates = planner._candidates
        clock = [0.]
        monkeypatch.setattr("sn_slicer.audit.time", SimpleNamespace(monotonic=lambda: clock[0]))

        def solve(point, normal, tangent, rotary, **kwargs):
            if rotary:
                clock[0] = 16.
                audit.checkpoint()
            return candidates(point, normal, tangent, rotary, **kwargs)

        monkeypatch.setattr(planner, "_candidates", solve)
        planner.print_segment(np.array([1., 0., .4]), normal, tangent, True, .02)
        assert planner.plan.instructions[-1].mode == "planar_fallback"
        assert planner.plan.instructions[-1].kind == "extrude"
    finally:
        audit.close()


def test_rotary_alignment_timeout_leaves_time_for_deposition(tmp_path, monkeypatch):
    from types import SimpleNamespace

    machine = default_machine()
    machine.axes = machine.axes[:3]
    settings = Settings(record_state=False, segment_time_limit=30)
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(trimesh.creation.box([2, 2, 1]), "alignment", "test", np.zeros(3)),
                      machine, settings, audit)
    normal = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    try:
        planner.travel_to(np.array([0., 0., .4]), normal, tangent, False)
        candidates = planner._candidates
        poses = planner.kinematics.part_poses
        clock = [0.]
        alignment_attempted = False
        monkeypatch.setattr("sn_slicer.audit.time", SimpleNamespace(monotonic=lambda: clock[0]))

        def distorted_interpolation(joints):
            points, normals = poses(joints)
            if not alignment_attempted:
                points[1, 1] += .5
            return points, normals

        def time_out(*args):
            nonlocal alignment_attempted
            alignment_attempted = True
            clock[0] = 16.
            audit.checkpoint()

        monkeypatch.setattr(planner, "_candidates",
                            lambda p, n, t, rotary, **kw: candidates(p, n, t, False, **kw))
        monkeypatch.setattr(planner.kinematics, "part_poses", distorted_interpolation)
        monkeypatch.setattr(planner, "travel_to", time_out)
        planner.print_segment(np.array([1., 0., .4]), normal, tangent, True, .02)
        assert alignment_attempted
        assert planner.plan.instructions[-1].kind == "extrude"
        assert planner.plan.instructions[-1].mode == "planar_fallback"
    finally:
        audit.close()


def test_storage_failure_reports_original_error_without_recursive_logging_failure(tmp_path, monkeypatch):
    settings = Settings(record_replay=False)
    audit = Audit(settings, tmp_path)
    def full_disk(*args, **kwargs): raise OSError("disk full")
    monkeypatch.setattr(audit.state_log, "append", full_disk)
    try:
        with pytest.raises(PlanningError) as error:
            with audit.scope(evaluation="storage_fault"):
                audit.emit("test", "cannot write")
        assert error.value.code == "LOG_STORAGE"
        assert audit.in_memory_failure["code"] == "LOG_STORAGE"
        assert audit.last["stage"] == "failure"
    finally:
        audit.close()
