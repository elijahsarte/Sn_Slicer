import sqlite3
from pathlib import Path

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Component, Geometry, Settings, default_machine
from sn_slicer.export import load_program, save_replay
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice,SavedSlice,_schedule_positions


def fixture_job(**options):
    mesh = trimesh.creation.box([3, 3, 1]); mesh.apply_translation([0, 0, .5])
    document = Document(mesh, "cube.stl", "test-cube", np.zeros(3))
    settings = Settings(layer_height=.5, walls=1, solid_layers=1, visual_enabled=False, **options)
    return document, default_machine(), settings


def test_rollback_before_earliest_checkpoint_does_not_force_future_choices(tmp_path):
    from sn_slicer.planner import Instruction
    document,machine,settings=fixture_job()
    commands=[Instruction('extrude',[0.]*6,[0.,0.,1.],[0.,0.,1.],1.,chunk=name,layer=layer)
              for name,layer in [('base',0),('base',1),('a',0),('a',0),('b',0),('b',0)]]
    old_history=[{'chunk':'base','whole':True,'layer':None},
                 {'chunk':'a','whole':False,'layer':0},{'chunk':'b','whole':False,'layer':0}]
    history=_schedule_positions(old_history,commands)
    assert [c['start_instruction'] for c in history]==[0,2,4]
    saved=SavedSlice(tmp_path/'job.snlog',document,machine,settings,commands,[],{},selection_history=history)
    assert saved.at(0).selection_history==[]
    assert [c['chunk'] for c in saved.at(2).selection_history]==['base']
    assert [c['chunk'] for c in saved.at(3).selection_history]==['base','a']


def test_sqlite_full_resumes_from_log_or_partial_replay(tmp_path, monkeypatch):
    document, machine, settings = fixture_job(record_replay=False)
    mesh_file = tmp_path/"fixture.stl"
    trimesh.creation.box([2, 2, 2]).export(mesh_file)
    machine.components.append(Component(name="fixture", geometry=Geometry(kind="mesh", mesh_path=str(mesh_file), offset=(120, 120, 30))))
    audit = Audit(settings, tmp_path/"interrupted")
    emit = audit.emit
    boundary = None

    def fill_disk(stage, *args, **kwargs):
        nonlocal boundary
        event = emit(stage, *args, **kwargs)
        if stage == "resume_checkpoint" and event["data"]["instructions"] > 0:
            boundary = event["data"]["instructions"]
        if stage == "instruction" and boundary is not None:
            log = audit.state_log
            log.flush()
            pages = log.db.execute("PRAGMA page_count").fetchone()[0]
            log.db.execute(f"PRAGMA max_page_count={pages}")
            random_bytes = np.random.default_rng(7).integers(0, 256, 512_000, dtype=np.uint8)
            audit.set_state("uncommitted", random_bytes)
        return event

    monkeypatch.setattr(audit, "emit", fill_disk)
    try:
        with pytest.raises(PlanningError) as failure:
            Planner(document, machine, settings, audit).run()
        assert failure.value.code == "LOG_STORAGE"
        assert failure.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_FULL
    finally:
        audit.close()

    replay = save_replay(audit.directory/"partial.snreplay", document, machine, settings,
                         audit.events_path, state_path=audit.state_path)
    baseline_audit = Audit(settings, tmp_path/"baseline")
    try:
        baseline = Planner(document, machine, settings, baseline_audit).run()
    finally:
        baseline_audit.close()
    mesh_file.unlink()
    for source in (audit.state_path, replay):
        saved = load_saved_slice(source)
        resume = saved.at()
        assert resume.checkpoint is not None
        assert 0 < len(resume.instructions) < len(baseline.instructions)
        assert len(resume.instructions) < len(saved.instructions)
        assert "fixture" in resume.component_meshes
        recovered_audit = Audit(saved.settings, tmp_path/"recovered")
        try:
            plan = Planner(saved.document, saved.machine, saved.settings, recovered_audit, resume.component_meshes).run(resume=resume)
        finally:
            recovered_audit.close()
        assert plan.instructions == baseline.instructions
        output = Path(plan.stats["output_path"])
        assert output.parent.name == "sliced_models"
        assert load_program(output).instructions == baseline.instructions

    finished = load_saved_slice(baseline_audit.state_path)
    between = next(c["instructions"]+1 for a, c in zip(finished.checkpoints[1:], finished.checkpoints)
                   if a["instructions"] > c["instructions"]+1)
    assert finished.at(between).checkpoint["instructions"] == between-1
    last_audit = Audit(finished.settings, tmp_path/"last-boundary")
    try:
        plan = Planner(finished.document, finished.machine, finished.settings, last_audit, finished.component_meshes).run(resume=finished.at())
        assert plan.instructions == baseline.instructions
    finally:
        last_audit.close()


def test_replay_without_checkpoint_verifies_selected_prefix(tmp_path):
    document, machine, settings = fixture_job(record_state=False, record_replay=False, fill_layout_version=1)
    audit = Audit(settings, tmp_path/"legacy")
    try:
        original = Planner(document, machine, settings, audit).run()
    finally:
        audit.close()
    del original.settings["fill_layout_version"]
    del settings.fill_layout_version
    replay = save_replay(audit.directory/"legacy.ffreplay", document, machine, settings, audit.events_path, original)
    saved = load_saved_slice(replay)
    resume = saved.at(9)
    assert len(resume.instructions) == 9 and resume.checkpoint is None
    assert saved.settings.fill_layout_version == 1
    recovered_audit = Audit(saved.settings, tmp_path/"recovered-legacy")
    try:
        plan = Planner(saved.document, saved.machine, saved.settings, recovered_audit).run(resume=resume)
        assert plan.instructions == original.instructions
    finally:
        recovered_audit.close()


def test_recovery_interrupted_before_prefix_copy_retains_embedded_boundary(tmp_path):
    document,machine,settings=fixture_job(record_replay=False)
    original=Audit(settings,tmp_path/'original')
    try:Planner(document,machine,settings,original).run()
    finally:original.close()
    parent=load_saved_slice(original.state_path).at(12)
    stopped=Audit(settings,tmp_path/'stopped-recovery')
    emit=stopped.emit
    def interrupt(stage,*args,**kwargs):
        event=emit(stage,*args,**kwargs)
        if stage=='machine':raise KeyboardInterrupt()
        return event
    stopped.emit=interrupt
    try:
        with pytest.raises(KeyboardInterrupt):Planner(document,machine,settings,stopped).run(resume=parent)
    finally:stopped.close()
    recovered=load_saved_slice(stopped.state_path).at()
    assert recovered.instructions==parent.instructions
    assert recovered.checkpoint['path_hash']==parent.checkpoint['path_hash']
    assert recovered.beads==parent.beads
