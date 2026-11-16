"""Saved numerical data remains usable through the internal package rename."""
from pathlib import Path
import shutil

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.config import Settings, default_machine
from sn_slicer.export import load_program, save_replay
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice


@pytest.fixture(scope="module")
def stored_slice(tmp_path_factory):
    directory=tmp_path_factory.mktemp("native-compatibility")
    mesh=trimesh.creation.box([3.,3.,1.]);mesh.apply_translation([0.,0.,.5])
    document=Document(mesh,"compatibility.stl","compatibility-fixture",np.zeros(3))
    machine=default_machine()
    settings=Settings(layer_height=.5,walls=1,infill=0.,solid_layers=0,
                      visual_enabled=False,record_replay=True,
                      run_directory=str(directory/'runs'),output_directory=str(directory/'models'))
    audit=Audit(settings)
    assert audit.state_path.suffix=='.snlog'
    try:
        plan=Planner(document,machine,settings,audit).run(output=directory/'original.snjob')
    finally:
        audit.close()
    replay=save_replay(directory/'original.snreplay',document,machine,settings,audit.events_path,
                       plan,state_path=audit.state_path)
    return directory,plan,audit.state_path,replay


@pytest.mark.parametrize('suffix',['.snjob','.ffjob','.SNJOB'])
def test_native_and_legacy_jobs_preserve_every_instruction(stored_slice,tmp_path,suffix):
    directory,plan,_,_=stored_slice
    source=directory/'original.snjob';target=tmp_path/('program'+suffix)
    shutil.copy2(source,target);before=target.read_bytes()
    assert load_program(target).to_dict()==plan.to_dict()
    assert target.read_bytes()==before


@pytest.mark.parametrize('suffix',['.snlog','.fflog','.snreplay','.FFREPLAY'])
def test_native_and_legacy_resources_resume_without_rewriting(stored_slice,tmp_path,suffix):
    _,plan,state,replay=stored_slice
    source=state if suffix.lower().endswith('log') else replay
    target=tmp_path/('saved'+suffix);shutil.copy2(source,target);before=target.read_bytes()
    saved=load_saved_slice(target)
    assert saved.instructions==plan.instructions
    # Select a genuine earlier boundary, rather than simply loading an already
    # completed plan. Reproduction must preserve the entire final instruction
    # stream and still pass the normal collision/support/export gates.
    boundary=next(c['instructions'] for c in saved.checkpoints if 0<c['instructions']<len(plan.instructions))
    resume=saved.at(boundary)
    assert resume.checkpoint is not None and len(resume.instructions)==boundary
    settings=saved.settings.model_copy(update={'run_directory':str(tmp_path/'runs'),
                                             'output_directory':str(tmp_path/'models')})
    audit=Audit(settings)
    try:
        recovered=Planner(saved.document,saved.machine,settings,audit,saved.component_meshes).run(resume=resume)
    finally:
        audit.close()
    assert recovered.complete and recovered.instructions==plan.instructions
    assert target.read_bytes()==before
