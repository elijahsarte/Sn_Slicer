import json
import numpy as np
import pytest
import trimesh
from sn_slicer.audit import Audit,PlanningError
from sn_slicer.config import Settings,default_machine
from sn_slicer.export import job_dict,load_program,export_program
from sn_slicer.geometry import Document
from sn_slicer.planner import Instruction,Plan,Planner
from sn_slicer.simulation import _execute


def curved_partial(height=.2):
    machine=default_machine();settings=Settings(layer_height=.4,line_width=.45)
    plan=Plan(machine.model_dump(),settings.model_dump(),'partial curved reconstruction','test')
    area=np.pi*(machine.filament_diameter/2)**2
    plan.instructions=[Instruction('travel',[2.,0.,2.,0.,0.,0.],[99.,99.,99.],[1.,0.,0.],1.),
        Instruction('extrude',[2.,0.,2.,30.,0.,0.],[99.,99.,99.],[1.,0.,0.],1.,2*np.deg2rad(30)*.2*.45/area,bead_height=height)]
    return plan,machine,settings


def test_native_curved_trace_preserves_standoff_and_ignores_bogus_pose_annotations(tmp_path):
    plan,machine,settings=curved_partial()
    path=tmp_path/'partial.snjob';path.write_text(json.dumps(job_dict(plan)))
    restored=load_program(path)
    assert not restored.complete
    assert restored.instructions[-1].bead_height==.2
    _,_,beads,volume,_=_execute(machine,settings,restored.instructions,.05,lambda:None,lambda *args:None)
    assert beads and all(b.radii[2]*2==pytest.approx(.2) for b in beads)
    assert all(b.radii[1]*2==pytest.approx(.45,rel=2e-4) for b in beads)
    assert volume==pytest.approx(2*np.deg2rad(30)*.2*.45)
    assert np.linalg.norm(beads[-1].end)<4 # Executed joints, not [99,99,99].


def test_old_column_job_without_height_still_loads(tmp_path):
    plan,_,_=curved_partial();data=job_dict(plan)
    data['schema']=2;data['instruction_columns']=data['instruction_columns'][:-1]
    data['instructions']=[row[:-1] for row in data['instructions']]
    path=tmp_path/'old.snjob';path.write_text(json.dumps(data))
    assert all(c.bead_height is None for c in load_program(path).instructions)


def test_recovery_block_round_trip_retains_physical_height():
    from sn_slicer.instruction_blocks import recipe,records
    plan,_,_=curved_partial()
    restored=list(records(recipe(plan.instructions,copies=2,height=1.)))
    assert [c['bead_height'] for c in restored]==[None,.2,None,.2]
    legacy=recipe(plan.instructions)
    for command in legacy['template']:command.pop('bead_height')
    assert all(c['bead_height'] is None for c in records(legacy))


@pytest.mark.parametrize('height',[0.,-1.,np.nan,np.inf])
def test_invalid_recorded_height_cannot_silently_use_nominal(height):
    plan,machine,settings=curved_partial(height)
    with pytest.raises(PlanningError) as failed:
        _execute(machine,settings,plan.instructions,.1,lambda:None,lambda *args:None)
    assert failed.value.code=='SIM_BEAD_HEIGHT'


def test_real_planner_native_output_records_short_final_layer(tmp_path):
    settings=Settings(layer_height=.4,line_width=.45,walls=1,infill=1.,record_state=False,record_replay=False,visual_enabled=False)
    mesh=trimesh.creation.box([2.,2.,.55]);mesh.apply_translation([0.,0.,.275])
    audit=Audit(settings,tmp_path)
    try:plan=Planner(Document(mesh,'short final layer','test',np.zeros(3)),default_machine(),settings,audit).run()
    finally:audit.close()
    loaded=load_program(export_program(plan,tmp_path/'short.snjob'))
    heights={round(i.bead_height,8) for i in loaded.instructions if i.kind=='extrude'}
    assert heights=={.4,.15}
