"""Whole-block certificates must withstand physical counterexamples."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely import contains_xy
from shapely.geometry import LineString

from sn_slicer.affine_shortcut import _cone_contact_bound,_entry_contact
from sn_slicer.audit import Audit,PlanningError
from sn_slicer.collision import signed_shape_distance
from sn_slicer.config import Axis,Component,Geometry,Settings,Transform,default_machine
from sn_slicer.geometry import Document
from sn_slicer.math3d import frame,transform_points
from sn_slicer.planner import Planner
from sn_slicer.recovery import load_saved_slice
from sn_slicer.support import MaterialSupport


def machine():
    result=default_machine();next(c for c in result.components if c.name=='nozzle').parent='arm'
    for letter in 'XYZ':
        vector=['0']*3;vector['XYZ'.index(letter)]='1'
        result.axes.append(Axis(name='Head'+letter,component='arm',speed=30.,transforms=[Transform(vector=tuple(vector))]))
    return result


def box():
    result=trimesh.creation.box([4.,4.,4.]);result.apply_translation([0.,0.,2.]);return result


@pytest.mark.parametrize("height, expected_layers", [(3.6, 8), (4., 9)])
def test_whole_block_skips_template_instruction_planning_and_recovers(tmp_path,monkeypatch,height,expected_layers):
    config=Settings(layer_height=.4,walls=1,solid_layers=0,infill=1.,hollow=False,record_state=True,record_replay=False,
                    visual_enabled=False,output_directory=str(tmp_path/'out'))
    mesh=box()
    mesh.apply_scale([1.,1.,height/4.])
    audit=Audit(config,tmp_path/'first');p=Planner(Document(mesh,'cube','cube',np.zeros(3)),machine(),config,audit)
    layers=[];ordinary=p._plan_path
    def observe(chunk,path,*args):layers.append(path.layer);return ordinary(chunk,path,*args)
    monkeypatch.setattr(p,'_plan_path',observe)
    try:plan=p.run()
    finally:audit.close()
    assert plan.complete and plan.stats['shortcut_layers']==expected_layers
    # The centered dense certificate starts after the ordinary first layer.
    assert set(layers)=={0}
    saved=load_saved_slice(audit.state_path)
    boundary=next(c for c in saved.checkpoints if c['path_blocks'])
    block=boundary['path_blocks'][0]
    assert (block['first_layer'], block['last_layer'])==(1,expected_layers)
    resume=saved.at(boundary['instructions']);assert resume.checkpoint
    second=Audit(config,tmp_path/'recovered')
    try:restored=Planner(saved.document,saved.machine,config,second).run(resume=resume)
    finally:second.close()
    assert restored.complete and restored.instructions==plan.instructions


def test_future_fixture_cannot_be_hidden_by_the_affine_certificate(tmp_path):
    rig=machine()
    rig.components.append(Component(name='future_fixture',origin=(0.,0.,3.),geometry=Geometry(size=(.4,.4,.4)),
                                    ignore_collisions_with=[c.name for c in rig.components]))
    config=Settings(layer_height=.4,walls=1,solid_layers=0,infill=1.,hollow=False,record_state=False,record_replay=False,
                    visual_enabled=False,output_directory=str(tmp_path/'out'))
    audit=Audit(config,tmp_path);p=Planner(Document(box(),'fixture','fixture',np.zeros(3)),rig,config,audit)
    try:
        with pytest.raises(PlanningError):p.run()
    finally:audit.close()
    assert not p.plan.complete and not list((tmp_path/'out').glob('*.snjob'))


def test_finite_bed_contact_has_no_lateral_overhang_enlargement(tmp_path):
    config=Settings(record_state=False);audit=Audit(config,tmp_path)
    try:
        p=Planner(Document(box(),'bed','bed',np.zeros(3)),machine(),config,audit)
        chunk=SimpleNamespace(to_part=np.eye(4))
        line=LineString([(110.1,-1.),(110.1,1.)])
        contact=_entry_contact(p,chunk,line,0.,.42,1e-6)
        assert not contact.covers(line)
    finally:audit.close()


def test_projected_actual_capsule_slab_proof_never_invents_contact(tmp_path):
    config=Settings(record_state=False);audit=Audit(config,tmp_path)
    try:
        p=Planner(Document(box(),'slab','slab',np.zeros(3)),machine(),config,audit)
        p.support=MaterialSupport(config,None)
        p.support.add(np.array([-1.,-.7,.4]),np.array([1.,.7,.4]),np.array([0.,0.,1.]),.4)
        chunk=SimpleNamespace(to_part=frame([0.,0.,0.],[1.,0.,0.]))
        probe_lines=LineString([(-1.,-1.),(1.,1.)])
        allowance=config.layer_height*np.tan(np.deg2rad(config.max_overhang))+p.support.tolerance-1e-6
        footprint=_entry_contact(p,chunk,probe_lines,0.,allowance,1e-6)
        xy=np.random.default_rng(52).uniform(-1.,1.,(1500,2))
        selected=contains_xy(footprint,xy[:,0],xy[:,1]);assert selected.any() and not selected.all()
        probes=transform_points(chunk.to_part,np.c_[xy[selected],np.zeros(selected.sum())])
        axis=chunk.to_part[:3,2]
        assert p.support.contacts(probes+axis*config.layer_height,np.tile(axis,(len(probes),1)),config.layer_height).all()
    finally:audit.close()


def test_analytic_tip_contact_bound_contains_the_actual_collision_primitive(tmp_path):
    config=Settings(record_state=False);audit=Audit(config,tmp_path)
    try:
        p=Planner(Document(box(),'cone','cone',np.zeros(3)),machine(),config,audit)
        bound=_cone_contact_bound(p,.32,1e-6);assert bound is not None
        component=p.kinematics.components[p.machine.tool]
        centers=np.random.default_rng(63).uniform([-1.,-1.,-.7],[1.,1.,0.],(20000,3))
        for radius in (0.,.05,.2,.32):
            colliding=signed_shape_distance(centers,component.geometry,p.world.bounds[p.machine.tool])<radius+p.machine.clearance
            assert colliding.any()
            assert np.all(np.linalg.norm(centers[colliding],axis=1)<=radius+bound+1e-9)
        p.machine.contact_allowance=.05
        assert _cone_contact_bound(p,.32,1e-6) is None
    finally:audit.close()
