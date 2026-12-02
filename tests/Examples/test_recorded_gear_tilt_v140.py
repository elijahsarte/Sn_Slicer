"""Exact v139 cancellation seam and preceding material collision witness."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import angle,transform_points
from sn_slicer.upright_reframe import upright_equivalents
from sn_slicer.collision import CollisionWorld

HERE=Path(__file__).parent
D=json.loads((HERE/'fixtures/recorded_gear_tilt_v140.json').read_text())

def test_recorded_tilted_seam_has_upright_relative_equivalent():
    k=Kinematics(Machine.model_validate_json((HERE.parent/'fixtures/recorded_eight_axis_machine_v23.json').read_text()))
    assert [x.name for x in k.machine.axes]==D['axis_names']
    np.testing.assert_array_equal(np.column_stack((k.minimum,k.maximum)),D['axis_limits'])
    s=Settings.model_validate(D['settings']);a=NS(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    q,p,n,t=map(lambda x:np.array(D[x]),('current_q','start','normal','tangent'))
    old=k.forward(q);b0=old.frames[k.machine.bed];h0=old.frames[k.machine.tool]
    np.testing.assert_allclose(transform_points(np.linalg.inv(b0),old.tip),p,atol=1e-8)
    assert 18.8<angle(old.up,[0,0,1])<18.9
    assert D['collision']['pair']==['nozzle','printed_material']
    assert D['collision']['q'][-2:]==[0.,0.]
    candidates=list(upright_equivalents(k,p,old,n,t,q,s,a))
    assert candidates
    for c in candidates:
        assert c.score[:3]==(0.,0.,0.)
        np.testing.assert_allclose(c.pose.up,[0,0,1],atol=1e-10)
        b=c.pose.frames[k.machine.bed];h=c.pose.frames[k.machine.tool]
        np.testing.assert_allclose(np.linalg.inv(b)@h,np.linalg.inv(b0)@h0,atol=5e-8,rtol=0)
        world=CollisionWorld(k,s,a)
        assert world.check_pose(c.pose,p).clear
        assert world.sweep(q,c.pose.q,np.array([p,p]),travel=True).clear
        assert c.degraded  # do not relabel an adjusted normal as nominal
        assert not c.rotary
