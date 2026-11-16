"""Compare the yaw-invariant rejection with full real machine FK/collision."""
import numpy as np
import pytest
from sn_slicer.audit import Audit
from sn_slicer.config import Geometry,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import unit
from sn_slicer.wrist import upright_wrist
from test_analytic_wrist import rig


@pytest.mark.parametrize('kind',['cone','cylinder','sphere'])
@pytest.mark.parametrize('far_material',[False,True])
def test_axial_material_rejection_matches_full_fk_over_partial_yaws(tmp_path,kind,far_material):
    machine=rig()
    for c in machine.components:
        if c.name in ('bed','arm'):c.collision=False
    tool=next(c for c in machine.components if c.name==machine.tool)
    tool.geometry=Geometry(kind=kind,radius=2.,height=6.,offset=(0.,0.,6. if kind=='cone' else 2. if kind=='sphere' else 3.))
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(machine);world=CollisionWorld(kin,settings,audit)
        world.deposit_many([[-.1,0.,.05]],[[.1,0.,.05]],height=.4,width=.45)
        if far_material:world.deposit_many([[-2.,0.,3.]],[[2.,0.,3.]],height=.4,width=.45)
        outcomes=set()
        for normal in (np.array([0.,0.,1.]),unit([-.2,.8,.5])):
            tangent=unit(np.cross(normal,[1.,0.,0.]))
            for yaw in (0.,42.5,137.):
                for point in (np.zeros(3),np.array([10.,10.,10.])):
                    candidates=upright_wrist(kin,point,normal,tangent,kin.home,settings,audit,False,yaw)
                    assert candidates
                    pose=candidates[0].pose;actual=pose.frames[machine.bed][:3,:3].T@pose.up
                    for contact in (None,point):
                        full=world.check_pose(pose,contact)
                        predicted=world.axisymmetric_tool_material_clear(point,actual,contact)
                        assert predicted==full.clear
                        outcomes.add(full.clear)
        assert outcomes=={True,False}
    finally:audit.close()


@pytest.mark.parametrize('case',['box','tcp','offset','up','disabled'])
def test_axial_filter_declines_unproved_tool_symmetry(tmp_path,case):
    machine=rig();tool=next(c for c in machine.components if c.name==machine.tool)
    if case=='box':tool.geometry.kind='box'
    elif case=='tcp':machine.tcp=(1.,0.,0.)
    elif case=='offset':tool.geometry.offset=(1.,0.,0.)
    elif case=='up':machine.tool_up=(0.,1.,0.)
    else:tool.collision=False
    settings=Settings(record_state=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        world=CollisionWorld(Kinematics(machine),settings,audit)
        assert world.axisymmetric_tool_material_clear([0.,0.,0.],[0.,0.,1.]) is None
    finally:audit.close()
