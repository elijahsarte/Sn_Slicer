"""General regression against an actual eight-axis topology (no model hacks)."""
import json
from pathlib import Path
import numpy as np
from sn_slicer.config import Machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.local_motion import field_requires_turn,executed_extrusion_mode
from sn_slicer.math3d import transform_points


def test_tilted_constant_normal_needs_no_per_edge_rotary():
    n=np.tile([.6,0.,.8],(20,1))
    assert not field_requires_turn(n,3.)
    n[-1]=[0.,.8,.6]
    assert field_requires_turn(n,3.)


def test_real_motion_vs_mapped_field_and_fallback_labels():
    q=np.zeros(8);q2=q.copy();q2[0]=2.
    rotary=[False]*3+[True]*5
    assert executed_extrusion_mode('rotary',rotary,q,q2)=='conventional'
    q2[5]=4.
    assert executed_extrusion_mode('conventional',rotary,q,q2)=='rotary'
    assert executed_extrusion_mode('planar_fallback',rotary,q,q2)=='planar_fallback'
    assert executed_extrusion_mode('quality_fallback',rotary,q,q2)=='quality_fallback'


def test_recorded_eight_axis_affine_xyz_reuses_inverse_and_preserves_rotations():
    machine=Machine.model_validate(json.loads(
        (Path(__file__).parent/'fixtures'/'recorded_eight_axis_machine_v23.json').read_text()))
    kin=Kinematics(machine);settings=Settings()
    q=kin.home.copy();q[:3]=[2.,-8.,30.];q[3:]=[25.,8.,12.,-10.,6.]
    pose=kin.forward(q);bed=pose.frames[machine.bed]
    initial=transform_points(np.linalg.inv(bed),pose.tip)
    normal=bed[:3,:3].T@pose.up
    tangent=np.array([1.,0.,0.])
    keys=[]
    for offset in [0.15,0.35,0.5,0.75]:
        candidate=kin.generic_ik.affine_continuation(
            initial+np.array([offset,0.,0.]),normal,tangent,q,settings)
        assert candidate is not None
        assert np.array_equal(candidate.pose.q[3:],q[3:])
        assert candidate.position_error < 1e-7
        keys.append(len(kin.generic_ik._affine_inverse_cache))
    assert keys == [1]*len(keys)
    q[3]+=3.
    pose=kin.forward(q);bed=pose.frames[machine.bed]
    candidate=kin.generic_ik.affine_continuation(
        transform_points(np.linalg.inv(bed),pose.tip)+np.array([.2,0.,0.]),
        bed[:3,:3].T@pose.up,tangent,q,settings)
    assert candidate is not None
    assert len(kin.generic_ik._affine_inverse_cache)==2

def test_recorded_stall_pose_has_exact_stationary_rotary_joint_arrival():
    directory=Path(__file__).parent/'fixtures'
    machine=Machine.model_validate(json.loads((directory/'recorded_eight_axis_machine_v23.json').read_text()))
    saved=json.loads((directory/'recorded_stall_pose_v23.json').read_text())
    kin=Kinematics(machine)
    q=np.asarray(saved['current_q'],dtype=float)
    candidate=kin.generic_ik.affine_continuation(
        saved['point'],saved['normal'],saved['tangent'],q,Settings(),rotary=False)
    assert candidate is not None
    assert np.array_equal(candidate.pose.q[kin.rotary],q[kin.rotary])
    assert candidate.position_error<1e-7
    assert candidate.orientation_error<Settings().orientation_tolerance
