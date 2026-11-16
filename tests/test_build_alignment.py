import numpy as np
from scipy.spatial.transform import Rotation
from sn_slicer.math3d import build_alignment_vectors,unit


def test_downward_and_nearly_downward_directions_are_not_zero_rotations():
    directions=unit(np.array([[0.,0.,1.],[0.,0.,-1.],[1e-10,0.,-1.],[0.,1.,0.],[1.,2.,3.]]))
    vectors=build_alignment_vectors(directions)
    np.testing.assert_allclose(Rotation.from_rotvec(vectors).apply(directions),np.tile([0.,0.,1.],(len(directions),1)),atol=1e-12)
    assert np.linalg.norm(vectors[1])==np.pi
    np.testing.assert_array_equal(vectors[0],np.zeros(3))


def test_downward_rotation_respects_existing_field_angle_cap():
    vector=build_alignment_vectors([0.,0.,-1.],120.)
    assert np.isclose(np.linalg.norm(vector),np.deg2rad(120.))
    result=Rotation.from_rotvec(vector).apply([0.,0.,-1.])
    assert np.isclose(result[2],.5)
    np.testing.assert_array_equal(build_alignment_vectors([0.,0.,-1.],0.),np.zeros(3))
