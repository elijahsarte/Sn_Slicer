"""Equivalence tests for revision 2027-01-01.435 rigid SE(3) inverses."""
import numpy as np
from scipy.spatial.transform import Rotation

from sn_slicer.math3d import rigid_inverse, rigid_inverse_point, transform_points


def test_rigid_inverse_and_point_match_numpy_inv():
    rng = np.random.default_rng(99)
    for _ in range(50):
        mat = np.eye(4)
        mat[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        mat[:3, 3] = rng.uniform(-200.0, 200.0, size=3)
        pt = rng.uniform(-100.0, 100.0, size=3)

        ref_inv = np.linalg.inv(mat)
        got_inv = rigid_inverse(mat)
        np.testing.assert_allclose(got_inv, ref_inv, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(got_inv @ mat, np.eye(4), atol=1e-12)

        ref_pt = transform_points(ref_inv, pt)
        got_pt = rigid_inverse_point(mat, pt)
        np.testing.assert_allclose(got_pt, ref_pt, atol=1e-12, rtol=1e-12)
