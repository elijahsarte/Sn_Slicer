"""An exclusion certificate cannot assume a particular motion topology."""
import numpy as np
import pytest

from sn_slicer.circle_path import affine_arc_excluded


@pytest.mark.parametrize('direction', [-1, 1])
def test_midpoint_exclusion_keeps_boundary_and_nonlinear_motion(direction):
    origin = np.array([14., -5., 8.])
    normal = np.array([1., 0., 0.])
    curve = dict(center=origin, normal=normal, radius=1., direction=direction)
    a = origin + [0., .8, -.6 * direction]
    b = origin + [0., .8, .6 * direction]
    q = np.arange(9.)
    end = q.copy()
    end[[2, 7]] += 1
    axes = (7, 2, 8)
    # Sagitta .2. With .1 tolerance, a .1 displaced chord touches both limits.
    assert not affine_arc_excluded(curve, a, b, .1, q, end, axes)
    assert not affine_arc_excluded(curve, a, b, .1 - 1e-12, q, end, axes)
    assert affine_arc_excluded(curve, a, b, .09, q, end, axes)
    assert not affine_arc_excluded(curve, a, b, .09, q, end, (7,))
    end[5] += 1e-12
    assert not affine_arc_excluded(curve, a, b, 0., q, end, axes)
