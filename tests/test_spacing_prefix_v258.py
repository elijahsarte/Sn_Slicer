"""Only a short ray with no valid hit can omit connectivity work."""
import numpy as np
import pytest

from sn_slicer.field_spacing import LayerSpacing


class TracedSpacing(LayerSpacing):
    def _ray(self, *args, **kwargs):
        result = super()._ray(*args, **kwargs)
        self.rays.append(result)
        return result


@pytest.mark.parametrize('z', [.05, .1])
def test_prefix_miss_avoids_interval_work_and_keeps_full_fallback(z):
    vertices = np.array([[0., 0., 0.], [8., 0., 0.], [0., 8., 0.], [0., 0., 8.]])
    spacing = TracedSpacing(vertices, vertices, np.array([[0, 1, 2, 3]]), np.eye(3)[None])
    spacing.rays = []
    point = np.array([1., 1., z])
    assert spacing.height(point, np.array([0., 0., 1.]), point, .2) == .2
    short, full = spacing.rays
    assert short is None
    assert not full[1].any()
    assert full[2] == pytest.approx(z)
    assert len(full[-1]) == 1


def test_valid_prefix_still_checks_connectivity_without_full_retry():
    vertices = np.array([[0., 0., 0.], [8., 0., 0.], [0., 8., 0.], [0., 0., 8.]])
    spacing = TracedSpacing(vertices, vertices, np.array([[0, 1, 2, 3]]), np.eye(3)[None])
    spacing.rays = []
    point = np.array([1., 1., .5])
    assert spacing.height(point, np.array([0., 0., 1.]), point, .2) == .2
    short, = spacing.rays
    assert short[1].any()
    assert short[2] == pytest.approx(.5)
