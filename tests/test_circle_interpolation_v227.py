"""Keep the previous pointwise source formula as an independent reference."""
import numpy as np
import pytest

from sn_slicer.circle_path import circle_interpolator


@pytest.mark.parametrize('angle', [-np.pi/2, -.15, 1e-6, .65, np.pi/2])
def test_cached_basis_matches_every_scalar_sample(angle):
    center = np.array([1.7,-2.1,4.3])
    normal = np.array([1.,2.,-3.])/np.sqrt(14.)
    radial = np.array([2.,-1.,0.])/np.sqrt(5.)
    radius = 2.9
    start = center + radius*radial + .0001*normal
    end = center + radius*(radial*np.cos(angle)+np.cross(normal, radial)*np.sin(angle))
    arc = circle_interpolator(start, end, dict(center=center, normal=normal, radius=radius))
    for fraction in np.linspace(0,1,101):
        a, b = start-center, end-center
        a -= normal*np.dot(a,normal)
        b -= normal*np.dot(b,normal)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        theta = np.arctan2(np.dot(normal,np.cross(a,b)),np.dot(a,b))
        expected = center+radius*(a*np.cos(fraction*theta)+np.cross(normal,a)*np.sin(fraction*theta))
        np.testing.assert_array_equal(arc(fraction), expected)
