"""Spacing proposals must remain local when the target ray misses material."""
import numpy as np
import pytest
from scipy.spatial import Delaunay

from sn_slicer.field_spacing import LayerSpacing


def blocks(*bounds):
    parts = [np.array([[x,y,z] for x in xs for y in (-1.,1.) for z in zs])
             for xs,zs in bounds]
    points = np.concatenate(parts)
    cells = np.concatenate([Delaunay(part).simplices+8*i for i,part in enumerate(parts)])
    return points,cells


def test_overhang_cache_preserves_distinct_thickness_at_rounded_target():
    points,cells = blocks(((-1.,1.),(127.,128.)))
    field = LayerSpacing(points,points,cells,np.repeat(np.eye(3)[None],len(cells),axis=0))
    p = np.array([1.,0.,128.])
    n = np.array([-.6,0.,.8])
    h = .4
    other = np.nextafter(h,1.)
    assert p[2]-h==p[2]-other and h/n[2]!=other/n[2]
    assert field.height(p,n,p,h)==h/n[2]
    assert field.height(p,n,p,other)==other/n[2]


@pytest.mark.parametrize('miss',[1e-8,0.])
def test_last_uncovered_ray_segment_counts_toward_gap_allowance(miss):
    points,cells = blocks(((miss,1.),(0.,1.)),((-1.,1.),(2.,3.)))
    warped = points.copy()
    warped[:8,2] -= .01
    field = LayerSpacing(points,warped,cells,np.repeat(np.eye(3)[None],len(cells),axis=0),
                         gap_allowance=.04)
    p = np.array([0.,.13,2.25])
    # Local spacing 1.51. The lower block's plane intersects at 1.5,
    # but there is at least 1 mm of air even for a grazing hit.
    assert field.height(p,np.array([0.,0.,1.]),p,1.51)==pytest.approx(1.51)
