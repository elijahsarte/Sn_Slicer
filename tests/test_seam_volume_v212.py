"""Independent analytic seam controls for unequal prism orientations."""
import numpy as np
import pytest
from sn_slicer.deposition_recovery import seam_overlap


def endpoint(tip, axis, length, width, height, outgoing):
    up = np.asarray(axis,dtype=float)
    tangent = np.array([1.,0.,0.])
    axes = np.column_stack([tangent,np.cross(up,tangent),up])
    center = np.asarray(tip)+(1 if outgoing else -1)*length*tangent/2-height*up/2
    return center, axes, np.array([length,width,height])/2


@pytest.mark.parametrize('scale',[.1,1.,10.])
def test_surface_adjacent_strict_positive_volume(scale):
    first = endpoint([0.,0.,0.],[0,0,1],scale,.15*scale,1.2*scale,False)
    second = endpoint([0.,0.,0.],[0,1,0],scale,.2*scale,.6*scale,True)
    assert seam_overlap(first,second)
    # Facing away, the only common points lie in the plane z=0.
    opposed = endpoint([0.,0.,0.],[0,0,-1],scale,.2*scale,1.2*scale,True)
    assert not seam_overlap(first,opposed)
    for gap in (0.,1e-6):
        tangent = endpoint([(.15+gap)*scale,0.,0.],[0,0,1],scale,.15*scale,1.2*scale,True)
        assert not seam_overlap(first,tangent)
