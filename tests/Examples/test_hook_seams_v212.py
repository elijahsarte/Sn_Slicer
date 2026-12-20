"""Actual private post-deposition endpoint prisms, including both wall closures.

Fresh 20261219T045107-64ba3fa7 at command boundary 4934. The v211
nested-stroke probe ran in axis 1 order on 20261219T061414-654dfda6.
This checks physical overlap only, without inferring a complete slice.
"""
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.deposition_recovery import seam_overlap


@pytest.mark.parametrize('contour',[0,1])
@pytest.mark.parametrize('edge',range(4))
def test_private_stroke_overlap(contour,edge):
    path=Path(__file__).parent/'fixtures'/'hook_access_v209'/'private_endpoints_v211.npz'
    with np.load(path,allow_pickle=False) as data:
        def endpoint(i,side):
            return tuple(data[f'{contour}_{i}_{side}_{field}'] for field in ('center','axes','half'))
        previous=endpoint(edge,'end')
        following=endpoint((edge+1)%4,'begin')
    c,a,h=previous
    d,b,k=following
    # Original center-height balls were separated at all eight junctions.
    assert np.linalg.norm(c+a[:,0]*h[0]-(d-b[:,0]*k[0])) > min(h[1:])+min(k[1:])
    assert seam_overlap(previous,following)
    assert not seam_overlap(previous,(d+np.array([100.,0.,0.]),b,k))
