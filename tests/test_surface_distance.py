import numpy as np
import pytest
from scipy.spatial.distance import directed_hausdorff

from sn_slicer.audit import Cancelled
from sn_slicer.simulation import _surface_distances


def test_full_surfaces_avoid_two_face_stride_aliasing():
    reference=np.zeros((40,50,21),dtype=bool);reference[:,:,0]=True;reference[:,:,20]=True
    printed=reference.copy();printed[0,0,0]=False
    a=np.argwhere(reference)*.1;b=np.argwhere(printed)*.1
    # Reproduce the previous lexicographic stride: removing one point reverses
    # the retained-face parity, creating a fictitious two-millimetre defect.
    assert directed_hausdorff(a[::2],b[::2],seed=0)[0]==pytest.approx(2.)
    result=_surface_distances(reference,printed,np.zeros(3),.1)
    assert result['surface_hausdorff_mm']==pytest.approx(.1)
    assert result['surface_points_compared']==[4000,3999]
    assert result['surface_points_compared']==result['surface_points_before_sampling']


def test_exact_tree_distances_match_library_full_set_hausdorff():
    rng=np.random.default_rng(783)
    reference=rng.random((11,8,7))<.2;printed=rng.random(reference.shape)<.3
    pitch=.17;origin=np.array([1e6,-2e6,3e6])
    a=np.argwhere(reference)*pitch;b=np.argwhere(printed)*pitch
    expected=max(directed_hausdorff(a,b,seed=0)[0],directed_hausdorff(b,a,seed=0)[0])
    result=_surface_distances(reference,printed,origin,pitch)
    assert result['surface_hausdorff_mm']==pytest.approx(expected,abs=1e-12)
    witness=result['surface_distance_witness_mm']
    assert np.linalg.norm(np.array(witness['reference'])-witness['print'])==pytest.approx(expected,abs=1e-9)


def test_surface_budget_is_checked_before_collecting_coordinates(monkeypatch):
    mask=np.ones((3,3,3),dtype=bool)
    monkeypatch.setattr(np,'argwhere',lambda *_:pytest.fail('Must not allocate coordinate arrays'))
    result=_surface_distances(mask,mask,np.zeros(3),.1,max_points=20)
    assert result['surface_distance_failure_code']=='SURFACE_DISTANCE_POINT_LIMIT'
    assert 'surface_hausdorff_mm' not in result
    assert result['surface_points_compared']==[0,0]


def test_exact_surface_distance_obeys_cancellation():
    def cancel():raise Cancelled()
    with pytest.raises(Cancelled):
        _surface_distances(np.ones((2,2,2),dtype=bool),np.ones((2,2,2),dtype=bool),
                           np.zeros(3),.1,cancel)
