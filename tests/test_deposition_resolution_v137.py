import numpy as np
import pytest
from sn_slicer.config import Settings
from sn_slicer.deposition_resolution import compact_indices, localize_micro_intervals


def test_straight_subresolution_edges_conserve_original_integral():
    p=np.column_stack(([0.,.1,.10000001,.100003,.2],np.zeros(5),np.zeros(5)))
    n=np.tile([0.,0.,1.],(5,1));e=np.linalg.norm(np.diff(p,axis=0),axis=1)
    keep=compact_indices(p,p,n,None,e,Settings(),.4)
    assert len(keep)<len(p)
    assert min(np.linalg.norm(np.diff(p[keep],axis=0),axis=1))>=.005
    assert np.add.reduceat(e,keep[:-1]).sum()==pytest.approx(e.sum())


def test_real_reversal_cannot_be_deleted():
    p=np.column_stack(([0.,.1,.098,.2],np.zeros(4),np.zeros(4)))
    n=np.tile([0.,0.,1.],(4,1));e=np.linalg.norm(np.diff(p,axis=0),axis=1)
    np.testing.assert_array_equal(compact_indices(p,p,n,None,e,Settings(),.4),np.arange(4))


def test_localization_retains_height_sides_and_flow():
    p=np.column_stack(([0.,.1,.10000001,.2],np.zeros(4),np.zeros(4)))
    h=np.array([.3,.3,.4,.4]);n=np.tile([0.,0.,1.],(4,1));e=np.linalg.norm(np.diff(p,axis=0),axis=1)
    k,a,v,b,s,r=localize_micro_intervals(p,p,n,h,e,e,e,Settings(),.4)
    assert len(a)==1 and len(r)==1
    assert v.sum()==pytest.approx(e.sum()) and b.sum()==pytest.approx(e.sum()) and s.sum()==pytest.approx(e.sum())
    assert v[1]==0 and h[k[1]]==.3 and h[k[2]]==.4


def test_unresolved_source_collapse_not_hidden():
    p=np.column_stack(([0.,.1,.1,.2],np.zeros(4),np.zeros(4)));src=p.copy();src[2,0]+=.00001
    h=np.array([.3,.3,.4,.4]);n=np.tile([0.,0.,1.],(4,1));e=np.linalg.norm(np.diff(src,axis=0),axis=1)
    assert localize_micro_intervals(p,src,n,h,e,e,e,Settings(),.4) is None
    np.testing.assert_array_equal(compact_indices(p,src,n,h,e,Settings(),.4),np.arange(4))


def test_bracketed_height_step_stops_inverse_bisection_at_physical_resolution():
    from types import SimpleNamespace
    from sn_slicer.field import RotationField
    f=RotationField.__new__(RotationField);calls=[];events=[]
    f.layer_spacing=SimpleNamespace(height=lambda mapped,normal,source,h: .3 if source[0]<.1234567 else .4)
    def resolve(p,include_height=False):
        calls.append(p.copy());return p.copy(),np.array([0.,0.,1.]),1.,1.
    f.map_point=resolve
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda event,*a,**k:events.append((event,k)))
    result=f.map_path(np.array([[0.,0.,0.],[.3,0.,0.]]),Settings(layer_height=.4),audit)
    length=np.linalg.norm(np.diff(result.points,axis=0),axis=1)
    markers=np.flatnonzero((length==0)&(abs(np.diff(result.thickness_scales))>.2))
    assert len(markers)==1
    assert abs(result.points[markers[0],0]-.1234567)<1e-5
    assert len(calls)<65
    assert any(k.get('data',{}).get('localization_limit_mm') for _,k in events)
