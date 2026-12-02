"""Geometry regression from the two actual v136 failed deposition moves."""
from pathlib import Path
import numpy as np
import pytest
from sn_slicer.config import Settings
from sn_slicer.deposition_resolution import compact_indices, localize_micro_intervals
from sn_slicer.position_budget import scaled_position_tolerance

@pytest.mark.parametrize('layer',[2,5])
def test_recorded_micro_edges(layer):
    x=np.load(Path(__file__).parent/'fixtures'/f'recorded_gear_micro_{layer}_v137.npz')
    s=Settings(layer_height=.4,line_width=.45,segment_position_tolerance_factor=.005)
    p=x['points']@x['frame'][:3,:3].T+x['frame'][:3,3];n=x['normals']@x['frame'][:3,:3].T
    src=x['mapped_source'];v=x['scales'];h=.4*x['thickness_scales']
    lengths=np.linalg.norm(np.diff(p,axis=0),axis=1);sl=np.linalg.norm(np.diff(src,axis=0),axis=1)
    base=sl*.4*.45/(np.pi*(1.75/2)**2);e=base*(v[1:]+v[:-1])*.5
    failure=np.linalg.norm(x['recorded_end']-x['recorded_start'])
    assert 0<failure<2e-8
    assert np.any((lengths>0)&(lengths<2e-8))
    idx=compact_indices(p,src,n,h,e,s,.4,scales=v)
    assert idx[0]==0 and idx[-1]==len(p)-1
    e1=np.add.reduceat(e,idx[:-1]);b1=np.add.reduceat(base,idx[:-1]);sl1=np.add.reduceat(sl,idx[:-1])
    p1,src1,n1,h1=p[idx],src[idx],n[idx],h[idx]
    loc=localize_micro_intervals(p1,src1,n1,h1,e1,b1,sl1,s,.4)
    if loc:
        keep,anchors,e1,b1,sl1,records=loc
        p1=p1.copy();src1=src1.copy()
        for a,b,c in anchors:p1[a]=p1[b]=p1[c];src1[a]=src1[b]=src1[c]
        p1,h1=p1[keep],h1[keep]
    ll=np.linalg.norm(np.diff(p1,axis=0),axis=1)
    pieces=np.maximum(1,np.ceil(abs(np.diff(h1))/.005))
    assert np.min((ll/pieces)[ll>0])>=s.minimum_deposition_segment_mm
    assert np.sum(e1)==pytest.approx(np.sum(e),rel=1e-12)
    assert np.sum(b1)==pytest.approx(np.sum(base),rel=1e-12)
    assert np.sum(sl1)==pytest.approx(np.sum(sl),rel=1e-12)
    assert np.all(e1[ll==0]==0)
    assert np.any((ll==0)&(abs(np.diff(h1))>.02))
    assert scaled_position_tolerance(s,failure)==.000025
