"""Conserved flow and actual substrate contact for varying physical heights."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.config import Settings
from sn_slicer.height_profile import print_height_profile
from sn_slicer.support import MaterialSupport


class RecordingPlanner:
    def __init__(self, contact=None):
        self.audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None,
                                   scope=lambda **k:nullcontext())
        self._source_calculation=None
        self.moves=[];self.contact=contact

    def print_segment(self, end, normal, tangent, rotary, extrusion):
        if self.contact is not None:
            previous=self.moves[-1][0] if self.moves else np.array([0.,0.,.4])
            points=np.linspace(previous,end,5)
            assert self.contact.contacts(points,np.tile(normal,(5,1)),self._layer_thickness).all()
        self.moves.append((end.copy(),normal.copy(),self._layer_thickness,extrusion))


@pytest.mark.parametrize('heights',[(.217,.235),(.235,.217),(.217,.217)])
@pytest.mark.parametrize('scales',[(1.,1.),(.3,4.),(4.,.3)])
def test_flow_conserved_and_scalar_height_encloses_prepared_profile(heights,scales):
    p=RecordingPlanner();start=np.array([0.,0.,.4]);end=np.array([1.,0.,.4]);normal=np.array([0.,0.,1.])
    print_height_profile(p,start,end,normal,normal,np.array([1.,0.,0.]),False,.1234567,
                         np.array(heights),np.array(scales),.4)
    assert sum(m[3] for m in p.moves)==pytest.approx(.1234567,abs=1e-16)
    np.testing.assert_array_equal(p.moves[-1][0],end)
    previous=0.
    for point,n,height,amount in p.moves:
        a,b=previous,float(point[0]);previous=b
        endpoints=np.interp([a,b],[0.,1.],heights)
        assert height>=max(endpoints)-1e-15
        assert height-min(endpoints)<=.005+1e-15
        # Integrate the independent linear density over the original source interval.
        average_density=scales[0]+(scales[1]-scales[0])*(a+b)/2
        expected=.1234567*(b-a)*average_density/np.mean(scales)
        assert amount==pytest.approx(expected,abs=1e-16)
        np.testing.assert_array_equal(n,normal)
    assert p._source_calculation is None and p._height_profile is None


def test_real_sloped_substrate_mean_height_loses_contact_but_bounded_profile_does_not():
    heights=np.array([.21695533115391266,.23517875851071138])
    support=MaterialSupport(Settings(layer_height=.4,line_width=.45),None)
    # Earlier material lies close to the geometric overhang allowance. The end
    # cannot be supported by the mean current height, but the true profile can.
    a=np.array([0.,heights[0]+.225+.02-.001,.4-heights[0]])
    b=np.array([1.,heights[1]+.225+.02-.001,.4-heights[1]])
    normal=np.array([0.,0.,1.]);support.add(a,b,normal,.2)
    points=np.column_stack((np.linspace(0,1,21),np.zeros(21),np.full(21,.4)))
    normals=np.tile(normal,(21,1))
    assert not support.contacts(points,normals,float(heights.mean())).all()
    assert support.contacts(points,normals,np.linspace(*heights,21)).all()
    p=RecordingPlanner(support)
    print_height_profile(p,points[0],points[-1],normal,normal,np.array([1.,0.,0.]),False,.1,heights,np.ones(2),.4)
    assert len(p.moves)==4
    assert len(support.beads)==1 # No interval may act as its own source-path foundation.


def test_contact_failure_is_propagated_and_source_metadata_restored():
    p=RecordingPlanner();original={'source':'edge'};p._source_calculation=original
    def reject(*a):raise RuntimeError('physical validation rejected')
    p.print_segment=reject
    with pytest.raises(RuntimeError,match='physical validation'):
        print_height_profile(p,np.zeros(3),np.ones(3),np.array([0.,0.,1.]),np.array([0.,0.,1.]),
                             np.array([1.,0.,0.]),False,.1,np.array([.2,.22]),np.ones(2),.4)
    assert p._source_calculation is original and p._height_profile is None
