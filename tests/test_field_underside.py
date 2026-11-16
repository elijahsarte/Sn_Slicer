import numpy as np
import pytest
from sn_slicer.field import RotationField,_compact_inverse_roundoff,MappedPath,compact_mapped_roundoff
from sn_slicer.audit import Audit
from sn_slicer.config import Settings


def test_mapping_keeps_interpolated_undersides_on_the_contact_plane(tmp_path):
    field=RotationField.__new__(RotationField)
    def mapped(point,include_height=False):
        theta=point[0]*np.pi/6
        normal=np.array([np.sin(theta),0,np.cos(theta)])
        return point.copy(),normal,1.,1.
    field.map_point=mapped
    class Spacing:
        def height(self,point,normal,source,thickness):return point[2]/normal[2]
    field.layer_spacing=Spacing()
    settings=Settings(record_state=False)
    audit=Audit(settings,tmp_path)
    try:result=field.map_path(np.array([[0.,0,.4],[2.,0,.4]]),settings,audit)
    finally:audit.close()
    assert len(result.points)>2
    for i in range(len(result.points)-1):
        for t in np.linspace(0,1,17):
            point=(1-t)*result.points[i]+t*result.points[i+1]
            normal=(1-t)*result.normals[i]+t*result.normals[i+1];normal/=np.linalg.norm(normal)
            height=.4*((1-t)*result.thickness_scales[i]+t*result.thickness_scales[i+1])
            assert abs((point-normal*height)[2])<=.0051


@pytest.mark.parametrize('front_width',[1e-5,1e-9])
def test_sharp_continuous_height_front_retains_underside_fidelity(tmp_path,front_width):
    field=RotationField.__new__(RotationField)
    def exact(point):
        value=np.tanh(point[0]/front_width)
        theta=.4+.04*value
        return np.array([np.sin(theta),0.,np.cos(theta)]),4.6+.04*value
    def mapped(point,include_height=False):
        normal,height=exact(point)
        return point.copy(),normal,1.,height/.4
    class Spacing:
        def height(self,point,normal,source,thickness):return exact(point)[1]
    field.map_point=mapped;field.layer_spacing=Spacing()
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:result=field.map_path(np.array([[-.5,0.,.4],[.5,0.,.4]]),settings,audit)
    finally:audit.close()
    for a,b,na,nb,ha,hb in zip(result.points[:-1],result.points[1:],result.normals[:-1],result.normals[1:],
                              result.thickness_scales[:-1]*.4,result.thickness_scales[1:]*.4):
        if np.linalg.norm(a-b)<1e-12:continue
        middle=(a+b)*.5;normal=(na+nb)/np.linalg.norm(na+nb)
        n,h=exact(middle)
        assert np.linalg.norm((middle-normal*(ha+hb)*.5)-(middle-n*h))<=.0051


def test_deeper_mapping_still_rejects_unresolved_normal_discontinuity(tmp_path):
    from sn_slicer.audit import PlanningError
    field=RotationField.__new__(RotationField)
    def mapped(point,include_height=False):
        theta=0. if point[0]<.123456789 else .2
        return point.copy(),np.array([np.sin(theta),0.,np.cos(theta)]),1.,1.
    class Spacing:
        def height(self,point,normal,source,thickness):return .4
    field.map_point=mapped;field.layer_spacing=Spacing()
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    try:
        with pytest.raises(PlanningError) as caught:
            field.map_path(np.array([[0.,0.,.4],[1.,0.,.4]]),settings,audit)
        assert caught.value.code=='MAPPING_TOLERANCE'
        assert caught.value.details['depth']==40
    finally:audit.close()


def test_roundoff_compaction_keeps_volume_and_one_sided_height_markers(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    source=[np.array([x,0.,0.4]) for x in (0.,7e-9,4e-8,4e-8,4.5e-8,8e-8)]
    heights=[1.,1.,1.,.9,.9,.9]
    records=[(p.copy(),np.array([0.,0.,1.]),2.,height) for p,height in zip(source,heights)]
    def resolve(p):return p.copy(),np.array([0.,0.,1.]),2.,1. if p[0]<4e-8 else .9
    try:result,points=_compact_inverse_roundoff(records,source,resolve,.4,audit)
    finally:audit.close()
    assert len(result)==4
    assert result[1][3]==1. and result[2][3]==.9
    np.testing.assert_array_equal(points[1],points[2])
    before=sum(np.linalg.norm(b-a)*2 for a,b in zip(source[:-1],source[1:]))
    after=sum(np.linalg.norm(b-a)*2 for a,b in zip(points[:-1],points[1:]))
    assert before==after


def test_roundoff_compaction_cannot_erase_a_flow_change(tmp_path):
    settings=Settings(record_state=False);audit=Audit(settings,tmp_path)
    source=[np.array([x,0.,.4]) for x in (0.,7e-9,4e-8)]
    records=[(p.copy(),np.array([0.,0.,1.]),scale,1.) for p,scale in zip(source,(1.,2.,1.))]
    try:result,points=_compact_inverse_roundoff(records,source,lambda p:None,.4,audit)
    finally:audit.close()
    assert len(result)==3


def test_prepared_roundoff_preserves_linear_height_and_both_sides_of_jump(tmp_path):
    source=np.array([[x,0.,.4] for x in (0.,7e-9,4e-8,4e-8,4.5e-8,8e-8)])
    heights=np.array([1.+x for x in source[:3,0]]+[.9+x for x in source[3:,0]])
    mapped=MappedPath(source.copy(),np.tile([0.,0.,1.],(6,1)),np.full(6,2.),source,heights)
    audit=Audit(Settings(record_state=False),tmp_path)
    try:result=compact_mapped_roundoff(mapped,.4,audit)
    finally:audit.close()
    assert len(result.points)==4
    np.testing.assert_array_equal(result.source_points[[1,2]],source[[2,3]])
    np.testing.assert_array_equal(result.thickness_scales[[1,2]],heights[[2,3]])
    before=np.sum(np.linalg.norm(np.diff(source,axis=0),axis=1)*2)
    after=np.sum(np.linalg.norm(np.diff(result.source_points,axis=0),axis=1)*2)
    assert before==after
    for a,b,ha,hb in zip(result.points[:-1],result.points[1:],result.thickness_scales[:-1],result.thickness_scales[1:]):
        if np.array_equal(a,b):continue
        for t in np.linspace(0,1,9):
            x=(1-t)*a[0]+t*b[0]
            expected=(1. if b[0]<=4e-8 else .9)+x
            assert abs((1-t)*ha+t*hb-expected)<1e-15


def test_prepared_compaction_cannot_hide_real_corner_or_height_peak(tmp_path):
    source=np.array([[0.,0.,.4],[7e-9,0.,.4],[4e-8,0.,.4]])
    audit=Audit(Settings(record_state=False),tmp_path)
    try:
        for corner,heights in [(1e-7,np.ones(3)),(0.,np.array([1.,1.1,1.]))]:
            points=source.copy();points[1,1]=corner
            mapped=MappedPath(points,np.tile([0.,0.,1.],(3,1)),np.ones(3),source,heights)
            result=compact_mapped_roundoff(mapped,.4,audit)
            np.testing.assert_array_equal(result.points,points)
            np.testing.assert_array_equal(result.thickness_scales,heights)
    finally:audit.close()
