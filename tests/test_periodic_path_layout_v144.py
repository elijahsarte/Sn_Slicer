import numpy as np
from types import SimpleNamespace as NS
from shapely.geometry import box,LineString
from shapely.affinity import rotate,translate
from shapely.ops import unary_union
from sn_slicer.config import Settings
from sn_slicer.periodic_path_layout import repair_periodic_gaps,angular_component_order
from sn_slicer.annular_motion import normal_orbit
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from hashlib import sha256
import pytest

A=NS(checkpoint=lambda:None,emit=lambda *a,**k:None);S=Settings(line_width=.45,gap_min_width_ratio=.5)

@pytest.mark.parametrize('angle',[0,19,90,137])
def test_subpixel_printable_strips_are_found_by_exact_vector_clearance(angle):
    target=translate(rotate(box(0,0,.241,4.1),angle,origin=(0,0)),xoff=10,yoff=10)
    paths=[];res=repair_periodic_gaps(target,paths,40.,S,A)
    assert paths and res.buffer(-.225*.49).is_empty
    for p,role,w in paths:
        line=LineString(p);assert w>=.225 and target.covers(line) and line.distance(target.boundary)>=w/2-1e-10


def test_order_is_stable_within_islands_and_merges_periodic_seam():
    P=30.;target=unary_union([box(0,0,1,4),box(29,0,30,4),box(9,0,11,4),box(19,0,21,4)])
    items=[(np.array([[x,.5],[x,3.5]]),role,None) for role in ('wall','solid') for x in (10.,20.,29.5,.5)]
    ordered=angular_component_order(items,target,P);xs=[p[0,0] for p,_,_ in ordered]
    assert xs==[29.5,.5,29.5,.5,10.,10.,20.,20.]
    assert [role for p,role,w in ordered if p[0,0]==10.]==['wall','solid']


def test_axis_certificate_short_arcs_constant_normals_and_invalid_axis():
    a=np.deg2rad([12.,13.]);n=np.c_[np.cos(a),np.sin(a),np.zeros(2)]
    assert normal_orbit(n,3.) is None
    axis,angles=normal_orbit(n,3.,axis_hint=[0,0,1]);np.testing.assert_allclose(angles,np.deg2rad([0.,1.]))
    assert normal_orbit(n,3.,axis_hint=[1,0,0]) is None
    assert normal_orbit(n[[0,0]],3.,axis_hint=[0,0,1]) is not None


def test_radial_axis_metadata_participates_in_replay_hash():
    pytest.importorskip("manifold3d");from sn_slicer.planner import hash_prepared_path
    from dataclasses import replace
    p=np.array([[0.,0.,0.],[1.,0.,0.]]);path=PathSegment(p,0,'wall',0.)
    mapped=MappedPath(p,np.array([[0,1.,0],[0,1.,0]]),np.ones(2),p)
    chunk=NS(id='x',to_part=np.eye(4));a,b=sha256(),sha256()
    hash_prepared_path(a,chunk,path,mapped);hash_prepared_path(b,chunk,replace(path,annular_axis=(0,0,1)),mapped)
    assert a.digest()!=b.digest()
