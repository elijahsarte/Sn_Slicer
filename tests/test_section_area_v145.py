from types import SimpleNamespace as NS
import numpy as np
import pytest
import trimesh
from shapely import make_valid
from shapely.geometry import Polygon, box, GeometryCollection
from shapely.errors import GEOSException
from sn_slicer.geometry import section
from sn_slicer.field_charts import planar_chart, planar_layer_order
from sn_slicer.config import Settings

# A watertight section path can include a retraced zero-area edge.
def spur_ring(z=0):
    return np.c_[[(0,0),(1,0),(1,1),(0,1),(0,0),(-1,0),(0,0)],np.full(7,z)]

def test_section_removes_only_zero_area_spur_before_empty_overlay():
    mixed=make_valid(Polygon(spur_ring()[:,:2]));assert mixed.geom_type=='GeometryCollection'
    mesh=NS(metadata={},section=lambda **kw:NS(discrete=[spur_ring()]))
    absent=NS(metadata={},section=lambda **kw:None)
    a=section(mesh,0);b=section(absent,0)
    assert a.geom_type=='Polygon' and a.equals(box(0,0,1,1))
    assert a.intersection(b).is_empty
    assert a.area==mixed.area==1.

def test_nested_holes_and_disconnected_islands_are_preserved():
    def ring(poly):return np.c_[np.asarray(poly.exterior.coords),np.zeros(len(poly.exterior.coords))]
    rings=[ring(box(0,0,10,10)),ring(box(2,2,8,8)),ring(box(3,3,4,4)),ring(box(12,0,13,1))]
    mesh=NS(metadata={},section=lambda **kw:NS(discrete=rings))
    r=section(mesh,0);expected=box(0,0,10,10).difference(box(2,2,8,8)).union(box(3,3,4,4)).union(box(12,0,13,1))
    assert r.equals(expected) and r.area==66

def test_failed_overlay_in_one_rigid_proposal_does_not_abort_search(monkeypatch):
    mesh=trimesh.creation.box();parent=trimesh.creation.box();c=NS(id='local',mesh=mesh,substrate=parent)
    calls=[];events=[]
    def check(*args):
        calls.append(1)
        if len(calls)==1:raise GEOSException('Unable to determine overlay result geometry dimension')
        return True
    monkeypatch.setattr('sn_slicer.field_charts.planar_layer_order',check)
    audit=NS(checkpoint=lambda:None,emit=lambda stage,*a,**kw:events.append(stage))
    chart=planar_chart(c,Settings(),audit,[(np.eye(4),0.),(np.eye(4),0.)])
    assert chart is not None and len(calls)==2
    assert events==['field_planar_rejected','field_planar_recovery']

def test_no_candidate_can_be_accepted_only_because_overlay_failed(monkeypatch):
    mesh=trimesh.creation.box();c=NS(id='local',mesh=mesh,substrate=mesh)
    def check(*args):raise GEOSException('overlay failed')
    monkeypatch.setattr('sn_slicer.field_charts.planar_layer_order',check)
    audit=NS(checkpoint=lambda:None,emit=lambda *a,**kw:None)
    assert planar_chart(c,Settings(),audit,[(np.eye(4),0.)]) is None
