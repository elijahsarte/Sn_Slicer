import numpy as np
import pytest
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.circle_path import fit_circle, circle_fraction, circle_length
from sn_slicer.config import Settings, default_machine
from sn_slicer.geometry import Document
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Planner


def ring(radius=3., count=192, center=(0.,0.)):
    theta=np.linspace(0,2*np.pi,count+1)
    points=np.c_[radius*np.cos(theta)+center[0],radius*np.sin(theta)+center[1],np.full(len(theta),.4)]
    points[-1]=points[0]
    return points


def test_circle_fits_bound_polygon_edges_not_just_vertices():
    assert fit_circle(ring(count=24),.01) is None
    anchors,metadata=fit_circle(ring(),.01)
    assert len(anchors)==5
    assert metadata['fit_error_mm']==pytest.approx(3*(1-np.cos(np.pi/192)),abs=1e-12)
    curve={**metadata,'center':np.array(metadata['center']),'normal':np.array([0.,0.,1.])}
    assert circle_length(anchors[0],anchors[1],curve)==pytest.approx(3*np.pi/2)
    np.testing.assert_allclose(circle_fraction(anchors[0],anchors[1],.5,curve),[3/np.sqrt(2),3/np.sqrt(2),.4])
    ellipse=ring();ellipse[:,0]*=1.04
    assert fit_circle(ellipse,.01) is None
    assert fit_circle(ring()[:-1],.01) is None
    corners=np.array([[0,0,0],[2,0,0],[2,2,0],[0,2,0],[0,0,0]])
    square=np.vstack([a+np.linspace(0,1,10,endpoint=False)[:,None]*(b-a) for a,b in zip(corners[:-1],corners[1:])]+[corners[:1]])
    assert fit_circle(square,.01) is None
    invalid=ring();invalid[12]=np.nan
    assert fit_circle(invalid,.01) is None


@pytest.mark.parametrize('offset',[(0.,0.),(4.,-2.)])
def test_actual_rotary_motion_keeps_circle_and_extrusion_on_subdivision(tmp_path,offset):
    mesh=trimesh.creation.cylinder(radius=3,height=.4,sections=128)
    mesh.apply_translation([*offset,.2])
    settings=Settings(layer_height=.4,line_width=.5,walls=1,hollow=False,infill=0,solid_layers=0,
                      segment_length=.8,record_state=False,visual_enabled=False,record_replay=False,
                      chord_tolerance=.04,allow_planar_fallback=False,instruction_math=True)
    events=[];audit=Audit(settings,tmp_path,events.append)
    try:plan=Planner(Document(mesh,'circle','test',np.zeros(3)),default_machine(),settings,audit).run()
    finally:audit.close()
    assert plan.complete and any(e['stage']=='circle_path' for e in events)
    kin=Kinematics(default_machine());previous=kin.home
    length=extrusion=0.;maximum_error=0.
    radius=3-.25
    for instruction in plan.instructions:
        q=np.asarray(instruction.joints)
        if instruction.kind=='extrude':
            pts,_=kin.part_poses(previous+(q-previous)*np.linspace(0,1,301)[:,None])
            radial=np.linalg.norm(pts[:,:2]-offset,axis=1)
            maximum_error=max(maximum_error,float(abs(radial-radius).max()))
            length+=np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
            extrusion+=instruction.extrusion
        previous=q
    assert maximum_error<settings.chord_tolerance
    assert length==pytest.approx(2*np.pi*radius,rel=.003)
    expected_volume=length*settings.line_width*settings.layer_height
    assert extrusion*np.pi*(default_machine().filament_diameter/2)**2==pytest.approx(expected_volume,rel=.001)
    decisions=[e['math']['instruction_calculations']['motion_selection'] for e in events
               if e['stage']=='instruction' and e['data']['instruction']['kind']=='extrude']
    assert all('circle' in d['interpolation_equation'] for d in decisions)
