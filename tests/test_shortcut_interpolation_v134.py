"""Model-independent closed-boundary interpolation and recorded rotary regression."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, Point, LineString, box
from shapely.ops import unary_union
from sn_slicer.section_interpolation import SectionInterpolator, raster_rows
from sn_slicer.geometry import section
from sn_slicer.conventional import conventional_paths
from sn_slicer.config import Settings, Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.rotary_heading import deposition_candidates

class Audit:
    def checkpoint(self): pass
    def emit(self,*args,**kwargs): pass

@pytest.mark.parametrize('horizontal',[True,False])
@pytest.mark.parametrize('shape',['rectangle','rectangle_hole','annulus','multiple_holes','concave'])
def test_closed_boundary_row_interpolation(horizontal,shape):
    outer=box(-6,-5,6,5)
    hole=Point(0,0).buffer(1.5,quad_segs=32)
    region={'rectangle':outer,'rectangle_hole':outer.difference(hole),'annulus':Point(0,0).buffer(4).difference(hole),'multiple_holes':outer.difference(Point(-2,0).buffer(1.4)).difference(Point(2,0).buffer(1.4)).union(Point(-2,0).buffer(.4)),'concave':Polygon([(-5,-4),(5,-4),(5,4),(1,4),(1,0),(-1,0),(-1,4),(-5,4)])}[shape]
    values=np.unique(np.r_[np.linspace(-5.5,5.5,45),0,1.5,-1.5])
    for v,spans in zip(values,raster_rows(region,values,horizontal)):
        line=LineString([(-8,v),(8,v)] if horizontal else [(v,-8),(v,8)])
        expected=line.intersection(region);actual=unary_union([LineString(s) for s in spans])
        assert actual.length==pytest.approx(expected.length,abs=1e-9)
        assert actual.difference(expected.buffer(1e-8)).length<1e-8
        if shape in ('rectangle_hole','annulus') and v==0:
            assert len(spans)==2
            assert all(LineString(s).intersection(hole.buffer(-1e-8)).length==0 for s in spans)

def ring_solid(through=True):
    n=64;t=np.arange(n)*2*np.pi/n;u=np.c_[np.cos(t),np.sin(t)];square=u/np.max(np.abs(u),axis=1)[:,None]*[6.,5.]
    levels=[(0,square),(2,square),(2,u*4),(6,u*3)];v=[];f=[]
    for z,outer in levels:v.extend(np.c_[outer,np.full(n,z)]);v.extend(np.c_[u*1.3,np.full(n,z)])
    for j in range(len(levels)-1):
        for k in range(n):
            l=(k+1)%n;a=2*n*j;b=a+2*n
            f.extend([(a+k,a+l,b+l),(a+k,b+l,b+k)])
            if levels[j][0]!=levels[j+1][0] and (through or j>=2):f.extend([(a+n+k,b+n+l,a+n+l),(a+n+k,b+n+k,b+n+l)])
    for j,reverse in ([(0,True),(len(levels)-1,False)] if through else [(len(levels)-1,False)]):
        a=2*n*j
        for k in range(n):
            l=(k+1)%n
            for face in [(a+k,a+l,a+n+l),(a+k,a+n+l,a+n+k)]:f.append(face[::-1] if reverse else face)
    if not through:
        bottom=len(v);v.append([0,0,0]);floor=len(v);v.append([0,0,2]);a=4*n+n
        for k in range(n):
            l=(k+1)%n;f.extend([(bottom,l,k),(floor,a+k,a+l)])
    m=trimesh.Trimesh(vertices=v,faces=f,process=True);m.remove_unreferenced_vertices();m.fix_normals();assert m.is_volume;return m

def test_rectangle_base_and_tapered_annulus_sections():
    m=ring_solid();p=SectionInterpolator(m)
    for z in [.1,.4,1.2,1.9,2.1,2.7,3.2,4.9,5.9]:
        a,b=p(z),section(m,z);assert a.symmetric_difference(b).area<1e-6;assert len(a.interiors)==1
    assert p.builds==2 and p.hits==7
    assert p(2.).symmetric_difference(section(m,2.)).area<1e-8 and p.declines==1
    assert p(2.2).area>p(5.8).area

def test_prism_all_layers_interpolate_exactly():
    m=trimesh.creation.box([8,6,4]);m.apply_translation([0,0,2]);p=SectionInterpolator(m)
    for z in np.arange(.2,4,.4):assert p(z).equals(box(-4,-3,4,3))
    assert (p.builds,p.hits,p.declines)==(1,9,0)

def test_actual_conventional_paths_preserve_closed_fill_and_holes():
    m=ring_solid();s=Settings(layer_height=.4,infill=1.,solid_layers=0,walls=1,hollow=False,fast_slicing=True,adaptive_gap_fill=False,instruction_shortcut_version=8)
    a=list(conventional_paths(m,s,Audit(),centered_sections=True));b=list(conventional_paths(m,s,Audit(),centered_sections=True,allow_section_interpolation=False))
    assert set(p.layer for p in a)==set(range(15))
    for layer in range(15):
        x=[LineString(p.points[:,:2]) for p in a if p.layer==layer and p.role=='solid'];y=[LineString(p.points[:,:2]) for p in b if p.layer==layer and p.role=='solid']
        assert len(x)==len(y) and x
        assert sum(p.length for p in x)==pytest.approx(sum(p.length for p in y),abs=1e-6)
        assert unary_union(x).difference(unary_union(y).buffer(1e-7)).length<1e-6
        assert all(p.intersection(Point(0,0).buffer(1.29)).length==0 for p in x)

def test_topology_event_not_bridged():
    a=trimesh.creation.box([4,4,4]);b=trimesh.creation.box([2,2,2]);b.apply_translation([6,0,1]);m=trimesh.util.concatenate([a,b]);p=SectionInterpolator(m)
    assert p(-.5).geom_type=='Polygon' and p(.5).geom_type=='MultiPolygon'
    assert p(0).symmetric_difference(section(m,0)).area<1e-8 and p.declines==1

def test_recorded_mesh_all_layer_sections_agree():
    f=np.load(Path(__file__).parent/'fixtures/recorded_root_section_v134.npz');m=trimesh.Trimesh(vertices=f['vertices'],faces=f['faces'],process=False);p=SectionInterpolator(m)
    for z in np.arange(.2,58,.4):assert p(z).symmetric_difference(section(m,z)).area<1e-5
    assert p.hits>0 and p.builds>0

def test_recorded_short_rotary_move_refines_below_old_fraction():
    d=json.loads((Path(__file__).parent/'fixtures/recorded_rotary_refinement_v134.json').read_text());machine=Machine.model_validate(d['machine']);k=Kinematics(machine)
    q=np.array(d['start']['joints']);start=np.array(d['start']['point']);target=d['target'];point=np.array(target['point']);normal=np.array(target['normal']);tangent=np.array(target['tangent'])
    p=SimpleNamespace(kinematics=k,machine=machine,q=q,current_point=start,_curve=None,settings=Settings.model_validate(d['settings']))
    def direct(c, point):
        # Independent FK check, using denser interpolation than the proposal gate.
        u=np.linspace(0.,1.,9);actual,_=k.part_poses(q+(c.pose.q-q)*u[:,None]);desired=start+(point-start)*u[:,None]
        length=np.linalg.norm(point-start);ratio=np.linalg.norm(np.diff(actual,axis=0),axis=1).sum()/length
        return np.max(np.linalg.norm(actual-desired,axis=1))<=length*.005 and .95<=ratio<=1.05
    p._candidate_direct_interpolation_ok=direct
    assert not list(deposition_candidates(p,point,normal,tangent))
    p.settings=p.settings.model_copy(update={'instruction_shortcut_version':8})
    candidates=list(deposition_candidates(p,point,normal,tangent));assert candidates
    for c in candidates:
        assert np.any(abs(c.pose.q[k.rotary]-q[k.rotary])>1e-7)
        assert p._candidate_direct_interpolation_ok(c,point)


def test_new_hole_opens_above_solid_rectangular_base():
    m=ring_solid(through=False);p=SectionInterpolator(m)
    below,above=p(1.9),p(2.1)
    assert len(below.interiors)==0 and len(above.interiors)==1
    assert len(raster_rows(below,[0.],True)[0])==1
    assert len(raster_rows(above,[0.],True)[0])==2
    for z in (.2,1.9,2.,2.1,3.4,5.8):
        assert p(z).symmetric_difference(section(m,z)).area<1e-6

def test_every_recorded_fallback_has_an_additional_rotary_proposal():
    root=Path(__file__).parent/'fixtures';d=json.loads((root/'recorded_rotary_refinement_v134.json').read_text());k=Kinematics(Machine.model_validate(d['machine']));settings=Settings.model_validate(d['settings'])
    for entry in json.loads((root/'recorded_rotary_fallbacks_v134.json').read_text()):
        q=np.array(entry['start']['joints']);start=np.array(entry['start']['point']);target=entry['target'];point=np.array(target['point']);normal=np.array(target['normal']);tangent=np.array(target['tangent']);length=np.linalg.norm(point-start)
        def direct(c,point):
            u=np.linspace(0.,1.,9);actual,_=k.part_poses(q+(c.pose.q-q)*u[:,None]);desired=start+(point-start)*u[:,None]
            return np.max(np.linalg.norm(actual-desired,axis=1))<=min(settings.position_tolerance,length*.005) and .95<=np.linalg.norm(np.diff(actual,axis=0),axis=1).sum()/length<=1.05
        p=SimpleNamespace(kinematics=k,q=q,settings=settings,_candidate_direct_interpolation_ok=direct)
        assert not list(deposition_candidates(p,point,normal,tangent)),entry['event']
        p.settings=settings.model_copy(update={'instruction_shortcut_version':8})
        candidates=list(deposition_candidates(p,point,normal,tangent));assert candidates,entry['event']
        assert all(np.any(abs(c.pose.q[k.rotary]-q[k.rotary])>1e-7) and direct(c,point) for c in candidates),entry['event']
