"""Latest archived gear: geometry evidence, periodic chart and full winding FK.
Native Boolean construction and actual material-prefix replay are separate
integration requirements. These tests never stub those as successful.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
import trimesh
from shapely import from_wkb
from shapely.geometry import box
from sn_slicer.annular_chart import fit_attachment,RadialChart,RadialSections,radial_paths,stitch_periodic,radial_minimum,localized_wedge,layer_sections
from sn_slicer.annular_motion import spindle_seeds,normal_orbit
from sn_slicer.config import Settings,Machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.rotary_heading import local_bed_turn_candidates,endpoint
from sn_slicer.position_budget import scaled_position_tolerance
from sn_slicer.math3d import unit
FIX=Path(__file__).parent/'fixtures';D=json.loads((FIX/'recorded_annular_v143.json').read_text());A=np.load(FIX/'recorded_annular_v143.npz');S=Settings.model_validate(D['settings']);AUDIT=NS(checkpoint=lambda:None,emit=lambda *a,**k:None)

def chart():
    f=fit_attachment(A['contact'],.03);assert f is not None and f.residual<.004
    c=D['chart'];return RadialChart(f,c['low'],c['high'],c['zlo']-f.origin[2],c['zhi']-f.origin[2],S)


def test_latest_failure_is_not_a_circumferential_path():
    p=A['failed_path'];angles=np.unwrap(np.arctan2(p[:,1],p[:,0]));assert abs(angles[-1]-angles[0])<1e-8
    assert np.ptp(np.rad2deg(angles))<35
    assert D['failure']['context']['layer']==62 and D['failure']['code']=='SEGMENT_TIME_LIMIT'


def test_recorded_radial_section_uses_the_actual_source_mesh():
    c=chart();f=RadialSections(c,trimesh.Trimesh(A['vertices'],A['faces'],process=False));b=RadialSections(c,trimesh.Trimesh(A['core_vertices'],A['core_faces'],process=False));mid=np.mean(c.levels[:2]);actual=f(mid).difference(b(mid));expected=from_wkb(str(A['section_wkb'][0]));assert actual.symmetric_difference(expected).area<1e-5
    assert abs((f.mesh.volume-b.mesh.volume)-D['chart']['exact_volume'])<1e-6


def test_all_recorded_radial_layers_generate_paths_with_no_printable_coverage_gap():
    c=chart();records=[(j,lo,hi,from_wkb(str(w))) for j,(lo,hi,w) in enumerate(zip(c.levels[:-1],c.levels[1:],A['section_wkb']))];paths=list(radial_paths(c,records,S,AUDIT))
    assert len(set(p.layer for p,m in paths))==16
    for p,m in paths:
        assert len(p.points)==len(m.points) and np.isfinite(m.points).all();assert np.all(m.thickness_scales>0) and np.all(m.volume_scales>0)
        assert np.max(np.abs(m.normals@c.frame.linear[2]))<1e-10
        assert np.linalg.norm(np.diff(m.points,axis=0),axis=1).min()>1e-8
    assert any(np.ptp(np.rad2deg(np.unwrap(np.arctan2(m.points[:,1],m.points[:,0]))))>120 for p,m in paths)


@pytest.mark.parametrize('ellipse',[(10.,10.),(12.,10.),(8.,13.)])
def test_elliptic_attachment_rotation_and_open_arc_rejection(ellipse):
    a=np.linspace(0,2*np.pi,96,endpoint=False);p=np.concatenate([np.c_[ellipse[0]*np.cos(a),ellipse[1]*np.sin(a),np.full(len(a),z)] for z in (-2,2)])
    from scipy.spatial.transform import Rotation
    R=Rotation.from_euler('xyz',[27,19,-42],degrees=True).as_matrix();p=p@R.T+[3,-7,8];fit=fit_attachment(p,.01,[R[:,2]]);assert fit and fit.residual<1e-8
    assert abs(fit.radius-np.sqrt(np.prod(ellipse)))<1e-8
    assert fit_attachment(p[np.tile(a<np.pi/2,2)],.01,[R[:,2]]) is None


def test_periodic_seam_and_complete_ring_wall():
    p=stitch_periodic([np.array([[.2,1.],[0.,1.]]),np.array([[.8,1.],[1.,1.]])],1.)
    assert len(p)==1 and abs(np.linalg.norm(np.diff(p[0],axis=0),axis=1).sum()-.4)<1e-8
    c=chart();paths=list(radial_paths(c,[(0,c.levels[0],c.levels[1],box(0,-2,c.period,2))],S.model_copy(update={'adaptive_gap_fill':False}),AUDIT))
    assert any(abs(np.ptp(p.points[:,0])/(c.period*np.mean(c.levels[:2])/c.frame.radius)-1)<1e-7 for p,m in paths if p.role=='wall')
    for p,m in paths:
        if p.role=='wall':assert np.linalg.norm(m.points[-1]-m.points[0])<1e-7


@pytest.mark.parametrize('direction',[1,-1])
def test_entire_revolution_upright_and_single_spindle(direction):
    from sn_slicer.collision import CollisionWorld
    k=Kinematics(Machine.model_validate(D['machine']));world=CollisionWorld(k,S,AUDIT);theta=direction*np.linspace(0,2*np.pi,481);n=np.c_[np.cos(theta),np.sin(theta),np.zeros(len(theta))];p=12*n+[0,0,55.];a=spindle_seeds(k,p,n,k.home,S,AUDIT);c,axis,delta=next(a)
    assert axis==5 and abs(abs(delta[-1])-360)<1e-7
    q=c.pose.q.copy();spindle=axis
    plan=NS(q=q.copy(),current_point=p[0],_target_start_normal=n[0],kinematics=k,settings=S,_annular_spindle_axis=spindle)
    def direct(c,target):
        u=np.linspace(0,1,7);x,up=k.part_poses(plan.q+u[:,None]*(c.pose.q-plan.q));L=np.linalg.norm(target-plan.current_point);return np.linalg.norm(x-(plan.current_point+u[:,None]*(target-plan.current_point)),axis=1).max()<=scaled_position_tolerance(S,L)+1e-10 and .95<=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()/L<=1.05
    plan._candidate_direct_interpolation_ok=direct
    for j in range(1,len(p)):
        t=unit(p[j]-p[j-1]);cs=local_bed_turn_candidates(plan,p[j],n[j],t,rotary=False);end=next(cs);changed=np.flatnonzero(k.rotary&(abs(end.pose.q-plan.q)>1e-7));assert changed.tolist()==[axis]
        for u in (0.,.5,1.):np.testing.assert_allclose(k.forward(plan.q+u*(end.pose.q-plan.q)).up,[0,0,1],atol=1e-8)
        assert direct(end,p[j]);assert world.sweep(plan.q,end.pose.q,np.array([p[j-1],p[j]])).clear
        plan.q=end.pose.q;plan.current_point=p[j];plan._target_start_normal=n[j]
    assert abs(abs(plan.q[axis]-q[axis])-360)<1e-6
