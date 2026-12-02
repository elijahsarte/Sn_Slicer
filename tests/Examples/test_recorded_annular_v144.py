"""Newest archived run: radial preparation declined on a printable strip.

The mesh arrays and source settings match the latest replay. The support
geometry comes from the archive's earlier exact-volume core fixture (see
provenance); native complementary-solid creation remains a separate test.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
from shapely import from_wkb
from shapely.geometry import Point
from shapely.affinity import scale
from sn_slicer.annular_chart import AnnularFrame,RadialChart,radial_paths
from sn_slicer.annular_motion import spindle_seeds,normal_orbit
from sn_slicer.config import Settings,Machine
from sn_slicer.geometry import polygons
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import transform_points,unit
from sn_slicer.rotary_heading import local_bed_turn_candidates,endpoint
from sn_slicer.position_budget import scaled_position_tolerance
from sn_slicer.collision import CollisionWorld

FIX=Path(__file__).parent/'fixtures'; D=json.loads((FIX/'recorded_annular_v144.json').read_text()); A=np.load(FIX/'recorded_annular_v144_sections.npz'); OLD=json.loads((FIX/'recorded_annular_v143.json').read_text()); S=Settings.model_validate(D['settings']); AUDIT=NS(checkpoint=lambda:None,emit=lambda *a,**k:None)
T=np.linalg.inv(A['frame'])

def chart():
    f=AnnularFrame(A['origin'],A['linear'],float(A['radius']),float(A['residual']))
    return RadialChart(f,*A['levels'][[0,-1]],float(A['zlo']),float(A['zhi']),S)

def row(j):return (j,*A['levels'][j:j+2],from_wkb(str(A['section_wkb'][j])))

def test_latest_run_rejected_radial_preparation_before_both_motion_failures():
    assert D['decline']['data']['reason']=='radial path coverage leaves a printable gap'
    assert D['main']['code']=='SEGMENT_TIME_LIMIT' and D['main']['context']['contour']==819
    assert D['main']['previous_event']['data']['pair']==['nozzle','printed_material']
    assert D['isolated']['code']=='MOTION_REUSE_DECLINED' and D['isolated']['context']['contour']==547
    failed=np.load(FIX/'recorded_annular_v144_failures.npz')
    for label in ('main','isolated'):
        p=transform_points(T,failed[label+'_points']);n=failed[label+'_normals']@T[:3,:3].T
        assert np.isfinite(p).all() and len(p)==len(n)>1
        # The actual old fallback contours have no radial axis certificate.
        assert np.max(abs(n@np.array([0.,0.,1.])))>1e-5


def test_exact_frame_reconstruction_no_longer_rejects_layer_five():
    events=[];audit=NS(checkpoint=lambda:None,emit=lambda stage,*a,**k:events.append((stage,k.get('data',{}))))
    paths=list(radial_paths(chart(),[row(5)],S,audit))
    assert any(stage=='annular_vector_gap_repaired' and data['paths']>0 for stage,data in events)
    assert paths and all(p.annular_axis is not None for p,m in paths)
    assert any(p.widths is not None and np.min(p.widths)>=S.line_width*S.gap_min_width_ratio-1e-9 for p,m in paths)


def test_all_sixteen_latest_reconstructed_radial_layers():
    c=chart();paths=list(radial_paths(c,[row(j) for j in range(16)],S,AUDIT))
    assert sorted({p.layer for p,m in paths})==list(range(16))
    for p,m in paths:
        assert p.annular_axis is not None
        assert normal_orbit(m.normals,S.orientation_tolerance,axis_hint=p.annular_axis) is not None
        assert np.all(np.linalg.norm(np.diff(m.points,axis=0),axis=1)>1e-8)


@pytest.mark.parametrize('j',[5,6,8,13,14,15])
def test_actual_tooth_islands_complete_in_circumferential_order(j):
    c=chart();_,lo,hi,g=row(j);factor=(lo+hi)/2/c.frame.radius;period=c.period*factor
    parts=sorted(polygons(scale(g,xfact=factor,yfact=1.,origin=(0.,0.))),key=lambda p:p.bounds[0]);assert len(parts)>1
    paths=list(radial_paths(c,[row(j)],S,AUDIT));ids=[]
    for p,m in paths:
        pt=Point(p.points[0,0]%period,p.points[0,1]);i=min(range(len(parts)),key=lambda k:parts[k].distance(pt));assert parts[i].distance(pt)<1e-6
        ids.append(i)
    assert ids==sorted(ids)
    assert len(set(ids))>=2


def test_actual_radial_wall_uses_spindle_and_keeps_upright_across_all_segments():
    c=chart();paths=list(radial_paths(c,[row(0)],S,AUDIT));axis=T[:3,:3]@c.frame.linear[2]
    p,m=max(paths,key=lambda pair:np.ptp(normal_orbit(pair[1].normals,S.orientation_tolerance,axis_hint=pair[0].annular_axis)[1]))
    points=transform_points(T,m.points);normals=m.normals@T[:3,:3].T
    assert np.rad2deg(np.ptp(normal_orbit(normals,S.orientation_tolerance,axis_hint=axis)[1]))>130
    k=Kinematics(Machine.model_validate(OLD['machine']));world=CollisionWorld(k,S,AUDIT)
    start,spindle,delta=next(spindle_seeds(k,points,normals,k.home,S,AUDIT,axis_hint=axis))
    assert spindle==5
    plan=NS(q=start.pose.q.copy(),current_point=points[0],_target_start_normal=normals[0],kinematics=k,settings=S,_annular_spindle_axis=spindle)
    def direct(c,target):
        u=np.linspace(0,1,7);x,up=k.part_poses(plan.q+u[:,None]*(c.pose.q-plan.q));L=np.linalg.norm(target-plan.current_point)
        return np.linalg.norm(x-(plan.current_point+u[:,None]*(target-plan.current_point)),axis=1).max()<=scaled_position_tolerance(S,L)+1e-10 and .95<=np.linalg.norm(np.diff(x,axis=0),axis=1).sum()/L<=1.05
    plan._candidate_direct_interpolation_ok=direct;turns=0
    for j in range(1,len(points)):
        t=unit(points[j]-points[j-1]);end=next(local_bed_turn_candidates(plan,points[j],normals[j],t,rotary=False),None)
        if end is None:end=endpoint(k,points[j],normals[j],t,plan.q,plan.q,S,strict=False,local_normal=True)
        else:turns+=1
        assert end is not None and direct(end,points[j]);changed=np.flatnonzero(k.rotary&(abs(end.pose.q-plan.q)>1e-7));assert set(changed)<={spindle}
        for u in (0.,.5,1.):np.testing.assert_allclose(k.forward(plan.q+u*(end.pose.q-plan.q)).up,[0,0,1],atol=1e-8)
        assert world.sweep(plan.q,end.pose.q,np.array([points[j-1],points[j]])).clear
        plan.q=end.pose.q;plan.current_point=points[j];plan._target_start_normal=normals[j]
    assert turns>200
    # Test the following short tooth stroke without a fresh arm/bed tilt.
    following=next((pair for pair in paths if pair[0] is not p and len(pair[0].points)>2),None);assert following
    p2,m2=following;pts=transform_points(T,m2.points);ns=m2.normals@T[:3,:3].T
    next_arrival,axis2,_=next(spindle_seeds(k,pts,ns,plan.q,S,AUDIT,axis_hint=axis))
    assert axis2==spindle
    assert np.all(abs((next_arrival.pose.q-plan.q)[k.rotary&(np.arange(len(plan.q))!=spindle)])<1e-7)


def test_native_latest_model_selects_annular_layout_and_prepared_archive_preserves_axis(tmp_path):
    # This deliberately fails if native production preparation silently
    # returns to directional charts. It is not a mock of the native Boolean.
    for dependency in ('manifold3d','rtree','tetgen','pyvista','meshio'):
        pytest.importorskip(dependency)
    import trimesh
    from sn_slicer.audit import Audit
    from sn_slicer.chunks import decompose
    from sn_slicer.preparation import chunk_paths,_write_chunk,read_paths
    settings=S.model_copy(update={'record_state':False,'record_replay':False,'performance_profiling':False,'parallel_slicing':False})
    with np.load(FIX/'recorded_annular_v143.npz') as meshdata:
        mesh=trimesh.Trimesh(meshdata['vertices'],meshdata['faces'],process=False)
    audit=Audit(settings,tmp_path)
    try:
        chunks=decompose(mesh,settings,audit)
        chunk=next(c for c in chunks if c.id=='chunk-002')
        np.testing.assert_allclose(chunk.to_part,T,atol=1e-5,rtol=0)
        paths=list(chunk_paths(chunk,settings,audit))
        assert paths and paths[0][0].annular_axis is not None
        radial=[(p,m) for p,m in paths if p.annular_axis is not None]
        assert len({p.layer for p,m in radial})==16
        assert len(radial)>100
        target=tmp_path/'radial.snpaths';_write_chunk(chunk,settings,audit,target,paths=paths,publish_layers=False)
        reread=list(read_paths(target));assert len(reread)==len(paths)
        for (p,m),(q,n) in zip(paths,reread):
            assert p.annular_axis==q.annular_axis
            np.testing.assert_array_equal(m.points,n.points)
    finally:audit.close()
