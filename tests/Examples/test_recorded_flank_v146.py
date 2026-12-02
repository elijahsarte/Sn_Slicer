"""Successful v145 radial gear run: preserve sharp tooth corners, align inclined faces.
Physical replay uses an independent supporting prefix, not chronological state.
"""
import json, os, subprocess, sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
import trimesh
from sn_slicer.facet_smoothing import propose, flank_errors
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.math3d import unit

FIX=Path(__file__).parent/'fixtures'
D=json.loads((FIX/'recorded_flank_v146.json').read_text())
S=Settings.model_validate(D['settings'])

def recorded():
    b=np.load(FIX/'recorded_flank_v146.npz');a=np.load(FIX/D['mesh_fixture'])
    mesh=trimesh.Trimesh(a['vertices'],a['faces'],process=False)
    p=PathSegment(b['source'],int(b['layer']),'wall',float(b['height']),thickness=float(b['thickness']),annular_axis=tuple(b['axis']))
    m=MappedPath(b['points'],b['normals'],b['scales'],b['source'],b['heights'])
    return p,m,mesh,b['frame']

def test_actual_successful_run_wall_has_two_correctable_flanks_and_preserves_corners():
    assert D['complete'] and S.smoothing
    p,m,mesh,T=recorded();q,v,f=propose(p,m,mesh,T,S)
    assert len(f)==2 and min(x.original_error for x in f)>.07
    assert q.annular_axis==p.annular_axis and q.layer==p.layer
    for i in (0,-1):
        np.testing.assert_array_equal(q.points[i],p.points[i]);np.testing.assert_allclose(v.points[i],m.points[i],atol=1e-10)
    volume=lambda p,m:np.linalg.norm(np.diff(p.points,axis=0),axis=1)@((m.volume_scales[:-1]+m.volume_scales[1:])/2)
    assert volume(q,v)==pytest.approx(volume(p,m),abs=1e-9)
    assert propose(p,m,mesh,T,S.model_copy(update={'smoothing':False})) is None

@pytest.mark.parametrize('slope',[.25,.5,.8])
@pytest.mark.parametrize('sign',[-1,1])
@pytest.mark.parametrize('reverse',[False,True])
def test_triangular_prism_facet_geometry(slope,sign,reverse):
    # General triangular prismatic protrusion, positive/negative sloped flanks.
    cross=np.array([[0,-4*slope],[4,0],[0,4*slope]])
    vertices=np.vstack([np.c_[cross,np.full(3,-1.)],np.c_[cross,np.full(3,7.)]])
    faces=[[0,2,1],[3,4,5]]+[[i,(i+1)%3,(i+1)%3+3] for i in range(3)]+[[i,(i+1)%3+3,i+3] for i in range(3)]
    mesh=trimesh.Trimesh(vertices,faces,process=False);mesh.fix_normals()
    h=.4;w=S.line_width;n=np.array([1.,0.,0.]);mid=1.5
    f=unit(np.array([slope,sign,0.]));side=np.array([0.,sign,0.]);center=np.array([mid,sign*(4-mid)*slope,0.])-side*w/2
    points=np.array([center+n*h/2+[0,0,z] for z in (0.,2.,4.,6.)]);points=points[::-1].copy() if reverse else points
    p=PathSegment(points,0,'wall',0.,thickness=h,annular_axis=(0,0,1));m=MappedPath(points,np.tile(n,(4,1)),np.ones(4),points,np.ones(4))
    r=propose(p,m,mesh,np.eye(4),S);assert r is not None
    q,v,witness=r;assert len(witness)==1;flank=witness[0];np.testing.assert_allclose(flank.normal,f,atol=1e-8)
    t=unit(flank.end-flank.start);beads=[]
    for i in range(len(v.points)-1):
        a,b=v.points[i:i+2];length=np.linalg.norm(b-a)
        if np.linalg.norm(v.normals[i]-v.normals[i+1])>1e-9:continue
        up=v.normals[i];height=h*v.thickness_scales[i];width=w*h/height
        ax=np.column_stack((unit(b-a),unit(np.cross(up,unit(b-a))),up));beads.append(((a+b)/2-up*height/2,ax,np.array([length/2,width/2,height/2])))
    assert max(flank_errors(beads,witness,S.chord_tolerance))<1e-8
    assert flank_errors(beads[:1],witness,S.chord_tolerance) is None
    # Correct TCP alone is insufficient: a radial, unaligned actual bead
    # must not receive a smoothing acceptance certificate.
    wrong=[]
    for c,ax,radii in beads:
        top=c+ax[:,2]*radii[2];axis=np.column_stack((ax[:,0],unit(np.cross(n,ax[:,0])),n))
        wrong.append((top-n*radii[2],axis,radii))
    assert flank_errors(wrong,witness,S.chord_tolerance) is None
    # A rigid transform of both the part and its frame cannot change the
    # recognized source flank or the volume-conserving local proposal.
    from scipy.spatial.transform import Rotation
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('xyz',[22,41,13],degrees=True).as_matrix();T[:3,3]=[8,-4,11]
    transformed=mesh.copy();transformed.apply_transform(T)
    rot=propose(p,m,transformed,T,S);assert rot is not None
    np.testing.assert_allclose(rot[1].points,v.points,atol=1e-9)
    np.testing.assert_allclose(rot[1].normals,v.normals,atol=1e-9)
    np.testing.assert_allclose(v.points[[0,-1]],points[[0,-1]],atol=1e-10)
    inside=points-side*.7;ip=replace(p,points=inside);im=replace(m,points=inside,source_points=inside)
    assert propose(ip,im,mesh,np.eye(4),S) is None


def test_recorded_flank_real_motion_and_material_certificate(tmp_path):
    script=Path(__file__).with_name('physical_flank_v146.py');root=script.parents[2]
    env={**os.environ,'PYTHONPATH':str(root),'OPENBLAS_NUM_THREADS':'1'}
    result=subprocess.run([sys.executable,str(script),str(tmp_path)],cwd=root,env=env,capture_output=True,text=True,timeout=100)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'facet_smoothing_accepted' in result.stdout
