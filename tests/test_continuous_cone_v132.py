"""Analytic cone and physically bounded intentional outlet contact."""
import numpy as np
import pytest
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from sn_slicer.collision import CollisionWorld,cone_distance,cone_contact_cut,_shape_collisions
from sn_slicer.config import Geometry,Settings,default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.material_collision import _continuous_cone_projection
from sn_slicer.support import MaterialSupport
from sn_slicer.math3d import transform_points

@pytest.mark.parametrize('cut',[0.,.6,7.1])
def test_exact_cone_distance_matches_independent_planar_segments(cut):
    g=Geometry(kind='cone',radius=3.,height=12.,offset=(.4,-.7,5.))
    rng=np.random.default_rng(132);p=rng.uniform(-15.,15.,(4096,3))
    local=p-np.asarray(g.offset);z=local[:,2]+12.;rho=np.linalg.norm(local[:,:2],axis=1)
    q=np.c_[rho,z];r0=cut/4
    edges=[((0.,cut),(r0,cut)),((r0,cut),(3.,12.)),((3.,12.),(0.,12.))]
    distances=[]
    for a,b in edges:
        a,b=np.asarray(a),np.asarray(b);v=b-a
        t=np.clip((q-a)@v/(v@v),0,1) if v@v else np.zeros(len(q))
        distances.append(np.linalg.norm(q-a-t[:,None]*v,axis=1))
    expected=np.min(distances,axis=0);inside=(z>=cut)&(z<=12)&(rho<=z/4);expected[inside]*=-1
    np.testing.assert_allclose(cone_distance(p,g,tip_cut=cut),expected,atol=3e-14)
    angles=rng.uniform(-180,180,len(p));rotated=p.copy();rotated[:,:2]=Rotation.from_euler('z',angles[:,None],degrees=True).apply(np.c_[local[:,:2],np.zeros(len(p))])[:,:2]+g.offset[:2]
    np.testing.assert_allclose(cone_distance(rotated,g,tip_cut=cut),expected,atol=3e-14)


def test_exact_cone_removes_staircase_false_positive_without_reducing_clearance():
    g=Geometry(kind='cone',radius=3.,height=12.,offset=(0,0,12))
    # At z=.01 the first old cylinder extended radially .125 mm; the
    # actual cone radius is .0025 mm. Sphere is clear of the actual slope.
    point=np.array([[.25,0,.01]])
    assert cone_distance(point,g)[0]>.20
    assert .25-.125<.20
    assert not _shape_collisions(point,g,None,.20)[0]
    assert _shape_collisions(np.array([[.10,0,.01]]),g,None,.20)[0]

@pytest.mark.parametrize('cut',[0.,.6,7.1])
def test_projection_matches_dense_continuous_surface(cut):
    rng=np.random.default_rng(1322);dirs=rng.normal(size=(45,3));phase=np.linspace(0,2*np.pi,65537)
    r0=3*cut/12;points=np.vstack((np.c_[r0*np.cos(phase),r0*np.sin(phase),np.full(len(phase),cut-12.)],np.c_[3*np.cos(phase),3*np.sin(phase),np.zeros(len(phase))]))
    lo,hi=_continuous_cone_projection(dirs,0.,3.,12.,cut)
    reference=points@dirs.T
    assert np.all(lo<=reference.min(axis=0)+1e-12) and np.all(hi>=reference.max(axis=0)-1e-12)
    np.testing.assert_allclose(lo,reference.min(axis=0),atol=3e-8)
    np.testing.assert_allclose(hi,reference.max(axis=0),atol=3e-8)

class Index:
    def __init__(self):self.boxes=[]
    def insert(self,i,b):assert i==len(self.boxes);self.boxes.append(b)
    def intersection(self,b):
        b=np.asarray(b);return (i for i,a in enumerate(self.boxes) if np.all(np.asarray(a[:3])<=b[3:]) and np.all(np.asarray(a[3:])>=b[:3]))


def world_at(angle=0.,strict=True):
    settings=Settings(strict_cone_tip_clearance=strict,record_state=False,record_replay=False)
    k=Kinematics(default_machine());w=CollisionWorld(k,settings,SimpleNamespace(checkpoint=lambda:None));q=k.home.copy();q[2]=40.;q[5]=angle
    pose=k.forward(q);matrix=np.linalg.inv(pose.frames[k.machine.bed])@pose.frames[k.machine.tool]
    return w,pose,matrix


def sphere(w,matrix,local,r):
    p=transform_points(matrix,local);w.centers.append(p);w.radii.append(r);w._include_material(p[None,:],np.array([r]));return p

@pytest.mark.parametrize('angle',[0.,42.5,179.])
def test_tip_contact_does_not_waive_body_overlap(angle):
    w,p,m=world_at(angle);contact=transform_points(m,[0,0,0]);g=w.kinematics.components[w.machine.tool].geometry
    assert cone_contact_cut(w.machine,g,[0,0,0])==pytest.approx(.6)
    assert cone_contact_cut(w.machine,g,[0,0,1.])==0.
    # Exact tangent below the tip, no penetration. Small positive gap to
    # avoid irrelevant floating roundoff from arbitrary bed orientation.
    sphere(w,m,[0,0,-.10001],.1)
    assert w.check_pose(p,contact).clear
    assert not w.check_pose(p).clear
    # Center qualifies under old contact rule, but sphere extends into cone.
    sphere(w,m,[.18,0,.5],.2)
    assert not w.check_pose(p,contact).clear
    w.settings.strict_cone_tip_clearance=False
    assert w.check_pose(p,contact).clear


def test_strict_real_bead_nonpenetration_and_proxy_independence():
    w,p,m=world_at();contact=transform_points(m,[0,0,0]);support=MaterialSupport(w.settings,None,bead_index=Index())
    support.add(np.array([-.1,0,40.]),np.array([.1,0,40.]),[0,0,1],.4,.45)
    # Proxy intersects apex but the real bead touches without penetration.
    sphere(w,m,[0,0,0],.301);w.register_material_geometry(support)
    assert w.check_pose(p,contact).clear
    assert not w.check_pose(p).clear
    # This additional oriented bead penetrates cone, although its proxy is
    # remote. Strict mode must query actual geometry independently.
    support.add(np.array([-.2,0,40.3]),np.array([.2,0,40.3]),[0,0,1],.15,.45)
    sphere(w,m,[20,20,20],.01);w.register_material_geometry(support)
    assert not w.check_pose(p,contact).clear


def test_unidentified_apex_has_no_strict_contact_exemption():
    w,p,m=world_at();g=w.kinematics.components[w.machine.tool].geometry
    w.machine.tcp=(0,0,.1)
    assert cone_contact_cut(w.machine,g,[0,0,.1])==0.
