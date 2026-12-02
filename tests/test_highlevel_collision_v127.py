"""Conservative high-level pruning, with no change to narrow-phase predicates."""
from types import SimpleNamespace
import numpy as np
import pytest
from sn_slicer.config import default_machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.math3d import transform_points,unit
from sn_slicer.normal_clearance import axial_material_obstruction
from sn_slicer.support import MaterialSupport

class Index:
    def __init__(self):self.bounds=[]
    def insert(self,i,b):assert i==len(self.bounds);self.bounds.append(np.asarray(b))
    def intersection(self,b):return (i for i,a in enumerate(self.bounds) if np.all((a[:3]<=b[3:])&(a[3:]>=b[:3])))

def world():
    k=Kinematics(default_machine());events=[]
    audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda stage,*a,**kw:events.append((stage,kw)))
    s=Settings(record_state=True,record_replay=False,collision_step_mm=.5)
    return k,CollisionWorld(k,s,audit),events

def add_sphere(w,p,r=.2):
    p=np.asarray(p,dtype=float);w.centers.append(p);w.radii.append(r);w._include_material(p[None,:],np.array([r]))

def test_continuous_affine_clear_keeps_samples_and_eliminates_pose_searches():
    k,w,events=world();q=k.home.copy();q[:3]=[60.,60.,60.];end=q.copy();end[0]+=12.
    add_sphere(w,[0.,0.,1.]);assert w._continuous_affine_clear(k.forward(q),k.forward(end),q!=end)
    reference=w._continuous_affine_clear;w._continuous_affine_clear=lambda *a:False
    first=w.sweep(q,end,travel=True);original_samples=[e[1]['math']['q'] for e in events if e[0]=='collision_sample'];events.clear();w._sweep_clear.clear()
    w._continuous_affine_clear=reference
    def forbidden(*a,**kw):raise AssertionError('proof should bypass pose collision searches')
    w.check_pose=forbidden
    second=w.sweep(q,end,travel=True);certified_samples=[e[1]['math']['q'] for e in events if e[0]=='collision_sample']
    assert first.clear and second.clear and first.samples==second.samples and any(e[0]=='continuous_affine_clear' for e in events)
    np.testing.assert_array_equal(original_samples,certified_samples)

def test_continuous_certificate_declines_crossed_material_and_rotary_axes():
    k,w,events=world();q=k.home.copy();q[:3]=[-40.,20.,40.];end=q.copy();end[0]+=80.
    midpoint=k.forward((q+end)/2);frame=np.linalg.inv(midpoint.frames[k.machine.bed])@midpoint.frames[k.machine.tool]
    add_sphere(w,transform_points(frame,w.bounds[k.machine.tool].mean(axis=0)),.4)
    assert w.check_pose(k.forward(q)).clear and w.check_pose(k.forward(end)).clear
    assert not w._continuous_affine_clear(k.forward(q),k.forward(end),q!=end)
    assert not w.sweep(q,end).clear
    end=q.copy();end[np.flatnonzero(k.rotary)[0]]+=10.
    assert not w._continuous_affine_clear(k.forward(q),k.forward(end),q!=end)

def test_material_sector_requires_nonexempt_proxy_and_real_bead_witness():
    k,w,_=world();q=k.home.copy();q[:3]=[35.,35.,40.];p=k.forward(q);bed=p.frames[k.machine.bed];point=transform_points(np.linalg.inv(bed),p.tip);n=bed[:3,:3].T@p.up
    g=k.components[k.machine.tool].geometry;R,H=g.radius,g.height;radius=R*H/(R+np.hypot(R,H));center=point+(g.offset[2]-k.machine.tcp[2]-radius)*n
    add_sphere(w,point,.1);assert axial_material_obstruction(k,w,point,n,w.settings.orientation_tolerance) is None
    add_sphere(w,center,.2);assert axial_material_obstruction(k,w,point,n,w.settings.orientation_tolerance)
    m=MaterialSupport(w.settings,None,bead_index=Index());w.register_material_geometry(m)
    assert axial_material_obstruction(k,w,point,n,w.settings.orientation_tolerance) is None
    m.add(center-np.array([.1,0,0]),center+np.array([.1,0,0]),n,.2)
    w.register_material_geometry(m)
    assert axial_material_obstruction(k,w,point,n,w.settings.orientation_tolerance)
    assert not w.check_pose(p,point).clear
    # Independent actual FK at allowed nearby positions and small normal
    # perturbations, never interpreting an unavailable IK as a collision.
    for delta in [np.zeros(3),np.array([.01,0.,0.]),np.array([0.,.01,0.])]:
        normal=unit(n+delta);tangent=unit(np.cross(normal,np.eye(3)[np.argmin(abs(normal))]));c=k.generic_ik.rotary_orientation_continuation(point,normal,tangent,q,w.settings,rotary=False)
        if c is not None:assert not w.check_pose(c.pose,point).clear
