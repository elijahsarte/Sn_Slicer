"""Independent invariants for the seven iterative performance experiments."""
import importlib.util, os, subprocess, sys, types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sn_slicer.config import Settings,default_machine,Geometry
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld,CollisionResult
from sn_slicer.material_collision import _batch_separated,_component_projection
from sn_slicer.geometry import geometry_mesh
from sn_slicer.audit import PlanningError
from sn_slicer.support import MaterialSupport
A=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)

def ordered(p,r):
    a=np.c_[p,r];return a[np.lexsort(a.T[::-1])]

@pytest.mark.parametrize('degenerate',[False,True])
def test_large_tree_rebuild_exact_candidate_sets_with_duplicates_and_tail(degenerate):
    rng=np.random.default_rng(109);k=Kinematics(default_machine());w=CollisionWorld(k,Settings(),A)
    p=rng.uniform(-10,10,(8300,3));p[:3]=[1.,0.,0.]
    if degenerate:p[:,2]=0
    r=rng.uniform(.1,.4,len(p));r[10]=4.
    for count in [4096,8192,8300]:
        old=len(w.centers);w.centers.extend(p[old:count]);w.radii.extend(r[old:count]);w._include_material(p[old:count],r[old:count]);w._index_pending()
        for x,radius in [(np.zeros(3),1.),(p[0],0.),(p[10],2.),(np.array([3.,2.,0.]),3.)]:
            actual,rr=w._nearby(x,radius);mask=np.linalg.norm(p[:count]-x,axis=1)<=radius
            np.testing.assert_array_equal(ordered(actual,rr),ordered(p[:count][mask],r[:count][mask]))
        c=np.array([[0.,0.,0.],[1.,2.,0.],[2.,1.,0.]]);radius=np.array([.1,.8,1.])
        actual,rr=w._nearby_many(c,radius,material_padding=True)
        hits=np.any(np.linalg.norm(p[:count,None,:]-c,axis=2)<=radius+r[:count,None],axis=1)
        assert np.all(cKDTree(actual).query(p[:count][hits])[0]==0.)

@pytest.mark.parametrize('kind',['cone','cylinder','sphere','box'])
def test_bead_certificate_matches_original_seven_planes(kind):
    rng=np.random.default_rng(9109);geometry=Geometry(kind=kind,radius=2.,height=5.,size=(2.,3.,4.),offset=(.1,-.3,.5));component=SimpleNamespace(geometry=geometry);bounds=geometry_mesh(geometry).bounds
    matrix=np.eye(4);matrix[:3,:3]=Rotation.from_euler('XYZ',[25.,-37.,71.],degrees=True).as_matrix();matrix[:3,3]=[3.,-1.,4.]
    middle=matrix[:3,:3]@bounds.mean(axis=0)+matrix[:3,3];margin=.15;rotation=matrix[:3,:3]
    results=set()
    for shift in [0.,5.,30.]:
        for n in [1,16,256]:
            centers=middle+rng.normal(size=(n,3))+shift;axes=Rotation.random(n,random_state=rng).as_matrix();half=rng.uniform(.1,.4,(n,3));ids=list(range(n));mat=SimpleNamespace(geometry_arrays=lambda ids:(centers[ids],axes[ids],half[ids]))
            # Independent scalar per-bead reconstruction of the original
            # directions and its preliminary component-Z separating test.
            expected=True
            for c,a,h in zip(centers,axes,half):
                d=c-middle;d/=max(np.linalg.norm(d),1e-20);dirs=np.vstack((a.T,rotation.T,d));lo,hi=_component_projection(component,matrix,bounds,middle,dirs);local=dirs@a;extent=h[0]*abs(local[:,0])+h[1]*np.linalg.norm(local[:,:2],axis=1)+h[2]*abs(local[:,2]);projected=dirs@c
                if not np.any(np.maximum(lo-(projected+extent),(projected-extent)-hi)>margin):expected=False;break
            actual=_batch_separated(component,matrix,bounds,middle,margin,mat,ids);assert actual==expected;results.add(actual)
    assert results=={True,False}

@pytest.mark.parametrize('mode',['pair','point','callable','none'])
def test_sweep_preserves_every_fraction_and_contact(mode):
    k=Kinematics(default_machine());w=CollisionWorld(k,Settings(record_state=False),A);q=k.home.copy();end=q.copy();end[0]+=.7;end[-1]+=3.;start=np.array([1.,2.,3.]);stop=np.array([2.,5.,7.]);rows=[]
    contact={'pair':np.array([start,stop]),'point':start,'callable':lambda t:start+(stop-start)*t,'none':None}[mode]
    def observe(p,c):rows.append((p.q.copy(),None if c is None else np.asarray(c).copy()));return CollisionResult(True)
    w._check_swept_pose=observe;result=w.sweep(q,end,contact);assert result.clear and result.samples==len(rows)
    for i,(j,c) in enumerate(rows):
        t=np.linspace(0,1,len(rows))[i];np.testing.assert_array_equal(j,q+(end-q)*t)
        expected=None if mode=='none' else start if mode=='point' else start+(stop-start)*t
        if expected is None:assert c is None
        else:np.testing.assert_array_equal(c,expected)

@pytest.mark.parametrize('count',[0,1,2,9,64])
def test_seed_generation_matches_original_order_and_budget(count):
    k=Kinematics(default_machine());current=(k.minimum+k.maximum)/2+.01
    seeds=[np.clip(current,k.minimum+1e-8,k.maximum-1e-8)]
    if count>1:
        for i in np.flatnonzero(k.rotary):
            for target in (current[i]-360,current[i]+360):
                if k.minimum[i]+1e-6<target<k.maximum[i]-1e-6:
                    q=current.copy();q[i]=target;seeds.append(q)
        seeds.append(k.home.copy())
        for target in (0,-90,90,-180,180):
            for i in np.flatnonzero(k.rotary):
                if k.minimum[i]<target<k.maximum[i] and abs(target-current[i])>1:
                    q=current.copy();q[i]=target;seeds.append(q)
        rng=np.random.default_rng(307)
        while len(seeds)<count:
            q=current.copy();q[k.rotary]=rng.uniform(k.minimum[k.rotary],k.maximum[k.rotary]);seeds.append(q)
    np.testing.assert_array_equal(k.seed_states(current,count),seeds[:count])
    k.check_limits(k.minimum-1e-7);k.check_limits(k.maximum+1e-7)
    with pytest.raises(PlanningError):k.check_limits(np.nextafter(k.minimum-1e-7,-np.inf))

# Isolate the import-only sentinel. No native Boolean or spatial operation
# is simulated: only explicit fake insertion captures independent bead AABBs.
def planner_checks():
    if importlib.util.find_spec('manifold3d') is None:
        m=types.ModuleType('manifold3d')
        class Unavailable:
            def __init__(self,*a,**k):raise RuntimeError('Native geometry unavailable')
        m.Manifold=m.Mesh64=m.Mesh=Unavailable;m.Error=SimpleNamespace(NoError=0);sys.modules['manifold3d']=m
    from sn_slicer.planner import Planner
    k=Kinematics(default_machine());s=Settings();q=k.home.copy();point=np.zeros(3);p=SimpleNamespace(q=q,current_point=point,kinematics=k,settings=s,support=SimpleNamespace(spacing=.1),audit=A)
    p._motion_sample_count=lambda *args:Planner._motion_sample_count(p,*args)
    for length in [.1,15.]:
        end=q.copy();end[0]+=length;target=np.array([length,0.,0.]);count=p._motion_sample_count(end,target,q,point)
        actual=Planner._motion_trace(p,end,target);expected=k.part_poses(q+(end-q)*np.linspace(0,1,count)[:,None]);assert count==len(actual[0])
        for a,b in zip(actual,expected):np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)
    class Index:
        def __init__(self):self.boxes=[]
        def insert(self,i,b):self.boxes.append((i,b))
    for duplicate in [False,True]:
        for affine in [False,True]:
            w=CollisionWorld(k,s,A);w.record_deposits=False;mat=MaterialSupport(s,None,bead_index=Index());w.register_material_geometry(mat)
            pts=np.c_[np.arange(5)*.1,np.zeros(5),np.ones(5)];norm=np.tile([0.,0.,1.],(5,1))
            if duplicate:pts[2]=pts[1]
            Planner._deposit_trace(SimpleNamespace(world=w,support=mat),pts,norm,.2,.4,affine)
            valid=np.linalg.norm(np.diff(pts,axis=0),axis=1)>1e-8;reference=CollisionWorld(k,s,A);reference.record_deposits=False;reference.deposit_many(pts[:-1][valid],pts[1:][valid],height=.2,width=.4)
            np.testing.assert_array_equal(w.centers,reference.centers);np.testing.assert_array_equal(w.radii,reference.radii)
            assert len(mat.beads)==(1 if affine and not duplicate else valid.sum()) and w.has_material_geometry()
    print('MOTION_AND_DEPOSITION_WITNESSES_OK')

def test_motion_trace_and_deposition_commit_without_native_boolean():
    env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[1])};p=subprocess.run([sys.executable,str(Path(__file__).resolve())],capture_output=True,text=True,env=env,timeout=30);assert p.returncode==0,p.stdout+p.stderr;assert 'MOTION_AND_DEPOSITION_WITNESSES_OK' in p.stdout
if __name__=='__main__':planner_checks()
