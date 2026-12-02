"""Equivalence and boundary gates for multisystem performance changes."""
import numpy as np
import pytest
from types import SimpleNamespace
from sn_slicer.config import default_machine,Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld,_shape_collisions,signed_shape_distance
from sn_slicer.support import MaterialSupport
from sn_slicer.snapshot import StateLog,StateReader
A=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)

def test_sparse_cone_predicate_matches_full_staircase_at_thresholds():
    k=Kinematics(default_machine());w=CollisionWorld(k,Settings(),A);g=k.components[k.machine.tool].geometry
    # Exercise both sparse and dense masks, all staircase intervals, exact
    # equality, and next-representable floats on either side of a threshold.
    assert g.kind=='cone';bounds=w.bounds[k.machine.tool];rng=np.random.default_rng(126)
    pts=rng.uniform(-1.,1.,(2048,3))*np.array([g.radius*3,g.radius*3,g.height*2])+g.offset
    for th in (np.full(len(pts),.001),np.full(len(pts),100.),rng.uniform(.01,2.,len(pts))):
        np.testing.assert_array_equal(_shape_collisions(pts,g,bounds,th),signed_shape_distance(pts,g,bounds)<th)
    distances=signed_shape_distance(pts,g,bounds)
    for th in (distances,np.nextafter(distances,np.inf),np.nextafter(distances,-np.inf)):
        mask=distances>0;np.testing.assert_array_equal(_shape_collisions(pts[mask],g,bounds,th[mask]),distances[mask]<th[mask])

def test_random_seed_batch_preserves_every_original_seed():
    k=Kinematics(default_machine());cur=(k.minimum+k.maximum)/2+.01
    for n in (1,5,12,32,100):
        old=[np.clip(cur,k.minimum+1e-8,k.maximum-1e-8)];indices=np.flatnonzero(k.rotary)
        for i in indices:
            for target in (cur[i]-360,cur[i]+360):
                if k.minimum[i]+1e-6<target<k.maximum[i]-1e-6:
                    q=cur.copy();q[i]=target;old.append(q)
        old.append(k.home.copy())
        for target in (0,-90,90,-180,180):
            for i in indices:
                if k.minimum[i]<target<k.maximum[i] and abs(target-cur[i])>1:
                    q=cur.copy();q[i]=target;old.append(q)
        rng=np.random.default_rng(307)
        while len(old)<n:
            q=cur.copy();q[k.rotary]=rng.uniform(k.minimum[k.rotary],k.maximum[k.rotary]);old.append(q)
        np.testing.assert_array_equal(k.seed_states(cur,n),old[:n])

def test_bead_geometry_cache_order_duplicates_and_frozen_prefix():
    class Index:
        def insert(self,*args):pass
    m=MaterialSupport(Settings(),None,bead_index=Index())
    for i in range(70):m.add(np.array([i*.2,0.,1.]),np.array([i*.2+.1,.1,1.]),np.array([0.,0.,1.]),.2)
    view=m.frozen();ids=[69,1,0,69];a=view.geometry_arrays(ids)
    for part,b in enumerate(a):np.testing.assert_array_equal(b,[m.beads[i][part] for i in ids])
    for i in range(70,140):m.add(np.array([i*.2,0.,1.]),np.array([i*.2+.1,.1,1.]),np.array([0.,0.,1.]),.2)
    for x,y in zip(a,view.geometry_arrays(ids)):np.testing.assert_array_equal(x,y)
    with pytest.raises(ValueError):view.geometry_arrays([70])
    for part,b in enumerate(m.geometry_arrays([139,0,70])):np.testing.assert_array_equal(b,[m.beads[i][part] for i in (139,0,70)])

def test_lossless_numeric_lists_with_nonfinite_and_types(tmp_path):
    w=StateLog(tmp_path/'test.snlog');body={'ints':[1,0,-2,10**12], 'float':[0.,-0.,1.5], 'mixed':[True,1,1.,'1'], 'nonfinite':[float('nan'),float('inf'),-float('inf')], 'nested':[[0.,-0.],(1,2)]}
    e={'schema':1,'run_id':'test','sequence':1,'elapsed':0.,'utc':'2026-11-26T00:00:00.123456+00:00','stage':'test','level':'DEBUG','message':'test','context':{},'data':body};w.append(e);w.close();r=StateReader(w.path)
    try:
        x=r.event(1);assert x['utc']==e['utc'];d=x['data'];assert d['ints']==body['ints'];assert type(d['mixed'][0]) is bool and type(d['mixed'][1]) is int and type(d['mixed'][2]) is float;assert np.signbit(d['float'][1]);assert d['nonfinite']==['nan','inf','-inf'];assert r.db.execute('pragma integrity_check').fetchone()==('ok',)
    finally:r.close()


def test_axiswise_box_filter_preserves_every_boundary():
    from sn_slicer.collision import _within_bounds
    rng=np.random.default_rng(127);p=rng.uniform(-3,3,(100,3));bounds=np.array([[-1.,-1.5,-2.],[1.,1.5,2.]]);r=rng.uniform(0,.5,len(p));p[0]=bounds[0]-r[0];p[1]=bounds[1]+r[1];p[2]=np.nextafter(bounds[1]+r[2],np.inf)
    np.testing.assert_array_equal(_within_bounds(p,bounds,r),np.all((p>=bounds[0]-r[:,None])&(p<=bounds[1]+r[:,None]),axis=1))


def test_trace_valid_edge_kernel_preserves_samples_and_material_events():
    from sn_slicer.math3d import PATH_POSITION_EPSILON
    rows=[];audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None,record_material=lambda index,data:rows.append((index,data)))
    k=Kinematics(default_machine());s=Settings();p=np.array([[0.,0.,0.],[PATH_POSITION_EPSILON,0.,0.],[.1,0.,0.],[.5,.3,0.],[.5,.3,0.]])
    edges=np.diff(p,axis=0);lengths=np.linalg.norm(edges,axis=1);valid=lengths>PATH_POSITION_EPSILON
    w=CollisionWorld(k,s,audit);w.deposit_many(p[:-1][valid],p[1:][valid],height=.3,width=.5);first=rows.pop()
    x=CollisionWorld(k,s,audit);x._deposit_valid_edges(p[:-1][valid],edges[valid],lengths[valid],height=.3,width=.5);second=rows.pop()
    assert first[0]==second[0] and x._deposit_index==w._deposit_index
    for key in ('centers','radii','starts','ends'):np.testing.assert_array_equal(first[1][key],second[1][key])
    np.testing.assert_array_equal(w.centers,x.centers);np.testing.assert_array_equal(w.radii,x.radii);np.testing.assert_array_equal(w.material_bounds,x.material_bounds)
