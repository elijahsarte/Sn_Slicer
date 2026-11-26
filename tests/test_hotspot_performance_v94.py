"""Equivalence and work-elimination tests for general-purpose hot paths."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from sn_slicer.audit import Audit, Cancelled, json_value
from sn_slicer.collision import CollisionWorld, box_overlap, signed_shape_distance
from sn_slicer.config import Geometry, Settings, default_machine
from sn_slicer.export import JOB_COLUMNS, JOB_SYMBOL_COLUMNS, export_program, gcode, job_dict
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import unit
from sn_slicer.proximity import surface_contacts
from sn_slicer.snapshot import StateLog, StateReader, pack_array, unpack_array


def old_unit(v):
    v=np.asarray(v,dtype=float)
    scale=np.max(np.abs(v),axis=-1,keepdims=True)
    scaled=v/scale
    return scaled/np.linalg.norm(scaled,axis=-1,keepdims=True)


@pytest.mark.parametrize('scale',[1.,1e-308,1e308,5e-324,1e-150,1e150])
def test_unit_extreme_vectors_are_equivalent(scale):
    vectors=np.random.default_rng(17).uniform(-1,1,(100,3))*scale
    vectors=vectors[np.any(vectors!=0,axis=1)]
    for v in vectors:
        np.testing.assert_array_equal(unit(v),old_unit(v))
    np.testing.assert_array_equal(unit(vectors),old_unit(vectors))


@pytest.mark.parametrize('v',[[0,0,0],[1,float('nan'),0],[1,0,float('inf')],[],1,[[1,0,0],[0,0,0]]])
def test_unit_rejects_invalid_inputs(v):
    with pytest.raises(ValueError):unit(v)


def old_sat(a_center,a_axes,a_half,b_center,b_axes,b_half,margin=0):
    r=a_axes.T@b_axes;ar=np.abs(r)+1e-10;t=a_axes.T@(b_center-a_center);ah,bh=a_half+margin,b_half+margin
    if np.any(np.abs(t)>ah+ar@bh) or np.any(np.abs(t@r)>bh+ah@ar):return False
    for i in range(3):
        for j in range(3):
            ra=ah[(i+1)%3]*ar[(i+2)%3,j]+ah[(i+2)%3]*ar[(i+1)%3,j]
            rb=bh[(j+1)%3]*ar[i,(j+2)%3]+bh[(j+2)%3]*ar[i,(j+1)%3]
            value=abs(t[(i+2)%3]*r[(i+1)%3,j]-t[(i+1)%3]*r[(i+2)%3,j])
            if value>ra+rb:return False
    return True


@pytest.mark.parametrize('dtype',[np.float64,np.float32])
def test_sat_preserves_all_fifteen_axes(dtype):
    rng=np.random.default_rng(809)
    a=Rotation.random(400,random_state=rng).as_matrix().astype(dtype)
    b=Rotation.random(400,random_state=rng).as_matrix().astype(dtype)
    for i in range(len(a)):
        args=(rng.normal(size=3).astype(dtype),a[i],rng.uniform(.01,5,3).astype(dtype),rng.normal(size=3).astype(dtype)*3,b[i],rng.uniform(.01,5,3).astype(dtype),.05)
        assert box_overlap(*args)==old_sat(*args)
    for d in (2.,np.nextafter(2.,0.),np.nextafter(2.,3.),2.00000001):
        args=(np.zeros(3),np.eye(3),np.ones(3),np.array([d,0,0]),np.eye(3),np.ones(3))
        assert box_overlap(*args)==old_sat(*args)


class AABBAdapter:
    """Independent exact broad phase when the optional native R-tree is absent."""
    def __init__(self, triangles):
        self.triangles=triangles;self.faces=np.arange(len(triangles));self.triangles_tree=self
        self.bounds=np.array([triangles.min(axis=(0,1)),triangles.max(axis=(0,1))])
        self.low=triangles.min(axis=1);self.high=triangles.max(axis=1)
    def intersection(self, box):
        return iter(np.flatnonzero(((self.low<=box[3:])&(self.high>=box[:3])).all(axis=1)))


@pytest.mark.parametrize('subdivisions',[0,1,2,3])
@pytest.mark.parametrize('inclusive',[False,True])
def test_batched_contacts_match_exhaustive_distance(subdivisions,inclusive):
    rng=np.random.default_rng(91)
    triangles=trimesh.creation.icosphere(subdivisions=subdivisions).triangles
    mesh=AABBAdapter(triangles)
    points=np.vstack((rng.uniform(-1.2,1.2,(200,3)),triangles[:90].mean(axis=1),triangles[:90,0]))
    for tolerance in (0.,.01,.2):
        expected=[]
        for p in points:
            nearest=trimesh.triangles.closest_point(triangles,np.broadcast_to(p,(len(triangles),3)))
            d=nearest-p;d2=np.einsum('ij,ij->i',d,d)
            # Use the same AABB eligibility as the original predicate at zero
            # tolerance (trimesh's closest-point routine has roundoff near faces).
            box=((mesh.low<=p+tolerance)&(mesh.high>=p-tolerance)).all(axis=1)
            expected.append(np.any(box & ((d2<=tolerance*tolerance) if inclusive else (d2<tolerance*tolerance))))
        np.testing.assert_array_equal(surface_contacts(mesh,points,tolerance,inclusive=inclusive),expected)


def test_contact_batches_remain_cancellable():
    mesh=AABBAdapter(trimesh.creation.icosphere(subdivisions=2).triangles)
    calls=[]
    def stop():
        calls.append(1)
        if len(calls)==4:raise Cancelled()
    with pytest.raises(Cancelled):surface_contacts(mesh,np.zeros((100,3)),2.,checkpoint=stop)


def test_fused_log_pack_preserves_legacy_dictionary_encoding(tmp_path):
    writer=StateLog(tmp_path/'exact.snlog')
    arr=np.arange(2048,dtype=np.float64).reshape(1024,2);arr[0,0]=-0.
    payload={'tuple':(np.int64(5),np.float64(.1234567890123),Path('foo')), 'array':arr,
             'small':np.array([1.,-0.,2.]),'nonfinite':np.array([np.nan,np.inf,-np.inf]),
             'nested':[{1:'overwritten','1':'kept','ok':True},None,b'bytes'],
             'strings':['repeat','repeat','other']}
    try:
        legacy=writer.codec.pack(writer.encode(payload))
        fast=writer.pack(payload,compress=False)
        assert legacy==fast
        writer.set_state('payload',payload)
        writer.flush()
        expected_hash=hashlib.sha256(arr.dtype.str.encode()+str(arr.shape).encode()+arr.tobytes()).hexdigest()
        assert writer.db.execute('SELECT hash FROM blobs').fetchall()==[(expected_hash,)]
    finally:writer.close()
    reader=StateReader(tmp_path/'exact.snlog')
    try:
        restored=reader.state('payload');np.testing.assert_array_equal(restored['array'],arr)
        assert np.signbit(restored['array'][0,0]) and np.signbit(restored['small'][1])
        assert restored['nonfinite']==['nan','inf','-inf'] and restored['nested'][0]['1']=='kept'
    finally:reader.close()


@pytest.mark.parametrize('dtype',[np.float64,np.int32,np.uint8])
@pytest.mark.parametrize('kind',['sequential','random','constant'])
def test_adaptive_live_array_compression_is_lossless(dtype,kind):
    rng=np.random.default_rng(42)
    if kind=='sequential':a=np.arange(300000,dtype=dtype)
    elif kind=='random':a=(rng.normal(size=300000)*100).astype(dtype)
    else:a=np.ones(300000,dtype=dtype)
    a=a.reshape(100000,3)[::-1]
    restored=unpack_array(pack_array(a))
    assert a.dtype==restored.dtype and a.shape==restored.shape and a.tobytes()==restored.tobytes()


def test_collision_empty_and_remote_paths_do_not_query_geometry(tmp_path,monkeypatch):
    machine=default_machine()
    # Only the tool participates, so there is no pair to test in an empty world.
    for component in machine.components:
        if component.name!=machine.tool:component.collision=False
    tool=next(c for c in machine.components if c.name==machine.tool)
    tool.geometry=Geometry(kind='cone',radius=2.,height=4.,offset=(0.,0.,4.))
    machine.tcp=(0.,0.,0.);machine.tool_up=(0.,0.,1.)
    settings=Settings(record_state=False,visual_enabled=False,record_replay=False)
    audit=Audit(settings,tmp_path)
    try:
        kin=Kinematics(machine);world=CollisionWorld(kin,settings,audit);pose=kin.forward(kin.home)
        def fail(*a,**k):pytest.fail('unnecessary shape lookup')
        monkeypatch.setattr(world,'_shape_nearby',fail)
        assert world.check_pose(pose).clear
        assert world.axisymmetric_tool_material_clear([0.,0.,0.],[0.,0.,1.]) is True
        points=np.array([[1000.,1000.,1000.]]);radii=np.array([.5]);world.centers.extend(points);world.radii.extend(radii);world._include_material(points,radii)
        assert world.axisymmetric_tool_material_clear([0.,0.,0.],[0.,0.,1.]) is True
    finally:audit.close()


@pytest.mark.parametrize('kind',['cone','cylinder','sphere'])
def test_axial_remote_screen_keeps_near_material(tmp_path,kind):
    machine=default_machine()
    tool=next(c for c in machine.components if c.name==machine.tool)
    tool.geometry=Geometry(kind=kind,radius=2.,height=4.,offset=(0.,0.,4. if kind=='cone' else 2.))
    machine.tcp=(0.,0.,0.);machine.tool_up=(0.,0.,1.)
    settings=Settings(record_state=False,visual_enabled=False,record_replay=False);audit=Audit(settings,tmp_path)
    try:
        world=CollisionWorld(Kinematics(machine),settings,audit)
        points=np.array([[0.,0.,2.],[500.,500.,500.]]);radii=np.array([.5,.5]);world.centers.extend(points);world.radii.extend(radii);world._include_material(points,radii)
        assert world.axisymmetric_tool_material_clear([0.,0.,0.],[0.,0.,1.]) is False
        assert world.axisymmetric_tool_material_clear([-100.,-100.,-100.],[0.,1.,0.]) is True
    finally:audit.close()


def test_cylinder_distance_matches_original_formula():
    rng=np.random.default_rng(18);points=rng.normal(size=(10000,3))*4
    g=Geometry(kind='cylinder',radius=2.,height=5.,offset=(.5,-1.,2.))
    p=points-np.asarray(g.offset);q=np.column_stack((np.linalg.norm(p[:,:2],axis=1)-g.radius,abs(p[:,2])-g.height/2))
    expected=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)
    np.testing.assert_array_equal(signed_shape_distance(points,g,None),expected)


def test_export_row_symbols_and_gcode_preserve_exact_output(tmp_path):
    machine=default_machine();settings=Settings()
    instructions=[SimpleNamespace(kind='extrude' if i%2 else 'travel',joints=[a.home for a in machine.axes],point=[1.,2.,3.],normal=[0.,0.,1.],seconds=.8,extrusion=.1,chunk='c',layer=i//5,mode='conventional',role='wall',bead_height=.4) for i in range(11)]
    plan=SimpleNamespace(instructions=instructions,machine=machine.model_dump(),settings=settings.model_dump(),source='source',source_sha256='digest',complete=True,preview=False,stats={'deposition_support':{'checked':True}})
    result=job_dict(plan);symbols=[];indices={};rows=[]
    for i in instructions:
        row=[getattr(i,key) for key in JOB_COLUMNS]
        for col in JOB_SYMBOL_COLUMNS:
            val=row[col]
            if val not in indices:indices[val]=len(symbols);symbols.append(val)
            row[col]=indices[val]
        rows.append(row)
    assert result['symbols']==symbols and result['instructions']==rows
    path=tmp_path/'test.snjob';export_program(plan,path)
    assert json.loads(path.read_text())==json.loads(json.dumps(result))
    if all(a.letter for a in machine.axes):
        output=gcode(plan,machine)
        expected='G1 '+' '.join(f'{a.letter}{v:.6f}' for a,v in zip(machine.axes,instructions[0].joints))+' E0.100000 F75.000000'
        assert [l for l in output.splitlines() if l.startswith('G1 ')]==[expected]*len(instructions)
