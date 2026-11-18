"""Focused regression coverage for current arbitrary-axis, replay, CAD and log changes."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.snapshot import StateLog, StateReader, pack_array, unpack_array


def test_lossless_blocked_log_with_sequential_and_random_event_reads(tmp_path):
    path = tmp_path / 'trace.snlog'
    recorder = StateLog(path)
    for i in range(600):
        recorder.append({'sequence': i+1, 'elapsed': float(i)/11, 'utc': None,
                         'stage': 'ik_iteration', 'level': 'DEBUG',
                         'message': 'Inverse kinematics residual', 'run_id': 'run-x',
                         'context': {'chunk': 'root', 'point': i // 15},
                         'math': {'q': [float(i)/7, .2], 'residual': [float(i % 3)/6, 0]}})
    recorder.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()[0] == '4'
        assert db.execute('SELECT COUNT(*) FROM event_records').fetchone()[0] == 600
        assert db.execute('SELECT COUNT(*) FROM event_record_blocks').fetchone()[0] == 3
    reader=StateReader(path)
    try:
        for i in (1, 256, 257, 512, 513, 600, 30, 300):
            event = reader.event(i)
            assert event['sequence']==i and event['context']['point']==(i-1)//15
            assert event['math']['q'][0] == pytest.approx((i-1)/7)
    finally:reader.close()


def test_array_compression_roundtrip_for_numeric_dtypes():
    for dtype in ('<f8','<i4','>i2'):
        array=(np.arange(16000).reshape(4000,4)%19).astype(dtype)
        actual=unpack_array(pack_array(array))
        np.testing.assert_array_equal(actual,array)
        assert actual.dtype==array.dtype


def test_exact_step_section_uses_curves_not_triangulated_mesh(tmp_path):
    pytest.importorskip('OCP')
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    from OCP.IFSelect import IFSelect_RetDone
    from sn_slicer.geometry import read_mesh, load_document, section
    from sn_slicer.chunks import decompose
    from sn_slicer.config import Settings
    source=tmp_path/'cylinder.step'
    writer=STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), STEPControl_AsIs)
    assert writer.Write(str(source))==IFSelect_RetDone
    document=load_document(source, center=False)
    exact=section(document.mesh,5.0)
    assert exact.area == pytest.approx(np.pi*25,rel=.012)
    assert document.mesh.metadata['native_section']['path']==str(source)
    # An unchanged whole chunk must keep native STEP provenance through the
    # split() call; a Boolean-modified child must not inherit it blindly.
    class Audit:
        def checkpoint(self): pass
        def emit(self,*a,**k): pass
    settings=Settings.model_validate({'chunking': False})
    chunks=decompose(document.mesh,settings,Audit())
    assert len(chunks)==1
    assert chunks[0].mesh.metadata['native_section']['path']==str(source)


def test_old_native_source_gracefully_degrades_to_tessellation(tmp_path):
    # A cached replay without embedded CAD geometry must remain openable even
    # when the original STEP pathname has disappeared.
    import trimesh
    from sn_slicer.geometry import section
    mesh=trimesh.creation.box((2,2,2))
    mesh.metadata['native_section']={'path':str(tmp_path/'gone.step'),
                                     'translation':[0,0,0],'scale':1,
                                     'bounds':mesh.bounds.tolist()}
    assert section(mesh,0.0).area==pytest.approx(4.0)


def test_instruction_restart_uses_latest_real_boundary_without_rounding_selection(tmp_path):
    from types import SimpleNamespace
    from sn_slicer.recovery import SavedSlice
    commands=[SimpleNamespace(kind='extrude',bead_height=None) for _ in range(10)]
    checkpoints=[{'instructions':5,'schedule_count':1,'beads':[[i,.4,.45] for i in range(5)]}]
    sample=SavedSlice(tmp_path/'original.snreplay',None,None,None,commands,checkpoints,{},
                      selection_history=[{'chunk':'core','start_instruction':0},
                                         {'chunk':'branch','start_instruction':5}])
    choice=sample.at(7)
    assert len(choice.instructions)==5
    assert len(choice.verification_prefix)==7
    assert choice.requested_instruction_count==7
    assert choice.checkpoint is checkpoints[0]
    assert len(choice.selection_history)==1
    at_boundary=sample.at(5)
    assert len(at_boundary.instructions)==5 and at_boundary.verification_prefix is None
    assert len(sample.at(3).instructions)==0
    assert len(sample.at(3).verification_prefix)==3


def test_parent_layers_can_release_supported_child_before_core_completes():
    from types import SimpleNamespace
    from sn_slicer.layer_schedule import SiblingScheduler
    settings=SimpleNamespace(interleave_siblings=True,schedule_version=2,
        parallel_slicing=True,schedule_lookahead_layers=1,
        schedule_choice_seconds=.5, layer_height=.4)
    class Audit:
        def emit(self,*args,**kwargs): pass
    class World:
        material_bounds=None
    class Support:
        def contacts(self,points,normals,thickness,anchors=False):
            return np.ones(len(points),dtype=bool)
    planner=SimpleNamespace(settings=settings,world=World(),support=Support(),
                            audit=Audit(),plan=SimpleNamespace(instructions=[]))
    base=SimpleNamespace(id='base',parent=None,after=(),support_points=np.empty((0,3)),
                         to_part=np.eye(4))
    child=SimpleNamespace(id='child',parent='base',after=(),
                          support_points=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],dtype=float),
                          to_part=np.eye(4))
    def source(chunk):
        for layer in range(3):
            path=SimpleNamespace(layer=layer)
            mapped=SimpleNamespace(points=np.array([[0.,0.,layer*.4],[1.,0.,layer*.4]]),
                                   normals=np.array([[0.,0.,1.],[0.,0.,1.]]))
            yield path,mapped
    scheduler=SiblingScheduler(planner,[base,child],source)
    scheduler.score=lambda chosen,siblings,deadline:(0,0,0,0,0,0,0,chosen.id)
    cursor=iter(scheduler)
    first=next(cursor)
    assert first.chunk.id=='base' and not first.whole
    # Material is now deposited, and its exact interface support test succeeds.
    planner.world.material_bounds=np.array([[-1,-1,-1],[2,2,1]],dtype=float)
    second=next(cursor)
    assert second.chunk.id=='child' and not second.whole
    assert 'base' not in scheduler.done
    assert 'child' in scheduler._partial_attachment_ready


def test_material_extrema_do_not_change_nearby_queries():
    from sn_slicer.collision import CollisionWorld
    world=CollisionWorld.__new__(CollisionWorld)
    rng=np.random.default_rng(7)
    original=rng.uniform(-10,10,(400,3))
    world.centers=list(original)
    world.radii=[.125]*len(original)
    world._indexed=0
    world._index_blocks={};world._block_extrema={};world.index_build_points=0
    for query in [np.array([100.,0.,0.]),np.array([0.,0.,0.]),np.array([5.,-4.,2.])]:
        near,_=world._nearby(query,2.3)
        expected=original[np.linalg.norm(original-query,axis=1)<=2.3]
        assert sorted(map(tuple,np.round(near,10)))==sorted(map(tuple,np.round(expected,10)))


def test_gcode_sidecar_contains_all_configured_axes(tmp_path):
    from types import SimpleNamespace
    from sn_slicer.config import default_machine
    from sn_slicer.export import export_gcode_sidecar
    machine=default_machine()
    command=SimpleNamespace(kind='extrude',joints=[a.home for a in machine.axes],
         point=[0.,0.,0.4],normal=[0.,0.,1.],seconds=2.,extrusion=.25,
         chunk='root',layer=0,mode='rotary',role='wall',bead_height=.4)
    plan=SimpleNamespace(machine=machine.model_dump(),settings={},source='test.stl',
          source_sha256='x',complete=True,preview=False,stats={'deposition_support':{'checked':True}},instructions=[command])
    target=tmp_path/'job.snjob'
    info=export_gcode_sidecar(plan,target)
    assert info['status']=='written'
    text=target.with_suffix('.gcode').read_text()
    assert 'G93' in text and 'F30.000000' in text
    assert all(a.letter+'0.000000' in text or a.letter+f'{a.home:.6f}' in text for a in machine.axes)
