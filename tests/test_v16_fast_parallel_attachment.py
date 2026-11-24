"""Regression tests for fast anchor-gated precomputed parallel insertion.

These tests exercise archive integrity, geometry semantics, fast arrival,
transaction ordering and no per-instruction verification without requiring the
optional native CAD/GUI stack. Full hardware simulation is a separate step.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json
import zipfile

import numpy as np
import pytest

from sn_slicer.isolated_motion import (MotionReuseDeclined, capture_material,
    read_material, attachment_surface_matches, fast_approach, incorporate,
    commit_precomputed_motion)
from sn_slicer.config import Settings


def instruction(i, kind='extrude'):
    return SimpleNamespace(kind=kind, joints=[float(i),0.,1.],
        point=[float(i),0.,1.], normal=[0.,0.,1.], seconds=.1,
        extrusion=.2, mode='conventional', role='wall', layer=0,
        bead_height=.4, chunk='chunk-002')


def material():
    return {
        'sphere_centers':np.array([[.5,0.,1.],[.9,0.,1.]]),
        'sphere_radii':np.array([.22,.22]),
        'bead_centers':np.array([[.5,0.,.8]]),
        'bead_axes':np.eye(3).reshape(1,3,3),
        'bead_halves':np.array([[.5,.2,.2]]),
        'bead_records':np.array([[1.,.4,.45]]),
    }


def write_archive(path, data):
    b=BytesIO();np.savez(b,**data);blob=b.getvalue()
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps({'material_schema':1,
            'material_sha256':sha256(blob).hexdigest()}))
        z.writestr('material.npz',blob)
    return blob


def test_capture_material_excludes_virtual_parent_and_records_accepted_dimensions():
    geometry=material()
    planner=SimpleNamespace(world=SimpleNamespace(
        centers=[[100.,100.,100.],*geometry['sphere_centers']],
        radii=[100.,*geometry['sphere_radii']]),
        support=SimpleNamespace(beads=[(geometry['bead_centers'][0],
            geometry['bead_axes'][0],geometry['bead_halves'][0])]),
        _parallel_material_prefix=1,
        _parallel_bead_records=[[1,.4,.45]])
    values=capture_material(planner,[instruction(0,'travel'),instruction(1)])
    np.testing.assert_allclose(values['sphere_centers'],geometry['sphere_centers'])
    np.testing.assert_allclose(values['bead_records'],geometry['bead_records'])
    assert len(values['bead_centers']) == 1


def test_material_archive_roundtrip_and_checksum(tmp_path):
    archive=tmp_path/'worker.snmotion'
    expected=material();write_archive(archive,expected)
    actual=read_material(archive)
    for k,v in expected.items():np.testing.assert_array_equal(actual[k],v)
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('manifest.json',json.dumps({'material_schema':1,'material_sha256':'0'*64}))
        b=BytesIO();np.savez(b,**expected);z.writestr('material.npz',b.getvalue())
    with pytest.raises(MotionReuseDeclined,match='checksum'):
        read_material(archive)


def test_all_live_parent_anchors_must_match_no_reference_mesh_or_new_sibling():
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
    chunk=SimpleNamespace(parent='chunk-001', to_part=np.eye(4),support_points=points)
    observed=[]
    def contacts(p,n,h,anchors=False):
        observed.append((p.copy(),n.copy(),h,anchors))
        return np.array([True,True,True,False])
    shared_support=SimpleNamespace(beads=[1,2,3],contacts=contacts, bed='physical bed',
        substrates=['a sibling'], frozen=None)
    shared_support.frozen=lambda:SimpleNamespace(contacts=shared_support.contacts,
        bed='physical bed', substrates=['a sibling'])
    planner=SimpleNamespace(support=shared_support,
        _chunk_material_spans={'chunk-001':(0,2)}, settings=Settings())
    with pytest.raises(MotionReuseDeclined,match='1 of 4'):
        attachment_surface_matches(planner,chunk)
    assert len(observed)==1
    np.testing.assert_array_equal(observed[0][0],points)
    assert observed[0][3] is True
    planner.support.contacts=lambda p,n,h,anchors=False: np.ones(len(p),bool)
    assert attachment_surface_matches(planner,chunk)==4
    # Interleaving may give the completed parent disjoint material intervals;
    # its child must use the union and never foreign sibling material.
    views=[]
    def frozen():
        result=SimpleNamespace(contacts=planner.support.contacts,
                               bed='bed', substrates=['sibling'])
        views.append(result)
        return result
    planner.support.frozen=frozen
    planner.support.beads=list(range(7))
    planner._chunk_material_spans={'chunk-001':((0,2),(4,6))}
    assert attachment_surface_matches(planner,chunk)==4
    assert views[-1]._bead_ranges == ((0,2),(4,6))
    assert views[-1].bed is None and views[-1].substrates == []
    # The parent interval is mandatory. Other sibling material cannot rescue it.
    planner._chunk_material_spans={}
    with pytest.raises(MotionReuseDeclined,match='parent deposition range'):
        attachment_surface_matches(planner,chunk)


def test_parked_route_is_checked_and_generic_axes_fail_closed():
    sweep_pairs=[]
    def sweep(a,b,contact,travel):
        sweep_pairs.append((a.copy(),b.copy()))
        return SimpleNamespace(clear=True)
    planner=SimpleNamespace(q=np.array([0.,0.,12.,0.,0.,0.,0.,0.]),
        current_point=np.array([0.,0.,12.]),
        settings=Settings(),
        kinematics=SimpleNamespace(generic_ik=SimpleNamespace(affine_translation_axes={0,1,2}),
            maximum=np.array([200.,200.,120.,360.,360.,360.,360.,360.]),
            minimum=np.array([-200.,-200.,0.,-360.,-360.,-360.,-360.,-360.]),
            home=np.array([0.,0.,120.,0.,0.,0.,0.,0.])),
        world=SimpleNamespace(sweep=sweep))
    target=np.array([5.,17.,6.,-90.,0.,0.,0.,0.])
    route=fast_approach(planner,target,np.array([0.,0.,6.]),np.array([0.,0.,1.]))
    assert len(route)==3 and len(sweep_pairs)==3
    assert route[0][2]==route[1][2]==120.
    np.testing.assert_array_equal(route[-1],target)
    planner.world.sweep=lambda *a,**kw: SimpleNamespace(clear=False)
    assert fast_approach(planner,target,np.zeros(3),np.array([0.,0.,1.])) is None
    planner.kinematics.generic_ik.affine_translation_axes={0,1}
    assert fast_approach(planner,target,np.zeros(3),np.array([0.,0.,1.])) is None


def test_incorporate_never_calls_expensive_verifier_or_motion_trace(monkeypatch):
    import sn_slicer.isolated_motion as m
    cmds=[instruction(0,'travel'),instruction(1),instruction(2)]
    chunk=SimpleNamespace(id='chunk-002')
    planner=SimpleNamespace(document=object(),machine=SimpleNamespace(bed='bed'),
        settings=Settings(),kinematics=SimpleNamespace(home=np.zeros(3),
        forward=lambda q:SimpleNamespace(frames={'bed':np.eye(4)},tip=np.asarray(q))),
        _travel_routes=lambda q,p,n:pytest.fail('fast route must avoid exhaustive route search'),
        _motion_trace=lambda *a,**k:pytest.fail('no per-instruction tracing'))
    monkeypatch.setattr(m,'read_motion',lambda *a:(cmds,[0,0,0]))
    monkeypatch.setattr(m,'attachment_surface_matches',lambda *a:4)
    monkeypatch.setattr(m,'read_material',lambda *a:material())
    monkeypatch.setattr(m,'fast_approach',lambda *a:[np.zeros(3)])
    monkeypatch.setattr(m,'verify_motion',lambda *a:pytest.fail('full command verification forbidden'))
    seen=[]
    def commit(p,c,commands,first,route,data,anchors):
        seen.append((first,anchors,len(data['sphere_centers'])))
        return 8,2,[[8,.4,.45]]
    monkeypatch.setattr(m,'commit_precomputed_motion',commit)
    count,start,last,beads,paths=incorporate(planner,chunk,Path('unused'),Path('unused'))
    assert seen==[(1,4,2)]
    assert (count,start,last,beads,paths)==(2,8,cmds[-1],[[8,.4,.45]],{(0,0)})


def test_precomputed_batch_becomes_material_before_display_event(monkeypatch):
    from sn_slicer import isolated_motion as m
    class Support:
        def __init__(self): self.bulk_loading=False;self.beads=[]
        def finish_bulk_load(self):self.bulk_loading=False
    class World:
        def __init__(self):
            self.centers=[];self.radii=[];self._deposit_index=0
        def _include_material(self,points,radii):pass
        def register_material_geometry(self,s):self.registered=s
    class Audit:
        def __init__(self,world,plan):self.world=world;self.plan=plan;self.events=[]
        def checkpoint(self):pass
        def record_material(self,*a):pass
        def set_state(self,*a):pass
        def emit(self,stage,*a,**k):
            if stage=='instruction_cycle':
                assert len(self.world.centers)==2
                assert len(self.plan.instructions)==1
                assert len(self.world.registered.beads)==1
            self.events.append(stage)
    world=World();plan=SimpleNamespace(instructions=[],stats={})
    planner=SimpleNamespace(audit=Audit(world,plan),plan=plan,world=world,
        support=Support(),_bulk_cycles=[],_context={},_retracted=False,
        _target_start_normal=None,q=np.zeros(3),current_point=np.zeros(3),
        machine=SimpleNamespace(bed='bed'),settings=Settings(),
        _retract=lambda undo=False:None)
    from dataclasses import dataclass
    @dataclass
    class Cmd:
        kind: str = 'extrude'
        joints: tuple = (1., 0., 1.)
        point: tuple = (1., 0., 1.)
        normal: tuple = (0., 0., 1.)
        seconds: float = .1
        extrusion: float = .2
        mode: str = 'conventional'
        role: str = 'wall'
        layer: int = 0
        bead_height: float = .4
        chunk: str = 'chunk-002'
    cmd=Cmd()
    # There is no approach and therefore no need for a real kinematics object.
    planner._append=lambda *a,**k: pytest.fail('No extra motion expected')
    start,count,beads=commit_precomputed_motion(planner,
        SimpleNamespace(id='chunk-002'),[cmd],0,[],
        {**material(),'bead_records':np.array([[0.,.4,.45]])},4)
    assert (start,count,beads)==(0,1,[[0,.4,.45]])
    assert plan.stats['parallel_chunks_copied']==1
    assert plan.stats['parallel_attachment_anchors_checked']==4
    assert planner.audit.events.count('instruction_cycle')==1


def test_worker_writes_three_member_motion_bundle_and_reader_can_reuse(tmp_path, monkeypatch):
    """Exercises the real worker archive write path with a stub machine planner."""
    import sys
    from types import ModuleType
    from sn_slicer import isolated_motion as m
    class Audit:
        def __init__(self,*a,**k):pass
        def checkpoint(self):pass
        def close(self):pass
    class FakePlanner:
        def __init__(self,doc,machine,settings,audit,component_meshes=None):
            self._parallel_material_prefix=1
            mdata=material()
            self.world=SimpleNamespace(
                centers=[[99.,99.,99.],*mdata['sphere_centers']],
                radii=[999.,*mdata['sphere_radii']])
            self.support=SimpleNamespace(beads=[
                (mdata['bead_centers'][0],mdata['bead_axes'][0],mdata['bead_halves'][0])])
            self.kinematics=SimpleNamespace(home=np.array([0.,0.,120.]))
            self.plan=SimpleNamespace(preview=False)
        def run(self,chunks):
            self._parallel_contours=[0,1]
            self._parallel_bead_records=[[1,.4,.45]]
            from dataclasses import make_dataclass
            template = instruction(0, 'travel')
            Command = make_dataclass('Command', [(key, type(value)) for key, value in vars(template).items()])
            return SimpleNamespace(complete=True,
                instructions=[Command(**vars(instruction(0,'travel'))),
                              Command(**vars(instruction(1)))])
    fake=ModuleType('sn_slicer.planner'); fake.Planner=FakePlanner
    monkeypatch.setitem(sys.modules,'sn_slicer.planner',fake)
    monkeypatch.setattr(m,'virtual_parent',lambda *a:object())
    monkeypatch.setattr(m,'Audit',Audit)
    from sn_slicer.isolated_motion import chunk_fingerprint
    import trimesh
    chunk=SimpleNamespace(id='chunk-002',parent='chunk-001',
        mesh=trimesh.creation.box([1,1,1]),
        substrate=trimesh.creation.box([2,2,2]),
        support_points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
        to_part=np.eye(4), internal_bottom=False,internal_top=False,
        layer_offset=0)
    doc=SimpleNamespace(digest='doc')
    machine=SimpleNamespace(model_dump_json=lambda:'machine')
    settings=Settings()
    archive_paths=tmp_path/'prepared.snpaths'; archive_paths.write_bytes(b'prepared')
    archive=m.preplan_chunk(chunk,archive_paths,doc,machine,settings,
                            None,tmp_path,lambda:None)
    assert archive.is_file()
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {'manifest.json','instructions.json','material.npz'}
        assert json.loads(z.read('manifest.json'))['fingerprint']==chunk_fingerprint(chunk)
    values=read_material(archive)
    assert values['bead_records'].tolist()==[[1.,.4,.45]]
