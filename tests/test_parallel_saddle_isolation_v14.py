"""Self-contained independent-bed proof tests; do not require the Qt or CAD stack.

The full CLI GUI/worker integration also needs the project's documented
manifold3d and rtree runtimes, unavailable in this execution environment.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace, ModuleType
import json
import sys
import zipfile

import numpy as np
import pytest
import trimesh

from sn_slicer.isolated_motion import (
    MotionReuseDeclined, chunk_fingerprint, virtual_parent, read_motion,
    verify_motion, commit_motion,
)
from sn_slicer.config import Settings


def fake_chunk(parent=True):
    surface = trimesh.creation.cylinder(radius=5, height=8, sections=18)
    rotation = np.eye(4)
    rotation[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    rotation[:3, 3] = [11., 2., 7.]
    local_contact = surface.vertices[:6]
    return SimpleNamespace(id='branch-003', parent='core-002' if parent else None,
                           mesh=trimesh.creation.box([1, 1, 1]),
                           substrate=surface, support_points=local_contact,
                           to_part=rotation, internal_bottom=False,
                           internal_top=False, layer_offset=0)


def test_virtual_bed_preserves_curved_parent_surface_and_rigid_orientation(monkeypatch):
    # The precise nearest-triangle fallback removes an unrelated rtree runtime
    # dependency for this small local geometry regression.
    monkeypatch.setattr(trimesh.proximity, 'closest_point',
                        trimesh.proximity.closest_point_naive)
    chunk = fake_chunk()
    result = virtual_parent(chunk, Settings())
    expected = chunk.substrate.copy()
    expected.apply_transform(chunk.to_part)
    np.testing.assert_allclose(result.vertices, expected.vertices, atol=0, rtol=0)
    np.testing.assert_array_equal(result.faces, expected.faces)
    # Curvature is retained, not replaced by a flat tangent polygon.
    assert np.ptp(result.vertices[:, 0]) > 1
    assert np.ptp(result.vertices[:, 1]) > 1
    assert np.ptp(result.vertices[:, 2]) > 1
    assert chunk_fingerprint(chunk) != chunk_fingerprint(
        SimpleNamespace(**{**vars(chunk), 'parent':'changed-parent'}))


def test_unresolved_parent_or_nonrigid_transform_cannot_be_prevalidated():
    with pytest.raises(MotionReuseDeclined, match='parent'):
        virtual_parent(fake_chunk(False), Settings())
    chunk = fake_chunk()
    chunk.to_part = chunk.to_part.copy()
    chunk.to_part[0, 0] = 2
    with pytest.raises(MotionReuseDeclined, match='rigid'):
        virtual_parent(chunk, Settings())


def test_stale_archive_rejects_changes_to_geometry_and_machine(tmp_path):
    chunk = fake_chunk()
    prepared = tmp_path/'branch.snpaths'
    prepared.write_bytes(b'mapped layer paths')
    machine = SimpleNamespace(model_dump_json=lambda: 'machine')
    settings = Settings()
    document = SimpleNamespace(digest='original mesh')
    archive = tmp_path/'branch.snmotion'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('manifest.json', '{}')
        z.writestr('instructions.json', '{"commands":[],"contours":[]}')
    with pytest.raises(MotionReuseDeclined, match='Stale'):
        read_motion(archive, chunk, document, machine, settings, prepared)


def test_full_instruction_archive_roundtrip_without_machine_replanning(monkeypatch,tmp_path):
    from sn_slicer.isolated_motion import chunk_fingerprint
    from hashlib import sha256
    chunk = fake_chunk()
    prepared = tmp_path/'branch.snpaths'; prepared.write_bytes(b'test paths')
    machine = SimpleNamespace(model_dump_json=lambda: 'machine')
    settings = Settings()
    document = SimpleNamespace(digest='source')
    manifest = dict(schema=1,chunk=chunk.id,parent=chunk.parent,
        fingerprint=chunk_fingerprint(chunk),document_digest=document.digest,
        machine_sha256=sha256(b'machine').hexdigest(),
        settings_sha256=sha256(settings.model_dump_json().encode()).hexdigest(),
        prepared_sha256=sha256(b'test paths').hexdigest(),instructions=1)
    packet = dict(commands=[dict(kind='extrude',joints=[1,0,0],point=[1,0,.4],
        normal=[0,0,1],seconds=.2,extrusion=.15,chunk=chunk.id,layer=1,
        mode='conventional',role='infill',bead_height=.4)],contours=[0])
    archive=tmp_path/'branch.snmotion'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('manifest.json',json.dumps(manifest))
        z.writestr('instructions.json',json.dumps(packet))
    # Import only the data class from a deliberately light fake planner module;
    # avoid importing the unrelated unavailable manifold3d runtime.
    stub = ModuleType('sn_slicer.planner')
    @dataclass
    class Instruction:
        kind: str
        joints: list
        point: list
        normal: list
        seconds: float
        extrusion: float = 0.
        chunk: str = ''
        layer: int = -1
        mode: str = 'conventional'
        role: str = ''
        bead_height: float | None = None
    stub.Instruction=Instruction
    monkeypatch.setitem(sys.modules,'sn_slicer.planner',stub)
    instructions, contours = read_motion(archive,chunk,document,machine,settings,prepared)
    assert instructions[0].joints == [1,0,0]
    assert contours == [0]
    prepared.write_bytes(b'changed paths')
    with pytest.raises(MotionReuseDeclined, match='Stale'):
        read_motion(archive,chunk,document,machine,settings,prepared)


class _ProofAudit:
    def __init__(self, *args):pass

class _Support:
    def __init__(self):
        self.beads=[]
        self.spacing=.4
        self.bed=None
        self.substrates=[]
        self.saved=0
    def frozen(self):
        self.saved+=1
        return self
    def check_path(self,points,normals,thickness,role,audit):
        assert points.shape==normals.shape
        return SimpleNamespace(bridges=[],anchors=[])
    def check_motion(self,*args,**kwargs):pass
    def add(self,*args,**kwargs):self.beads.append(args)

class _World:
    def __init__(self,clear=True):
        self.centers=[];self.radii=[]
        self.clear=clear
        self.deposit_count=0
        self.material_geometry=None
        self.material_geometry_sphere_count=-1
    def sweep(self,*args,**kwargs):
        return SimpleNamespace(clear=self.clear, reason='blocked' if not self.clear else '')
    def deposit_many(self,starts,ends,**kwargs):
        self.deposit_count+=1
        self.centers.extend(np.asarray(ends))

class _Kin:
    def __init__(self):
        self.generic_ik=SimpleNamespace(affine_translation_axes={0,1,2})
        self.rotary=np.array([False,False,False])
    def check_limits(self,q):
        assert len(q)==3 and np.isfinite(q).all()
    def forward(self,q):
        q=np.asarray(q)
        return SimpleNamespace(tip=np.array([q[0],q[1],q[2]+.4]),
                               up=np.array([0.,0.,1.]),frames={'bed':np.eye(4)})


class _Audit:
    def __init__(self,world):
        self.events=[]
        self.world=world
    def checkpoint(self):pass
    def set_state(self,*args):pass
    def emit(self,stage,*args,**kwargs):
        if stage=='instruction_cycle':
            assert len(self.world.centers)>0, 'No visual event before physical commit'
        self.events.append((stage,args,kwargs))
    def record_material(self,*args):pass


def _make_planner(world):
    settings=Settings()
    kin=_Kin()
    support=_Support()
    audit=_Audit(world)
    machine=SimpleNamespace(bed='bed', filament_diameter=1.75)
    planner=SimpleNamespace(
        kinema_tics=kin, kinematics=kin,
        support=support, world=world, audit=audit,
        settings=settings, machine=machine,
        q=np.zeros(3), current_point=np.array([0.,0.,.4]),
        _motion_trace=lambda q,p,start_q,start_point: (
            np.linspace(start_point,p,5), np.tile([0.,0.,1.],(5,1))))
    return planner


def test_shadow_verification_never_modifies_live_material(monkeypatch):
    import sn_slicer.isolated_motion as motion
    stub1=ModuleType('sn_slicer.instruction_shortcuts');stub1.ProofAudit=_ProofAudit
    stub2=ModuleType('sn_slicer.layer_schedule');stub2.fork_world=lambda world:_World(world.clear)
    monkeypatch.setitem(sys.modules,'sn_slicer.instruction_shortcuts',stub1)
    monkeypatch.setitem(sys.modules,'sn_slicer.layer_schedule',stub2)
    monkeypatch.setattr(motion,'_shadow_support',lambda *_:_Support())
    live=_World()
    planner=_make_planner(live)
    cmd=SimpleNamespace(kind='extrude',joints=[1.,0.,0.],point=[1.,0.,.4],
        normal=[0.,0.,1.],seconds=.2,extrusion=.12,chunk='branch-003',
        layer=0,bead_height=.4,role='infill')
    staged=verify_motion(planner,[cmd],[0],0,np.zeros(3),np.array([0.,0.,.4]))
    assert staged[1].deposit_count == 1
    assert staged[2].saved == 1
    assert live.deposit_count == 0
    assert not live.centers
    live.clear=False
    with pytest.raises(MotionReuseDeclined,match='obstructs'):
        verify_motion(planner,[cmd],[0],0,np.zeros(3),np.array([0.,0.,.4]))
    assert live.deposit_count == 0


def test_parallel_shadow_reuses_bed_section_with_private_beads_and_index():
    from sn_slicer.isolated_motion import _shadow_support
    from sn_slicer.support import MaterialSupport

    settings = Settings()
    bed = trimesh.creation.box([12., 12., 2.])
    bed.apply_translation([0., 0., -1.])
    original = MaterialSupport(settings, bed)
    normal = np.array([0., 0., 1.])
    original.add(np.array([0., 0., .4]), np.array([1., 0., .4]), normal, .4)
    shadow = _shadow_support(original, settings)
    assert shadow.bed is original.bed
    assert shadow.index is not original.index
    assert shadow.contacts([[.5, 0., .8], [0., 1., .4], [7., 0., .4]],
                           [normal]*3, .4).tolist() == [True, True, False]
    shadow.add(np.array([0., 0., .8]), np.array([1., 0., .8]), normal, .4)
    assert len(original.beads) == 1 and len(shadow.beads) == 2


def test_parallel_retraction_must_be_stationary_and_balance_before_extrusion(monkeypatch):
    import sn_slicer.isolated_motion as motion
    import sn_slicer.layer_schedule as schedule
    monkeypatch.setattr(schedule, 'fork_world', lambda _: _World())
    monkeypatch.setattr(motion, '_shadow_support', lambda *_: _Support())
    planner = _make_planner(_World())
    common = dict(normal=[0., 0., 1.], seconds=.2, chunk='branch-003', layer=0,
                  bead_height=.4, role='infill')
    extrude = SimpleNamespace(**common, kind='extrude', joints=[1., 0., 0.],
                              point=[1., 0., .4], extrusion=.12)
    retract = SimpleNamespace(**{**vars(extrude), 'kind':'retract', 'extrusion':-.8})
    undo = SimpleNamespace(**{**vars(extrude), 'kind':'unretract', 'extrusion':.8})
    verify_motion(planner, [extrude, retract, undo], [0]*3, 0, planner.q, planner.current_point)
    for invalid in ({'extrusion':.81}, {'joints':[2., 0., 0.], 'point':[2., 0., .4]}):
        wrong = SimpleNamespace(**{**vars(undo), **invalid})
        with pytest.raises(MotionReuseDeclined, match='stationary filament balance'):
            verify_motion(planner, [extrude, retract, wrong], [0]*3, 0, planner.q, planner.current_point)


def test_verified_archive_commits_instructions_and_support_before_single_visual_jump(monkeypatch):
    from dataclasses import dataclass, field
    import sn_slicer.isolated_motion as motion

    @dataclass
    class Saved:
        kind: str = 'extrude'
        joints: list = field(default_factory=lambda: [1., 0., 0.])
        point: list = field(default_factory=lambda: [1., 0., .4])
        normal: list = field(default_factory=lambda: [0., 0., 1.])
        seconds: float = 1.
        extrusion: float = .12
        chunk: str = 'branch-003'
        layer: int = 1
        mode: str = 'conventional'
        role: str = 'infill'
        bead_height: float = .4

    class Material(_World):
        def __init__(self):
            super().__init__()
            self.tree = None
            self._indexed = 0
            self._points = np.empty((0,3))
            self._radii = np.empty(0)
            self._index_blocks = {}
            self._block_extrema = {}
            self.index_build_points = 0
            self.material_bounds = None
            self.maximum_bead_radius = 0.
            self._deposit_index = 0
        def register_material_geometry(self, new_support):
            self.material_geometry = new_support
            self.material_geometry_sphere_count = len(self.centers)

    live = Material()
    staged_world = Material()
    staged_world.centers = [np.asarray([.4, 0., .4])]
    staged_world.radii = [.2]
    prior_support = _Support()
    next_support = _Support()
    cmd = Saved()
    planner = SimpleNamespace(
        audit=_Audit(live), world=live, support=prior_support,
        plan=SimpleNamespace(instructions=[], stats={}),
        _bulk_cycles=[],_context={'chunk':'','layer':-1,'role':''},
        _target_start_normal=None,_retracted=False,
        q=np.zeros(3),current_point=np.array([0.,0.,.4]),
        kinematics=_Kin(),machine=SimpleNamespace(bed='bed'),
        settings=Settings(),
    )
    planner._retract = lambda undo=False: None
    planner._append = lambda *a, **k: pytest.fail('No travel must be regenerated for an empty entrance route')
    started, count = commit_motion(planner, fake_chunk(), [cmd], 0, [],
                                    ([], staged_world, next_support))
    assert (started, count) == (0,1)
    assert planner.plan.instructions[0] is cmd
    assert planner.support is next_support
    assert planner.world.centers == staged_world.centers
    assert planner.world.material_geometry_sphere_count == 1
    assert planner.plan.stats['parallel_chunks_copied'] == 1
    assert len([event for event in planner.audit.events if event[0]=='instruction_cycle']) == 1
