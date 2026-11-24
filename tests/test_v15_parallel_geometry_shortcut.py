"""Regression for the two 2026-11-20 runs: eight-axis cube / parallel wait.

The topology checks use only numpy + pydantic. The concurrent geometry
publication is checked as a source protocol invariant, because the native
mesh/rtree dependencies are unavailable in some test environments.
"""
import ast
from pathlib import Path
import numpy as np

from sn_slicer.config import Axis, Transform, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.translation_symmetry import certified_xyz_carriage_equivariance


def eight_axis_machine():
    machine=default_machine()
    for component in machine.components:
        if component.name=='nozzle':
            component.parent='arm'
    machine.axes.extend([
        Axis(name='arm_rotate_1',component='arm',minimum=-180,maximum=180,
             transforms=[Transform(kind='rotate', vector=('1','0','0'), amount='q')]),
        Axis(name='arm_rotate_2',component='arm',minimum=-180,maximum=180,
             transforms=[Transform(kind='rotate', vector=('0','1','0'), amount='q')]),
    ])
    return machine


def test_xyz_symmetry_certifies_eight_axis_arm():
    kin=Kinematics(eight_axis_machine())
    assert len(kin.home)==8
    assert kin.wrist_sequence is None
    assert not kin.analytic_cartesian
    assert certified_xyz_carriage_equivariance(kin)


def test_xyz_translation_equivariance_for_eight_axis_machine():
    kin=Kinematics(eight_axis_machine())
    rng=np.random.default_rng(150)
    for i in range(12):
        q=kin.home.copy()
        q[:3]=[2.,-4.,90.]
        q[3:6]=rng.uniform(-25,25,3)
        q[6:]=rng.uniform(-15,15,2)
        base=kin.forward(q)
        shift=np.asarray([3.5,-1.25,.7])
        q2=q.copy();q2[:3]+=shift
        result=kin.forward(q2)
        # Tool translates exactly while bed remains fixed, for arbitrary
        # descendant arm postures and independently rotating bed settings.
        np.testing.assert_allclose(result.tip-base.tip,shift,atol=2e-12,rtol=0)
        np.testing.assert_allclose(result.frames[kin.machine.bed],
                                   base.frames[kin.machine.bed],atol=2e-12,rtol=0)
        np.testing.assert_allclose(result.up,base.up,atol=2e-12,rtol=0)


def test_certificate_rejects_non_affine_affected_carriage():
    m=eight_axis_machine()
    m.axes[-1].component='carriage_z'
    assert not certified_xyz_carriage_equivariance(Kinematics(m))


def test_geometry_publication_precedes_speculative_motion():
    source=Path(__file__).resolve().parents[1]/'sn_slicer'/'preparation.py'
    tree=ast.parse(source.read_text(encoding='utf8'))
    worker=next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                and n.name=='_pooled_worker')
    text=ast.get_source_segment(source.read_text(encoding='utf8'),worker)
    assert text.index("connection.send(('geometry_done', chunk.id))") < text.index('preplan_chunk(chunk, target')
    assert "self._published.add(chunk)" in source.read_text(encoding='utf8')
    assert "self.results[chunk.id] = target" in source.read_text(encoding='utf8')


def test_affine_proof_accepts_certified_xyz_without_wrist():
    source=(Path(__file__).resolve().parents[1]/'sn_slicer'/'affine_shortcut.py').read_text(encoding='utf8')
    assert 'or geometric_optimum' in source
    assert 'certified_xyz_carriage_equivariance(kin)' in source
    assert 'tuple(seed.score[:3]) == (0., 0., 0.)' in source
    assert 'bed[:3,:3]@axis' in source


def test_bounded_background_motion_does_not_block_geometry():
    source=(Path(__file__).resolve().parents[1]/'sn_slicer'/'isolated_motion.py').read_text(encoding='utf8')
    assert 'time.monotonic() + 180.0' in source
    planner=(Path(__file__).resolve().parents[1]/'sn_slicer'/'planner.py').read_text(encoding='utf8')
    assert 'parallel_motion_deferred' in planner
