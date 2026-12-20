"""Preparation/insertion streaming and arbitrary-machine affine IK certificates."""
import json
import io
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sn_slicer.config import Machine, Component, Axis, Transform, Settings
from sn_slicer.kinematics import Kinematics
from sn_slicer.generic_ik import GenericIK
from sn_slicer.field import MappedPath
from sn_slicer.conventional import PathSegment
from sn_slicer import preparation


def _path(layer, x):
    points = np.array([[x, 0., float(layer)], [x + 1., 0., float(layer)]])
    path = PathSegment(points, layer, 'wall', float(layer), None, .4)
    return path, MappedPath(points, np.tile([0., 0., 1.], (2, 1)), np.ones(2), points)


class _Pipe:
    def __init__(self):
        self.messages = []
    def send(self, message):
        self.messages.append(message)


def test_worker_publishes_completed_layers_before_final_chunk(tmp_path, monkeypatch):
    pipe = _Pipe()
    stop = threading.Event()
    resume = threading.Event()
    resume.set()
    audit = preparation._WorkerAudit(pipe, None, stop, resume, str(tmp_path), {'chunk': 'branch'})
    monkeypatch.setattr(preparation, 'chunk_paths', lambda *a: iter([_path(0, 0), _path(0, 1), _path(1, 2)]))
    final = tmp_path / 'branch.snpaths'
    preparation._write_chunk(SimpleNamespace(id='branch', to_part=np.eye(4)), None, audit, final)
    layers = [x for x in pipe.messages if x[0] == 'layer']
    assert [x[1] for x in layers] == [0, 1]
    assert [len(list(preparation.read_paths(x[2]))) for x in layers] == [2, 1]
    assert len(list(preparation.read_paths(final))) == 3
    assert all(Path(x[2]).is_file() for x in layers)
    assert not list(tmp_path.rglob('*.pending'))


def test_stream_can_consume_first_layer_before_worker_finishes(tmp_path, monkeypatch):
    owner = threading.get_ident()
    gate = threading.Event()
    ready = threading.Event()
    emitted = []
    audit = SimpleNamespace(directory=tmp_path, cancel=threading.Event(), pause=threading.Event(),
                            checkpoint=lambda: None, emit=lambda *a, **k: emitted.append((threading.get_ident(), a)),
                            set_state=lambda *a: None)
    audit.pause.set()

    def archive(name, value):
        output = tmp_path / name
        path, mapped = _path(value, float(value))
        with zipfile.ZipFile(output, 'w') as z:
            arrays = {'source': path.points, 'points': mapped.points, 'normals': mapped.normals,
                      'scales': mapped.volume_scales, 'mapped_source': mapped.source_points}
            for field, array in arrays.items():
                buffer = io.BytesIO()
                np.save(buffer, array, allow_pickle=False)
                z.writestr(f'0/{field}.npy', buffer.getvalue())
            z.writestr('0/meta.json', json.dumps({'layer': path.layer, 'role': path.role,
                                                 'height': path.height, 'thickness': path.thickness,
                                                 'arrays': list(arrays)}))
            z.writestr('count.json', '1')
        return output

    def fake_producer(self):
        self._enqueue(('start', 'branch', 0))
        self._enqueue(('layer', 'branch', 0, 0, archive('part0.snpaths', 0)))
        ready.set()
        gate.wait(3)
        self._enqueue(('layer', 'branch', 0, 1, archive('part1.snpaths', 1)))
        self.results['branch'] = tmp_path / 'complete.snpaths'
        self._enqueue(('done', 'branch', 0, self.results['branch']))
        self._finished.set()

    monkeypatch.setattr(preparation.ParallelPreparation, '_produce', fake_producer)
    producer = preparation.ParallelPreparation([SimpleNamespace(id='branch')],
                                                SimpleNamespace(parallel_workers=2), audit)
    try:
        assert ready.wait(2)
        iterator = producer.iter_paths('branch')
        first = next(iterator)
        assert first[0].layer == 0
        assert not gate.is_set() and 'branch' not in producer._published
        gate.set()
        assert next(iterator)[0].layer == 1
        assert list(iterator) == []
        assert all(tid == owner for tid, _ in emitted)
    finally:
        gate.set()
        producer.close()


def test_map_worker_sampling_preserves_exact_path_records(tmp_path):
    pipe = _Pipe()
    resume = threading.Event()
    resume.set()
    audit = preparation._WorkerAudit(pipe, None, threading.Event(), resume,
                                     str(tmp_path), {'chunk': 'branch'})
    for index in range(300):
        audit.emit('inverse_map', 'Mapped point', level='DEBUG', data={'step': index})
    sampled = [message for message in pipe.messages if message[0] == 'event']
    assert [m[4]['data']['diagnostic_sample'] for m in sampled] == [1, 128, 256]
    assert all(m[4]['data']['complete_mapped_geometry_in_snpaths'] for m in sampled)


def test_affine_certificate_rejects_nonlinear_unknown_expressions():
    assert GenericIK._affine_expression('q/3+2') == (1/3, 2.)
    assert GenericIK._affine_expression('2*(3-q)') == (-2., 6.)
    assert GenericIK._affine_expression('q*q') is None
    assert GenericIK._affine_expression('sin(radians(q))') is None


def _unconventional():
    return Machine(name='Nonstandard axis names/order and moving bed',
                   components=[Component(name='bed', parent='world'),
                               Component(name='head', parent='world')],
                   axes=[Axis(name='bed_shift', component='bed', unit='mm', minimum=-100, maximum=100,
                              transforms=[Transform(kind='translate', vector=('0', 'q/2', '0'))]),
                         Axis(name='tool_z', component='head', unit='mm', minimum=-100, maximum=100,
                              transforms=[Transform(kind='translate', vector=('0', '0', 'q'))]),
                         Axis(name='tool_x', component='head', unit='mm', minimum=-100, maximum=100,
                              transforms=[Transform(kind='translate', vector=('q', '0', '0'))]),
                         Axis(name='tool_y', component='head', unit='mm', minimum=-100, maximum=100,
                              transforms=[Transform(kind='translate', vector=('0', 'q', '0'))])],
                   tool='head', bed='bed', tool_up=(0, 0, 1), tcp=(0, 0, 0))


def test_affine_machine_agnostic_redundant_tool_and_bed_translation():
    machine = _unconventional()
    kin = Kinematics(machine)
    assert kin.generic_ik.affine_translation_axes == frozenset({0, 1, 2, 3})
    settings = Settings()
    q0 = kin.home.copy()
    candidate = kin.generic_ik.affine_continuation(np.array([12., -6., 4.]),
                                                     [0., 0., 1.], [1., 0., 0.],
                                                     q0, settings, rotary=False)
    assert candidate is not None
    np.testing.assert_allclose(candidate.pose.tip,
                               candidate.pose.frames[machine.bed][:3, 3] + [12., -6., 4.], atol=1e-10)
    assert candidate.position_error < 1e-10
    assert np.count_nonzero(candidate.pose.q) > 1


def test_affine_fast_path_refuses_rotary_tangent_mismatch():
    kin = Kinematics(_unconventional())
    settings = Settings()
    assert kin.generic_ik.affine_continuation([2., 3., 4.], [0., 0., 1.], [1., 0., 0.],
                                               kin.home, settings, rotary=True) is None


def test_dynamic_rotary_orientation_recovery_in_arbitrary_tool_bed_chain():
    # A rotary joint on the *bed* changes the requested part tangent; none
    # of its axis names/order corresponds to a stock six- or eight-axis rig.
    machine = _unconventional()
    machine.axes.insert(1, Axis(name='turn_part', component='bed', unit='deg',
                                minimum=-180, maximum=180,
                                transforms=[Transform(kind='rotate', vector=('0', '0', '1'), amount='q')]))
    kin = Kinematics(machine)
    settings = Settings()
    point = np.array([3., 2., 1.])
    normal = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    assert kin.generic_ik.affine_continuation(point, normal, tangent, kin.home,
                                              settings, rotary=True) is None
    candidate = kin.generic_ik.rotary_orientation_continuation(
        point, normal, tangent, kin.home, settings)
    assert candidate is not None
    assert candidate.position_error < 1e-8
    assert candidate.orientation_error <= .1 + 1e-5
    assert candidate.tangent_error <= .1 + 1e-5
    assert abs(candidate.pose.q[1]) > 40.
