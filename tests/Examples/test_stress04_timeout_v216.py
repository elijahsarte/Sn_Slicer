"""Fresh 20261219T062053-071566cd and retry 20261219T063153-afc57564.

Chunk 002, layer 26, contour 167, point 1 reached the segment deadline.
The first journal's accepted prefix and nine partial commands are exact.
Material pages and bead dimensions are consolidated at the failed edge.
"""
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sn_slicer.config import Machine, Settings
from sn_slicer.planner import Instruction
from sn_slicer.recovery import SavedSlice
from sn_slicer.resume_index import decode_pages

FIXTURE = Path(__file__).parent / 'fixtures' / 'stress04_timeout_v216'


def saved_edge():
    with gzip.open(FIXTURE.with_suffix('.json.gz'), 'rt') as stream:
        data = json.load(stream)
    cp = data['checkpoint']
    with np.load(FIXTURE.with_suffix('.npz')) as page:
        cp['material_page'] = {k: v.item() if not v.ndim else v for k, v in page.items()}
    return SavedSlice(FIXTURE, None, Machine.model_validate(data['machine']),
                      Settings.model_validate(data['settings']),
                      [Instruction(**c) for c in data['commands']], [cp], {},
                      path_states={data['state']['id']: data['state']},
                      terminal_result=data['failure'], source_revision=data['revision'])


def test_failed_arc_restarts_with_exact_accepted_material():
    saved = saved_edge()
    assert saved.source_revision == '2026-12-19.214'
    exact = saved.at()
    retry = saved.retry()
    assert len(retry.instructions) == 8282
    assert retry.failure_code == 'SEGMENT_TIME_LIMIT'
    assert retry.discarded_failed_suffix == 9
    assert retry.instructions == saved.instructions[:8282]
    assert exact.verification_prefix == saved.instructions
    assert retry.verification_prefix is None
    state = retry.path_state
    assert state['curve']['spans'] == 36 and state['ends'][0] == 1
    assert state['points'][1] == saved.terminal_result['data']['details']['point']
    deposited = [i for i in saved.instructions[8282:] if i.kind == 'extrude']
    assert len(deposited) == 6
    # Six of eight arc subdivisions were emitted as fixed-posture chords.
    # Recover their physical filament correction independently of planner FK.
    a, b = state['points'][:2]
    diameter = 2 * state['curve']['radius']
    arc_length = diameter * math.asin(math.dist(a, b) / diameter)
    vertices = [a] + [command.point for command in deposited]
    chords = sum(math.dist(u, v) for u, v in zip(vertices, vertices[1:]))
    assert sum(i.extrusion for i in deposited) == pytest.approx(
        chords * state['amounts'][0] / arc_length, abs=1e-14)
    assert len(retry.beads) == 5764
    for a, b in zip(decode_pages(retry.material_pages), decode_pages(exact.material_pages)):
        np.testing.assert_array_equal(a, b)


def test_split_arc_uses_source_heading_after_rotary_alignment():
    from sn_slicer.circle_path import circle_fraction, subdivision_tangent
    from sn_slicer.kinematics import Kinematics
    from sn_slicer.math3d import unit

    saved = saved_edge()
    state = saved.retry().path_state
    curve = state['curve'].copy()
    curve.update(center=np.asarray(curve['center']), normal=np.asarray(curve['normal']))
    start, end = np.asarray(state['points'][:2])
    mid = circle_fraction(start, end, .5, curve)
    tangent = unit(np.cross(curve['normal'], end - curve['center'])) * curve['direction']
    # The saved transform has already turned to the END heading before
    # deposition, so averaging it with the end does not give the half turn.
    kin = Kinematics(saved.machine)
    pose = kin.forward(np.asarray(saved.instructions[8283].joints))
    held = (pose.frames[saved.machine.bed][:3, :3].T
            @ pose.frames[saved.machine.tool][:3, :3] @ kin.tool_tangent)
    assert np.dot(held, tangent) > .999999
    expected = unit(end - start)  # midpoint derivative of a minor circular arc
    assert np.dot(unit(held + tangent), expected) < .999
    actual = subdivision_tangent(curve, mid, held, tangent)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize('block_future', [False, True])
def test_private_arc_from_real_material_prefix(tmp_path, monkeypatch, block_future):
    """Run the real source-edge executor; stop before any later source edge."""
    from types import SimpleNamespace
    from zipfile import ZipFile

    from sn_slicer import future_access
    from sn_slicer.audit import Audit
    from sn_slicer.geometry import load_document
    from sn_slicer.planner import Planner

    class Boundary(Exception):
        pass

    saved = saved_edge()
    resume = saved.retry()
    source = tmp_path / '04.stl'
    with ZipFile(Path(__file__).resolve().parents[2] / 'examples' / 'stress_15.zip') as bundle:
        source.write_bytes(bundle.read('stress_15/04.stl'))
    settings = saved.settings.model_copy(update={'record_state': False, 'record_replay': False,
                                                   'visual_enabled': False})
    audit = Audit(settings, tmp_path)
    try:
        p = Planner(load_document(source), saved.machine, settings, audit)
        ctx = saved.terminal_result['data']['context']
        chunk = SimpleNamespace(id=ctx['chunk'], to_part=np.asarray(ctx['chunk_frame']))
        p._context.update(chunk=chunk.id)
        p._restore_prefix(resume)
        assert p.world.has_material_geometry()
        before = len(p.support.beads), len(p.world.centers)
        visited = []

        def reject(owner, trial):
            assert owner is p
            assert len(trial.planner.support.beads) > len(owner.support.beads)
            visited.append(len(owner.plan.instructions))
            return False

        if block_future:
            monkeypatch.setattr(future_access, 'preserves_future_access', reject)
            # Stop when ordinary search reopens, without replaying the
            # expensive rejected branch to its machine-dependent timeout.
            original = p._preferred_clearance_candidates

            def stop_after_rejection(*args, **kwargs):
                if visited:
                    raise Boundary()
                return original(*args, **kwargs)

            monkeypatch.setattr(p, '_preferred_clearance_candidates', stop_after_rejection)

        def complete(state_id, position):
            assert state_id == resume.path_state['id'] and position == 1
            raise Boundary()

        monkeypatch.setattr(p, '_save_edge_boundary', complete)
        with pytest.raises(Boundary):
            p._continue_saved_edges(chunk, resume, ctx['contour'])
        suffix = p.plan.instructions[8282:]
        if block_future:
            assert visited and len(p.plan.instructions) == visited[-1]
            assert all(c.kind != 'extrude' for c in suffix)
            assert before == (len(p.support.beads), len(p.world.centers))
        else:
            # Independent full-search witness at the extended diagnostic
            # allowance. The replay itself uses the original default limit.
            reference = json.loads(FIXTURE.with_name('stress04_arc_suffix_v220.json').read_text())
            assert settings.segment_time_limit == 30.
            assert len(suffix) == len(reference) == 11
            for command, expected in zip(suffix, reference):
                assert command.kind == expected['kind'] and command.mode == expected['mode']
                np.testing.assert_allclose(command.joints, expected['joints'], rtol=0, atol=1e-10)
                np.testing.assert_allclose(command.point, expected['point'], rtol=0, atol=1e-10)
                assert command.extrusion == pytest.approx(expected['extrusion'], abs=1e-12)
            assert len(p.support.beads) > before[0] and len(p.world.centers) > before[1]
    finally:
        audit.close()
