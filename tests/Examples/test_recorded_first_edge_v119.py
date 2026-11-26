"""The actual nearly closed wall and checked travel before a blocked first edge."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.audit import Audit, PlanningError
from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.path_arrival import closed_wall_starts, plan_with_arrival_recovery, reversed_open_path


FIX = Path(__file__).parent / 'fixtures'


def recorded_edge():
    record = json.loads((FIX / 'stress04_first_edge_v119.json').read_text(encoding='utf-8'))
    with np.load(FIX / 'stress04_first_edge_v119.npz') as a:
        path = PathSegment(a['path'], **record['path'])
        mapped = MappedPath(a['points'], a['normals'], a['scales'], a['source'], a['heights'])
    return record, path, mapped


def test_stress04_numeric_loop_exposes_the_existing_seams():
    _, path, mapped = recorded_edge()
    assert 0 < np.linalg.norm(mapped.points[0]-mapped.points[-1]) < 1e-14
    assert reversed_open_path(path, mapped) is None
    starts = list(closed_wall_starts(path, mapped))
    assert [item[0] for item in starts] == [6, 3, 17, 1, 23, 4, 11]
    for _, source, inverse in starts:
        np.testing.assert_array_equal(source.points[0], source.points[-1])
        np.testing.assert_array_equal(inverse.normals[0], inverse.normals[-1])
        assert np.linalg.norm(np.diff(source.points, axis=0), axis=1).sum() == pytest.approx(
            np.linalg.norm(np.diff(path.points, axis=0), axis=1).sum(), abs=1e-12)
        assert inverse.thickness_scales[0] == inverse.thickness_scales[-1]


def test_stress04_empty_mapped_loop_cannot_start_at_a_missing_seam():
    _, path, values = recorded_edge()
    empty = MappedPath(values.points[:0], values.normals[:0], values.volume_scales[:0], values.source_points[:0])
    assert list(closed_wall_starts(path, empty)) == []


@pytest.mark.parametrize('committed_material', [False, True])
def test_stress04_retries_blocked_first_edge_after_checked_travel(tmp_path, committed_material):
    record, path, mapped = recorded_edge()
    audit = Audit(Settings(record_state=False), tmp_path)
    commands = []
    attempts = []
    original = PlanningError(record['failure_code'], 'Recorded first-edge rejection')
    assert record['previous_event']['pair'] == ['nozzle', 'printed_material']
    assert all(command['kind'] != 'extrude' for command in record['verified_approach'])

    def plan(chunk, candidate, inverse, *_args, **_kwargs):
        attempts.append(candidate.points[0])
        if len(attempts) == 1:
            with audit.scope(**record['context']):
                commands.extend(SimpleNamespace(**command) for command in record['verified_approach'])
                if committed_material:
                    commands.append(SimpleNamespace(kind='extrude'))
                raise original
        assert len(commands) == len(record['verified_approach'])
        return True

    planner = SimpleNamespace(_plan_path_impl=plan, settings=audit.settings, audit=audit,
                              plan=SimpleNamespace(instructions=commands))
    try:
        if committed_material:
            with pytest.raises(PlanningError) as failure:
                plan_with_arrival_recovery(planner, None, path, mapped, 1., 18)
            assert failure.value is original and len(attempts) == 1
        else:
            assert plan_with_arrival_recovery(planner, None, path, mapped, 1., 18)
            np.testing.assert_array_equal(attempts[1], path.points[6])
            assert not (audit.directory / 'failure.json').exists()
    finally:
        audit.close()
