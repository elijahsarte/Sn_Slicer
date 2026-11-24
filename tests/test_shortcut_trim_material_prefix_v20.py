"""Unit regression for recoverable shortcut prefixes (no native CAD required)."""
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import sys
import types

# This test exercises only the instruction-queue control flow.  The full
# material/collision implementation remains a required runtime dependency;
# a local stub is used only when a minimal test environment lacks rtree.
if importlib.util.find_spec('rtree') is None:
    stub = types.ModuleType('sn_slicer.support')
    stub.MaterialSupport = object
    sys.modules.setdefault('sn_slicer.support', stub)

import numpy as np
from shapely.geometry import box

from sn_slicer.homogeneity import HomogeneousRegion
from sn_slicer.instruction_shortcuts import InstructionShortcuts, PathCursor, CopyResult


MATERIAL_REASON = 'A template move collides with the preceding cycle or current cycle material'


class _PathSource:
    can_skip = True

    def __init__(self, paths):
        self.paths = paths
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.index >= len(self.paths):
            raise StopIteration
        value = self.paths[self.index]
        self.index += 1
        return value

    def skip_layers(self, last_layer, path_count, previous):
        # PathCursor is currently positioned just AFTER the first copied path.
        rest = self.paths[self.index:self.index + path_count-1]
        assert len(rest) == path_count-1
        assert all(path.layer <= last_layer for path in rest)
        self.index += path_count-1


def _fixture():
    emitted = []
    settings = SimpleNamespace(fast_slicing=True, instruction_shortcut_version=3,
                               backend='builtin', intent_regions=[], layer_height=.4,
                               arrival_time_limit=1.)
    audit = SimpleNamespace(checkpoint=lambda: None,
                            emit=lambda *args, **kwargs: emitted.append((args, kwargs)),
                            deadline=lambda *args, **kwargs: _NullDeadline())
    planner = SimpleNamespace(settings=settings, audit=audit,
                               kinematics=SimpleNamespace(analytic_cartesian=True,
                                                           wrist_sequence=False,
                                                           forward=lambda q: SimpleNamespace(frames={'bed': np.eye(4)})),
                               machine=SimpleNamespace(bed='bed'),
                               world=SimpleNamespace(assumed_solids=[], material_bounds=None,
                                                     centers=[]),
                               support=SimpleNamespace(substrates=[], beads=[]),
                               plan=SimpleNamespace(preview=False, instructions=[], stats={}),
                               _verify_prefix=None, _schedule_interleaved=False,
                               q=np.zeros(6), current_point=np.zeros(3), _retracted=False)
    region = HomogeneousRegion(0., 4., 2., box(0,0,2,2), 1e-6, 1, 8)
    chunk = SimpleNamespace(id='chunk-test',to_part=np.eye(4),
                            classification={'field':False}, homogeneity=[region],
                            mesh=SimpleNamespace(bounds=np.array([[0.,0.,0.],[2.,2.,4.]])))
    return InstructionShortcuts(planner, chunk), emitted


class _NullDeadline:
    def __enter__(self):return None
    def __exit__(self, *a):return False


def test_material_rejection_excludes_committed_prefix_without_disabling_collision():
    shortcuts, emitted = _fixture()
    full_region = shortcuts.chunk.homogeneity[0]
    assert shortcuts.retry_after_material_collision(full_region,MATERIAL_REASON,next_layer=3)
    retry = shortcuts.retry_regions[3]
    assert retry.first_layer == 3 and retry.last_layer == 8
    assert retry.source_record == full_region.record()
    assert shortcuts.chunk.homogeneity == [full_region]  # geometry reference unchanged
    assert emitted[-1][0][0] == 'shortcut_prefix_excluded'
    assert emitted[-1][1]['data']['excluded_layer_range'] == [1,2]


def test_unrelated_certificate_failures_never_skip_layers():
    shortcuts, emitted = _fixture()
    original = shortcuts.chunk.homogeneity[0]
    for reason in ['A repeated joint coordinate reaches its configured limit',
                   'The template changes its bed frame without a proven translation symmetry',
                   'No verified route closes the instruction cycle']:
        assert not shortcuts.retry_after_material_collision(original,reason,next_layer=3)
    assert shortcuts.retry_regions == {} and not emitted


def test_bounded_retries_preserve_mandatory_two_template_plus_two_copy_layers():
    shortcuts, emitted = _fixture()
    first = shortcuts.chunk.homogeneity[0]
    seen = []
    for start in (3,5,7,9):
        candidate = first if not seen else shortcuts.retry_regions[seen[-1]]
        result = shortcuts.retry_after_material_collision(candidate,MATERIAL_REASON,next_layer=start)
        if result:seen.append(start)
    assert seen == [3,5]
    assert len(emitted) == 2


def test_retry_enters_later_window_and_emits_bulk_only_for_unplanned_layers():
    shortcuts, emitted = _fixture()
    source = _PathSource([SimpleNamespace(layer=layer,role='wall',points=np.array([[0.,0.,layer*.4],
                                                                                 [1.,0.,layer*.4]]))
                          for layer in range(10)])
    cursor = PathCursor(source)
    planned, copied = [], []

    def certificate(count, height, region):
        if region.first_layer == 1:
            raise ValueError(MATERIAL_REASON)
        return object()

    def fake_bulk(count,height,certificate,path_block):
        copied.append(path_block.copy())
        return CopyResult([], [], path_block)

    with (patch('sn_slicer.affine_shortcut.try_block',return_value=None),
          patch.object(shortcuts,'_certify_cycle',side_effect=certificate),
          patch.object(shortcuts,'_copy_bulk',side_effect=fake_bulk)):
        for idx,path in cursor:
            mapped = SimpleNamespace(points=path.points,source_points=path.points,
                                     normals=np.tile([0.,0.,1.],(2,1)), volume_scales=np.ones(2))
            item = (idx,(path,mapped))
            result = shortcuts.try_copy(item,cursor)
            if result is not None:
                continue
            shortcuts.observe(idx,path,mapped)
            planned.append(path.layer)
    assert planned == [0,1,2,3,4,9]
    assert len(copied)==1
    block=copied[0]
    assert (block['first_layer'],block['last_layer']) == (5,8)
    assert block['region'] == shortcuts.chunk.homogeneity[0].record()  # resume match
    assert any(args[0]=='shortcut_prefix_excluded' for args,kw in emitted)
    assert not (set(range(5,9)) & set(planned))


def test_repeated_material_collision_never_drops_or_duplicates_layers():
    shortcuts, emitted = _fixture()
    source = _PathSource([SimpleNamespace(layer=i,role='wall',points=np.array([[0.,0.,i*.4],
                                                                               [1.,0.,i*.4]]))
                          for i in range(10)])
    cursor = PathCursor(source)
    planned, attempted = [], []
    def certificate(copies,height,region):
        attempted.append(region.first_layer)
        raise ValueError(MATERIAL_REASON)
    with (patch('sn_slicer.affine_shortcut.try_block',return_value=None),
          patch.object(shortcuts,'_certify_cycle',side_effect=certificate)):
        for idx,path in cursor:
            mapped = SimpleNamespace(points=path.points,source_points=path.points,
                                     normals=np.tile([0.,0.,1.],(2,1)),volume_scales=np.ones(2))
            assert shortcuts.try_copy((idx,(path,mapped)),cursor) is None
            shortcuts.observe(idx,path,mapped)
            planned.append(path.layer)
    assert planned == list(range(10))
    assert attempted == [1,3,5]
    assert len([1 for args,kw in emitted if args[0]=='shortcut_prefix_excluded']) == 2


def test_affine_candidate_retries_from_the_later_untouched_layer():
    shortcuts, emitted = _fixture()
    shortcuts.planner.kinematics.wrist_sequence = True
    shortcuts.planner.settings.instruction_shortcut_version = 6
    original = shortcuts.chunk.homogeneity[0]
    assert shortcuts.retry_after_material_collision(original,MATERIAL_REASON,next_layer=3)
    shortcuts.affine_attempted.add(1)
    paths = [SimpleNamespace(layer=i,role='wall',points=np.array([[0.,0.,i*.4],[1.,0.,i*.4]]))
             for i in range(3,6)]
    mapped = lambda p: SimpleNamespace(points=p.points,source_points=p.points)
    cursor = PathCursor(_PathSource([(p, mapped(p)) for p in paths]))
    current = next(cursor)
    from sn_slicer import affine_shortcut
    with patch('sn_slicer.affine_shortcut._prepare_candidate',side_effect=ValueError(MATERIAL_REASON)) as candidate:
        assert affine_shortcut.try_block(shortcuts,current,cursor) is None
    assert candidate.call_count == 1
    assert candidate.call_args.args[2].first_layer == 3
    # Speculative inspection must not consume accepted geometry on failure.
    assert [next(cursor)[1][0].layer,next(cursor)[1][0].layer] == [4,5]
    assert 5 in shortcuts.retry_regions
