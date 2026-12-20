"""Section-local reuse must preserve inverse order and tilted diagnostics."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from sn_slicer import field_substrate as support
from sn_slicer.config import Settings


def make_check(monkeypatch, *, tilt=False, floating=False):
    vertices = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
    parent = trimesh.creation.box(extents=[4., 4., .2])
    parent.apply_translation([0., 0., -1.1 if floating else -.1])
    rows = []
    original = support.LayerSpacing.height

    def trace(self, point, normal, source, thickness):
        rows.append(source.tobytes())
        return original(self, point, normal, source, thickness)

    monkeypatch.setattr(support.LayerSpacing, 'height', trace)
    diagnostics = {}
    check = support.parent_witness(
        vertices, vertices, np.array([[0, 1, 2, 3]]), np.eye(3)[None],
        np.tile([0., 0., 1.], (4, 1)), parent, Settings(layer_height=.4),
        SimpleNamespace(checkpoint=lambda: None), diagnostics, allow_tilt=tilt)
    return check, rows, diagnostics


def test_reuse_is_exact_and_confined_to_one_section(monkeypatch):
    check, rows, _ = make_check(monkeypatch)
    area = box(.125, .125, .25, .25)
    assert check(.4, .4, area)
    assert len(rows) == len(set(rows)) == 4
    assert not check(.4, .2, area)
    assert rows[:4] == rows[4:]


def test_tilted_witness_multiplicity(monkeypatch):
    check, rows, diagnostics = make_check(monkeypatch, tilt=True, floating=True)
    monkeypatch.setattr(support, '_tilted_parent_support', lambda *args: True)
    assert check(.4, .4, box(.125, .125, .25, .25))
    assert diagnostics == {'tilted_parent_witnesses': 8}
    assert len(rows) == 8


@pytest.mark.parametrize('failure_block', [0, 1])
def test_inverse_failure_preserves_earlier_contact_diagnostics(monkeypatch, failure_block):
    check, _, diagnostics = make_check(monkeypatch, floating=True)
    inverse = support._parent_inverse_rows
    blocks = []

    def interrupt(tree, matrix, base, points):
        blocks.append(len(points))
        for index, match in enumerate(inverse(tree, matrix, base, points)):
            yield None if len(blocks) == failure_block + 1 and index == 1 else match

    monkeypatch.setattr(support, '_parent_inverse_rows', interrupt)
    assert not check(.4, .4, box(.125, .125, .8, .8))
    assert blocks == [16]
    assert ('first_parent_miss' in diagnostics) == bool(failure_block)


def test_single_ulp_apart_remains_distinct(monkeypatch):
    check, rows, _ = make_check(monkeypatch)
    assert check(.4, .4, box(.125, .125, np.nextafter(.125, 1.), .25))
    assert len(set(rows)) == 4
