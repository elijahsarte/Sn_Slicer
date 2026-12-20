"""Stress 04 .255 run 20261219T233950-a2128c9d, chunk 003 before event 2469."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _tilted_parent_support


def cases():
    # Replay of the original chunk and its rigid chart transforms checked
    # every nearest-surface distance to 1e-8 mm before retaining cube faces.
    with np.load(Path(__file__).parent / 'fixtures/stress04_parent_v259.npz') as data:
        rows, faces = data['rows'], data['faces']
    assert len(rows) == 50
    start = 0
    for row in rows:
        stop = start + int(row[1])
        yield pytest.param(row[2:5], row[5:8], row[8], row[9], faces[start:stop], id=str(int(row[0])))
        start = stop
    assert start == len(faces)


@pytest.mark.parametrize('top,normal,height,tolerance,faces', list(cases()))
def test_first_miss_on_tilted_parent_retry(top, normal, height, tolerance, faces):
    if len(faces):
        mesh = trimesh.Trimesh(faces.reshape(-1, 3), np.arange(faces.size // 3).reshape(-1, 3),
                               process=False)
    else:
        # An empty recorded broad-phase result needs no artificial face.
        mesh = SimpleNamespace(triangles=faces, triangles_tree=SimpleNamespace(intersection=lambda bounds: ()))
    audit = SimpleNamespace(checkpoint=lambda: None)
    assert not _tilted_parent_support(top, normal, height, tolerance, mesh, audit)
