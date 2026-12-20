"""Stress 03, chunk-002 layout 3, preserved attachment in its source frame.

Trial 20261219T233128-a80b5c51 on .254, events 48 and 49. The two first
misses after tilted-parent checks retain all triangles from the parent
R-tree inside the search cube of half extent 3h + tolerance.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.field_substrate import _tilted_parent_support


@pytest.mark.parametrize('event',[48,49])
def test_actual_parent_miss_remains_rejected_even_with_grazing_contacts(event):
    with np.load(Path(__file__).parent/f'fixtures/stress03_parent_{event}_v255.npz') as z:
        faces = z['triangles']
        top,normal = z['top'],z['normal']
        height,tolerance = float(z['height']),float(z['tolerance'])
    assert faces.shape==(3,3,3)
    mesh=trimesh.Trimesh(faces.reshape(-1,3),np.arange(9).reshape(3,3),process=False)
    audit=SimpleNamespace(checkpoint=lambda:None)
    assert not _tilted_parent_support(top,normal,height,tolerance,mesh,audit)


@pytest.mark.parametrize('event,expected',[
    (169,False),(170,True),(171,False),
    (218,False),(219,True),(220,False),
    (268,True),(269,True),(270,True),
])
def test_rigid_chart_parent_misses(event,expected):
    """Stress 03 .253 run 20261219T232655-3e93bc7c, frames 0,1,2.

    All nine first misses on tilted retries. Each fixture contains the
    full local R-tree query in the proposal's actual chart coordinates.
    Event 171 had an empty query, so its mesh retains the nearest face
    outside the cube to exercise the real spatial index.
    """
    with np.load(Path(__file__).parent/f'fixtures/stress03_frame_{event}_v255.npz') as z:
        faces = z['triangles']
        top,normal = z['top'],z['normal']
        height,tolerance = float(z['height']),float(z['tolerance'])
    mesh = trimesh.Trimesh(faces.reshape(-1,3),np.arange(faces.size//3).reshape(-1,3),process=False)
    audit = SimpleNamespace(checkpoint=lambda:None)
    assert _tilted_parent_support(top,normal,height,tolerance,mesh,audit) is expected


@pytest.mark.parametrize('frame,event', [(0, 47), (1, 47), (2, 47), (2, 48), (2, 49)])
def test_next_miss_after_recovering_grazing_contact(frame, event):
    """First subsequent miss in each of the five improved .255 proposals.

    Frame runs 20261219T234552-e254cb3b, 20261219T234350-5b9192a7 and
    20261219T234211-68a6310e retain the same 49,293-cell source domain.
    """
    filename = f'stress03_followup_{frame}-{event}_v256.npz'
    with np.load(Path(__file__).parent / 'fixtures' / filename) as z:
        faces = z['triangles']
        top, normal = z['top'], z['normal']
        height, tolerance = float(z['height']), float(z['tolerance'])
    # Even the closest point on any face in the query cube is too far.
    closest = trimesh.triangles.closest_point(faces, np.tile(top, (len(faces), 1)))
    assert np.min(np.linalg.norm(closest - top, axis=1)) > 3 * height + tolerance
    mesh = trimesh.Trimesh(faces.reshape(-1, 3), np.arange(faces.size // 3).reshape(-1, 3),
                           process=False)
    audit = SimpleNamespace(checkpoint=lambda: None)
    assert not _tilted_parent_support(top, normal, height, tolerance, mesh, audit)
