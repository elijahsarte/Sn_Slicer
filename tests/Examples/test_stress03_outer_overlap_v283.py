"""Stress 03 .283 run 20261220T064947-82b9e111, events 459 and 691.

Chunk 002, higher rejoining layout 1, piece 01, frame 2, second cyclic
mesh. Fixture rebuilt in v363 from the volume-weighted gradient candidate
at strength 1/64. The v365 control reuses the same cyclic domain in frame
15 with strength 2. Both fixtures start after deformation, before support.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.chunks import _support_transition
from sn_slicer.config import Settings
from sn_slicer.field import _TetrahedralBoundary
from sn_slicer.field_substrate import parent_witness


@pytest.mark.parametrize('case, minimum_ratio, minimum_cosine', [
    ('overlap', .9838207677981149, .999783015096157),
    ('supported', .06244459654846545, .5043226816459294),
])
def test_outer_gradient_requires_actual_parent_overlap(case, minimum_ratio, minimum_cosine):
    pv = pytest.importorskip('pyvista')
    pytest.importorskip('rtree')
    with np.load(Path(__file__).parent / f'fixtures/stress03_outer_{case}_v283.npz') as data:
        x, cells, warped, normals, matrix = (data[k] for k in ('x', 'c', 'w', 'n', 'matrix'))
        parent = trimesh.Trimesh(data['parent_v'], data['parent_f'], process=False)
        settings = Settings.model_validate_json(str(data['settings']))
    assert len(cells) == 5343
    old = (x[cells[:, 1:]] - x[cells[:, 0, None]]).transpose(0, 2, 1)
    new = (warped[cells[:, 1:]] - warped[cells[:, 0, None]]).transpose(0, 2, 1)
    ratios = np.linalg.det(new) / np.linalg.det(old)
    assert ratios.min() == pytest.approx(minimum_ratio)
    inverse = np.linalg.inv(new)
    jacobians = old @ inverse
    gradient = np.linalg.solve(jacobians.transpose(0, 2, 1),
                               np.broadcast_to([[[0.], [0.], [1.]]], (len(cells), 3, 1)))[..., 0]
    unit = gradient / np.linalg.norm(gradient, axis=1)[:, None]
    forward = np.einsum('ij,ikj->ik', unit, normals[cells])
    assert forward.min() == pytest.approx(minimum_cosine)
    grid = pv.UnstructuredGrid(np.c_[np.full(len(cells), 4), cells].ravel(),
                               np.full(len(cells), int(pv.CellType.TETRA), dtype=np.uint8), x)
    surface = _TetrahedralBoundary(grid).mesh(warped)
    diagnostics = {}
    witness = parent_witness(warped, x, cells, jacobians, normals, parent, settings,
                             SimpleNamespace(checkpoint=lambda: None), diagnostics,
                             cell_inverse=inverse, build_gradient=gradient, chart_to_chunk=matrix)
    transition = _support_transition(surface, settings, initial_bed=False,
                                     extra_support=witness, diagnostics=diagnostics)
    if case == 'supported':
        assert transition is None
        assert 'first_parent_miss' not in diagnostics
        return
    assert transition is not None
    assert transition[0] == pytest.approx(26.748907421807143)
    assert diagnostics['parent_contact_tested']
    assert diagnostics['section_z_mm'] == pytest.approx(27.14890742180714)
    assert diagnostics['excess_area_mm2'] == pytest.approx(.21077883473710252, abs=1e-8)
    assert diagnostics['excess_area_mm2'] > settings.line_width**2
    miss = diagnostics['first_parent_miss']
    assert miss['nearest_surface_distance_mm'] == pytest.approx(35.73126528947732)
