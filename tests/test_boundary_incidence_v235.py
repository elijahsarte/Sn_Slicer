import trimesh
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.meshing import _check_boundary_incidence


def test_exact_shared_edge_differs_from_corner_or_near_miss():
    cube = trimesh.creation.box()
    for offset in [(1.,1.,1.), (1.,1.0000000001,0.)]:
        _check_boundary_incidence(trimesh.util.concatenate(
            [cube, cube.copy().apply_translation(offset)]))
    touching = trimesh.util.concatenate([cube, cube.copy().apply_translation((1.,1.,0.))])
    with pytest.raises(PlanningError) as error:
        _check_boundary_incidence(touching)
    assert error.value.details['overloaded_edges'] == 1
    assert error.value.details['maximum_incidence'] == 4
