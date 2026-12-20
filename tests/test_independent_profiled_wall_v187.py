"""Synthetic private material prefix for surviving complete-wall proof tests."""
from types import SimpleNamespace
import numpy as np

from sn_slicer.config import Settings
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.independent_wall import try_independent_wall
from test_deposition_recovery_v130 import owner


def setup_case(points):
    planner = owner()
    planner.settings = Settings()
    planner.kinematics = SimpleNamespace(forward=lambda q: SimpleNamespace(q=q))
    planner.world.has_material_geometry = lambda: True
    planner.world.assumed_solids = []
    planner._context = {}
    planner._field_active = True
    planner._curve = None
    planner._path_index = 0
    normals = np.tile([0.,1.,0.], (len(points),1))
    path = PathSegment(points, 1, 'wall', .2, thickness=.2)
    mapped = MappedPath(points.copy(), normals, np.ones(len(points)), points.copy(), np.ones(len(points)))
    return planner, path, mapped, normals, np.arange(1,len(points))


def test_duplicate_marker_cannot_be_skipped_by_stroke_proposal():
    points = np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,0.],[1.,0.,1.],[0.,0.,0.]])
    p, path, mapped, normals, _ = setup_case(points)
    assert not try_independent_wall(p,path,mapped,points,normals,np.array([1,3,4]),
                                    np.zeros(3,bool),np.ones(4),.2)
    assert p.plan.instructions == ['old']
