"""Restricted views must not use siblings in horizontal contact caches."""
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.inplane_shortcut import _support_checked
from sn_slicer.support import MaterialSupport


@pytest.mark.parametrize('multiple', [False, True])
def test_sibling_footprints_do_not_supply_parent_contact(multiple):
    settings = Settings(layer_height=.4, line_width=.45)
    live = MaterialSupport(settings, None)
    up = np.array([0.,0.,1.])
    def add(x):
        live.add([x,-1.,.4], [x,1.,.4], up, .4)
    for x in (-5.,0.,5.):
        add(x)
    view = live.frozen()
    if multiple:
        view._bead_ranges = ((0,1),(2,3))
    else:
        view._bead_range = (0,1)
    add(10.)
    probes = np.array([[x,0.,.8] for x in (-5.,0.,5.,10.)])
    normals = np.tile(up,(4,1))
    np.testing.assert_array_equal(live.contacts(probes,normals,.4), [True]*4)
    np.testing.assert_array_equal(view.contacts(probes,normals,.4), [True,False,multiple,False])
    assert view.normal_proposals(probes[1], up, .4) == []
    planner = SimpleNamespace(deposition_support=view, settings=settings, audit=None)
    points = np.array([[0.,-.8,.8],[0.,.8,.8]])
    row = SimpleNamespace(points=points, thickness=.4, normal=up)
    with pytest.raises(PlanningError) as error:
        _support_checked(planner,row,points,normals[:2],'solid')
    assert error.value.code == 'UNSUPPORTED_DEPOSITION'
    assert 'closest_horizontal_bead' not in error.value.details
