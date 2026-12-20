"""A floating quotient must not create an empty or reversed last layer."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import chunks
from sn_slicer.config import Settings
from sn_slicer.conventional import conventional_paths


def slab(height):
    mesh = trimesh.creation.box((4.,4.,height))
    mesh.apply_translation([0.,0.,height/2])
    return mesh


@pytest.mark.parametrize('extra',[0.,5e-7])
@pytest.mark.parametrize('centered',[False,True])
def test_terminal_paths_have_positive_thickness_and_increasing_top(extra,centered):
    settings = Settings(layer_height=.4,fast_slicing=False,adaptive_gap_fill=False,hollow=False)
    mesh = slab(3*settings.layer_height+extra)
    audit = SimpleNamespace(checkpoint=lambda:None,emit=lambda *args,**kwargs:None)
    paths = list(conventional_paths(mesh,settings,audit,centered_sections=centered))
    layers = {path.layer:(path.height,path.thickness) for path in paths}
    assert list(layers)==list(range(4 if extra else 3))
    tops,thicknesses = np.array(list(layers.values())).T
    assert np.all(np.diff(tops)>0)
    assert np.all(thicknesses>0)
    assert sum(thicknesses)==pytest.approx(mesh.extents[2],abs=1e-13)


@pytest.mark.parametrize('extra',[0.,5e-7])
def test_support_planes_are_distinct_and_ordered(monkeypatch,extra):
    sampled = []
    original = chunks.HorizontalSections
    def track(mesh):
        read = original(mesh)
        def section(z):
            sampled.append(z)
            return read(z)
        return section
    monkeypatch.setattr(chunks,'HorizontalSections',track)
    assert chunks._support_transition(slab(3*.4+extra),Settings(layer_height=.4)) is None
    assert len(sampled)==(5 if extra else 4)
    assert np.all(np.diff(sampled)>0)


def test_large_translation_uses_representable_interior_plane_or_fails_closed():
    from sn_slicer.audit import PlanningError
    from sn_slicer.homogeneity import layer_planes
    low = 1e12
    count,cap = layer_planes(low,low+1.,.25,1e-6)
    assert count==4 and low+.75<cap<low+1.
    with pytest.raises(PlanningError) as failure:
        layer_planes(low,np.nextafter(low,np.inf),.25,1e-6)
    assert failure.value.code=='LAYER_PLANE_PRECISION'
    assert failure.value.details['machine_printability']=='undetermined'
