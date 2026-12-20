"""A numerical partition offset must still pass all physical cut gates."""
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer import chunks
from sn_slicer.config import Settings


@pytest.mark.parametrize('fault', [None,'volume','gap','lost_parent'])
def test_offset_partition_rechecks_original_support_and_both_volumes(monkeypatch, fault):
    source = trimesh.creation.box([8.,4.,4.])
    core = trimesh.creation.box([4.,4.,4.]).apply_translation([-2.,0.,0.])
    other = trimesh.creation.box([4.,4.,4.]).apply_translation([2.,0.,0.])
    support = np.array([[-4.,0.,0.]])
    if fault == 'gap':
        other.apply_translation([.01,0.,0.])
    elif fault == 'volume':
        other.apply_scale(.9)
        # Scaling around the global origin retains the interface at x=0.
    elif fault == 'lost_parent':
        support = np.array([[4.,0.,0.]])
    def cut(mesh, footprint, height, skin):
        assert mesh is source and skin == 1e-5
        return core,other
    monkeypatch.setattr(chunks,'_partition_cut',cut)
    result = chunks._certified_partition(source,None,0.,support,Settings(),
                                          SimpleNamespace(checkpoint=lambda:None),1e-5)
    assert (result is not None) == (fault is None)
