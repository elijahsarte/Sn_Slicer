from types import SimpleNamespace

import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.proximity import indexed_parent


def test_complete_index_is_kept():
    parent = SimpleNamespace(faces=range(5), triangles_tree=range(5))
    assert indexed_parent(parent) is parent


@pytest.mark.parametrize('count', [0, 4, 6])
def test_partial_or_oversized_index_rechecked_and_declined(count):
    def copy(*, include_cache, include_visual):
        assert not include_cache and not include_visual
        return SimpleNamespace(faces=range(5), triangles_tree=range(4))

    parent = SimpleNamespace(faces=range(5), triangles_tree=range(count), copy=copy)
    with pytest.raises(PlanningError) as failure:
        indexed_parent(parent)
    assert failure.value.code == 'FIELD_DOMAIN_RECOVERY'
    assert failure.value.details['kinematics_evaluated'] is False
    assert failure.value.details['machine_printability'] == 'undetermined'
