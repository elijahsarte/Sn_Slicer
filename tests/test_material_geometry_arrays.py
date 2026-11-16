import numpy as np
import pytest
from sn_slicer.config import Settings
from sn_slicer.support import MaterialSupport


def add(s,index):
    s.add(np.array([index,0.,.4]),np.array([index+.3,.1,.4]),np.array([0.,0.,1.]),.4,.45)


def test_array_cache_preserves_geometry_order_repeated_ids_and_copy_isolation():
    s=MaterialSupport(Settings(),None)
    for i in range(19):add(s,i)
    ids=[17,0,3,17];values=s.geometry_arrays(ids)
    for column,array in enumerate(values):
        np.testing.assert_array_equal(array,np.array([s.beads[i][column] for i in ids]))
        array[:]=123.
    for column,array in enumerate(s.geometry_arrays(ids)):
        np.testing.assert_array_equal(array,np.array([s.beads[i][column] for i in ids]))


def test_cached_live_appends_and_capacity_growth_cannot_enter_frozen_foundation():
    s=MaterialSupport(Settings(),None)
    for i in range(63):add(s,i)
    original=s.geometry_arrays([0,62]);frozen=s.frozen()
    for i in range(63,199):add(s,i)
    live=s.geometry_arrays([0,62,63,198])
    for column in range(3):
        np.testing.assert_array_equal(live[column][:2],original[column])
        np.testing.assert_array_equal(frozen.geometry_arrays([0,62])[column],original[column])
    with pytest.raises(ValueError,match='prefix'):frozen.geometry_arrays([63])
    with pytest.raises(ValueError,match='prefix'):s.geometry_arrays([-1])
    with pytest.raises(ValueError,match='prefix'):s.geometry_arrays([199])
    assert s._geometry_cache is frozen._geometry_cache
    assert len(s._geometry_cache['arrays'][0])<2*len(s.beads)


def test_bulk_restore_translation_and_replaced_storage_rebuild_exact_values():
    s=MaterialSupport(Settings(),None);s.bulk_loading=True
    for i in range(7):add(s,i)
    s.finish_bulk_load();original=s.geometry_arrays(list(range(7)))
    s.copy_material(0,[1.])
    translated=s.geometry_arrays(list(range(7,14)))
    np.testing.assert_array_equal(translated[0],original[0]+[0.,0.,1.])
    np.testing.assert_array_equal(translated[1],original[1]);np.testing.assert_array_equal(translated[2],original[2])
    other=MaterialSupport(Settings(),None);add(other,600)
    s.beads=list(other.beads);s.finish_bulk_load()
    for col,array in enumerate(s.geometry_arrays([0])):np.testing.assert_array_equal(array[0],other.beads[0][col])
