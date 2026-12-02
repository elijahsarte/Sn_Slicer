"""Model-independent boundary, priority and endpoint regressions."""
from types import SimpleNamespace
from collections import Counter
import numpy as np
import trimesh
import pytest
from sn_slicer.config import Settings
from sn_slicer.homogeneity import homogeneous_regions, leading_region, covers_whole_chunk, merge_adoption
from sn_slicer.shortcut_discovery import ShortcutDiscovery
from sn_slicer.conventional import conventional_paths

class Audit:
    def checkpoint(self):pass
    def emit(self,*a,**kw):pass

def prism(height):
    m=trimesh.creation.box([8.,6.,height]);m.apply_translation([0.,0.,height/2]);return m

def config(**kw):
    return Settings(layer_height=.4, infill=1., hollow=False, fast_slicing=True, instruction_shortcut_version=7).model_copy(update=kw)

@pytest.mark.parametrize('height,last',[(4.,9),(4.00001,9),(3.99999,8),(4.4,10)])
def test_full_layer_intervals(height,last):
    r=leading_region(prism(height),config(),Audit());assert len(r)==1
    assert (r[0].first_layer,r[0].last_layer)==(1,last)

def test_whole_chunk_does_not_spawn_discovery():
    m=prism(4.);s=config();r=leading_region(m,s,Audit())
    chunk=SimpleNamespace(id='prism',mesh=m,homogeneity=r)
    assert covers_whole_chunk(chunk,s)
    with_discovery=ShortcutDiscovery([chunk],s,Audit())
    try:assert with_discovery.executor is None and not with_discovery.futures
    finally:with_discovery.close()

def test_secondary_discovery_retains_original_prefix_even_after_commit():
    m=prism(4.);s=config();r=leading_region(m,s,Audit());full=homogeneous_regions(m,s,Audit())
    assert merge_adoption(r,full,5)==r
    assert merge_adoption(r,full,5)[0] is r[0]

def test_exact_top_layer_and_real_partial_cap():
    for height,count in [(4.,10),(4.05,11),(3.99999,10)]:
        mesh=prism(height);s=config();r=leading_region(mesh,s,Audit())
        paths=list(conventional_paths(mesh,s,Audit(),centered_sections=True,homogeneous=r))
        assert set(p.layer for p in paths)==set(range(count))
        end=[p for p in paths if p.layer==count-1]
        if height==4.:
            assert all(p.thickness==.4 and np.all(p.points[:,2]==4.) for p in end)
        else:
            assert all(p.thickness<.4 and np.all(p.points[:,2]<height) for p in end)

def test_preserve_non_dense_and_legacy_boundaries():
    for s in (config(instruction_shortcut_version=6),config(infill=.8,solid_layers=1),config(hollow=True,hollow_cap_thickness=.4)):
        r=homogeneous_regions(prism(4.),s,Audit());assert not r or r[0].last_layer<9
