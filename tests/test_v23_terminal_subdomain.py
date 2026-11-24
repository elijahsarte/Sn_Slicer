from types import SimpleNamespace
import numpy as np
import trimesh
import importlib.util
import pytest
from sn_slicer.config import Settings
from sn_slicer.homogeneity import homogeneous_regions
from sn_slicer.subdomain_split import terminal_prism_cut

class Audit:
    def checkpoint(self):pass
    def emit(self,*args,**kwargs):pass

def test_general_constant_section_terminal_candidate():
    settings=Settings(layer_height=.4)
    mesh=trimesh.creation.box(extents=[5,4,8]);mesh.apply_translation([0,0,4])
    regions=homogeneous_regions(mesh,settings,Audit())
    assert regions
    selected=terminal_prism_cut(regions,mesh.bounds[:,2],np.array([[0,0,0.]]),settings.layer_height,1e-6)
    # A complete homogeneous domain is NOT an attached terminal subdomain
    # with a meaningful nonhomogeneous predecessor. It has no reason to split.
    assert selected is None

    # The same exact geometry interval at the tip of a more complex domain
    # yields a candidate without making assumptions about polygon shape.
    region=SimpleNamespace(bottom=7.,top=14.)
    selected=terminal_prism_cut([region],(0,14),np.array([[0,0,0.],[2,1,.1]]),.4,1e-6)
    assert selected is not None
    found,cut=selected
    assert found is region
    assert 7.<cut<14.
    assert terminal_prism_cut([region],(0,16),np.array([[0,0,0.]]),.4,1e-6) is None
    assert terminal_prism_cut([region],(0,14),np.array([[0,0,8.]]),.4,1e-6) is None


@pytest.mark.skipif(importlib.util.find_spec("manifold3d") is None,
                    reason="Native double-precision mesh booleans unavailable")
def test_terminal_partition_preserves_parent_dependency_and_planar_cap(monkeypatch):
    """Integration test of staged attachments with an exact volumetric cut stub.

    Geometry proofs are provided by the Boolean engine in production; this
    test isolates the scheduler/coordinate-frame contract without that native
    geometry dependency.
    """
    from sn_slicer.chunks import Chunk
    from sn_slicer.core_staging import stage_supported_cores
    import sn_slicer.core_staging as staging
    import sn_slicer.preparation as prep
    import sn_slicer.homogeneity as homogeneity

    settings=Settings(layer_height=.4,max_chunk_depth=3,minimum_chunk_volume=1.)
    root=trimesh.creation.box([6,6,4]);root.apply_translation([0,0,2])
    branch=trimesh.creation.box([2,2,12]);branch.apply_translation([0,0,6])
    t=np.eye(4);t[0,3]=3.
    support=branch.vertices[np.isclose(branch.vertices[:,2],0.)]
    parts=[Chunk('base',root,np.eye(4)),Chunk('branch',branch,t,'base',support,1)]

    monkeypatch.setattr(staging,'_unsupported',lambda *a,**k:False)
    monkeypatch.setattr(prep,'classify_chunk',lambda node,settings:{'field':node.id=='branch'})
    monkeypatch.setattr(homogeneity,'homogeneous_regions',lambda *a,**k:[SimpleNamespace(bottom=7.,top=12.)])

    def geometric_partition(inputs,operation):
        original,slab=inputs
        bottom,top=original.bounds[:,2]
        cut=slab.bounds[1,2]
        lo,hi=(bottom,cut) if operation=='intersection' else (cut,top)
        shape=trimesh.creation.box([*original.extents[:2],hi-lo])
        shape.apply_translation([*original.bounds.mean(axis=0)[:2],(lo+hi)/2])
        return shape
    monkeypatch.setattr(staging,'boolean',geometric_partition)

    result=stage_supported_cores(parts,settings,Audit())
    assert [c.source_id for c in result]==['base','branch','branch']
    assert result[1].parent==result[0].id
    assert result[2].parent==result[1].id
    assert result[2].internal_bottom is True
    assert len(result[2].support_points)>=3
    assert np.isclose(sum(c.mesh.volume for c in result),sum(c.mesh.volume for c in parts))
    assert np.allclose(result[2].to_part[:3,:3],t[:3,:3])
    assert np.allclose(result[2].to_part[:3,3],t[:3,3]+[0,0,7.4])
