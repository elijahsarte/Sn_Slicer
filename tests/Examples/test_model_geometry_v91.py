"""Small source-derived model regressions; no STL archive or full slice required.

Fixtures preserve original local surface triangles and horizontal contour
chains at documented heights. Manifest golden outputs were generated with
revision 2026-11-25.90 before the performance changes, not invented labels.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sn_slicer.contours import classify_contour
from sn_slicer.math3d import build_alignment_vectors, unit
from sn_slicer.quality import deposition_height

ROOT=Path(__file__).resolve().parents[1]/'fixtures'/'model_sections_v91'
MODELS=json.loads((ROOT/'manifest.json').read_text())
CASES=[(m,r,v) for m in MODELS for r in m['rings'] for v in r['variants']]

@pytest.mark.parametrize('model,ring,variant',CASES,ids=[f"{m['source'].removeprefix('examples/')}-{r['key']}-{v['tolerance']}-{v['smoothing']}" for m,r,v in CASES])
def test_recorded_local_contour_mode(model,ring,variant):
    with np.load(ROOT/model['fixture'],allow_pickle=False) as f: xy=f[ring['key']]
    assert len(xy)==ring['vertices']
    actual=classify_contour(xy,tolerance=variant['tolerance'],smoothing=variant['smoothing'])
    assert actual.curved==variant['curved']
    assert actual.confidence==pytest.approx(variant['confidence'],abs=1e-12)
    assert hashlib.sha256(actual.segment_rotary.tobytes()).hexdigest()==variant['mode_sha256']
    for k,v in variant['evidence'].items():
        if isinstance(v,float):assert actual.evidence[k]==pytest.approx(v,rel=1e-10,abs=1e-10)
        else:assert actual.evidence[k]==v


@pytest.mark.parametrize('model',MODELS,ids=[m['source'].removeprefix('examples/') for m in MODELS])
@pytest.mark.parametrize('cap',[0.,25.,90.,180.])
def test_source_triangle_normals_alignment(model,cap):
    with np.load(ROOT/model['fixture'],allow_pickle=False) as f: tri=f['triangles']
    n=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
    rotation=build_alignment_vectors(n,cap)
    aligned=Rotation.from_rotvec(rotation).apply(n)
    expected=np.maximum(0,np.arccos(np.clip(n[:,2],-1,1))-np.deg2rad(cap))
    actual=np.arctan2(np.linalg.norm(aligned[:,:2],axis=1),aligned[:,2])
    np.testing.assert_allclose(actual,expected,atol=3e-8)
    np.testing.assert_allclose(np.linalg.norm(aligned,axis=1),1.,atol=1e-12)


@pytest.mark.parametrize('model',MODELS,ids=[m['source'].removeprefix('examples/') for m in MODELS])
def test_model_facet_grazing_and_reversed_height_are_soft(model):
    with np.load(ROOT/model['fixture'],allow_pickle=False) as f: tri=f['triangles']
    n=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])); angles=np.degrees(np.arccos(np.clip(n[:,2],-1,1)))
    result=np.array([deposition_height(.3,a) for a in angles]);reversed_result=np.array([deposition_height(.3,180-a) for a in angles])
    assert np.isfinite(result).all()
    assert np.all(result>=.3-1e-12) and np.all(result<=.9+1e-12)
    np.testing.assert_allclose(result,reversed_result,atol=1e-12)


def _model(name):
    return next(m for m in MODELS if m['source']==name)


@pytest.mark.parametrize('name,rotary,sharp',[('examples/cube.stl',False,4),('examples/cylinder.stl',True,0)])
@pytest.mark.parametrize('ring_index',[0,1,2])
def test_basic_models_preserve_design_intent_and_circle_certificate(name,rotary,sharp,ring_index):
    from sn_slicer.circle_path import fit_circle
    m=_model(name);r=m['rings'][ring_index]
    with np.load(ROOT/m['fixture'],allow_pickle=False) as f: xy=f[r['key']]
    result=classify_contour(xy,tolerance=.035)
    assert result.segment_rotary.tolist()==[rotary]*(len(xy)-1)
    assert result.evidence['sharp_corners']==sharp
    xyz=np.c_[xy,np.full(len(xy),r['height'])]; fitted=fit_circle(xyz,.035,.01)
    if not rotary:assert fitted is None
    else:
        anchors,certificate=fitted
        assert certificate['radius']==pytest.approx(8.,abs=.01)
        assert certificate['fit_error_mm']<=.035
        np.testing.assert_array_equal(anchors[0],anchors[-1])


@pytest.mark.parametrize('smoothing',[False,True])
def test_stress06_gear_teeth_not_smoothed_into_rotary_bore(smoothing):
    m=_model('examples/stress_15/06.stl')
    with np.load(ROOT/m['fixture'],allow_pickle=False) as f:
        outer,bore=f['ring4'],f['ring5']
    gear=classify_contour(outer,tolerance=.035,smoothing=smoothing)
    hole=classify_contour(bore,tolerance=.035,smoothing=smoothing)
    assert gear.evidence['sharp_corners']>=60 and not gear.segment_rotary.any()
    assert hole.segment_rotary.all()


@pytest.mark.parametrize('ring_index',[0,2,4])
def test_stress12_nested_shells_preserve_distinct_rotary_radii(ring_index):
    from sn_slicer.circle_path import fit_circle
    m=_model('examples/stress_15/12.stl');results=[]
    with np.load(ROOT/m['fixture'],allow_pickle=False) as f:
        for i in (ring_index,ring_index+1):
            r=m['rings'][i];xy=f[r['key']];xyz=np.c_[xy,np.full(len(xy),r['height'])]
            assert classify_contour(xy,tolerance=.035).segment_rotary.all()
            results.append(fit_circle(xyz,.035,.01)[1])
    assert results[0]['radius']-results[1]['radius']==pytest.approx(1.8,abs=.01)
    np.testing.assert_allclose(results[0]['center'],results[1]['center'],atol=.01)


@pytest.mark.parametrize('model',MODELS,ids=[m['source'].removeprefix('examples/') for m in MODELS])
@pytest.mark.parametrize('tolerance',[.0001,.035,.3])
def test_local_surface_contact_matches_exhaustive_triangles(model,tolerance):
    """The local AABB adapter exercises the actual production narrow phase.

    No R-tree dependency is required for these small patches; the existing
    test_bounded_proximity.py suite exercises the real R-tree integration.
    """
    from sn_slicer.proximity import surface_contacts
    from trimesh.triangles import closest_point
    with np.load(ROOT/model['fixture'],allow_pickle=False) as f: tri=f['triangles']
    n=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]));centers=tri.mean(axis=1)
    samples=np.concatenate([centers+n*tolerance*k for k in (0.,.25,2.,-2.)]+[tri[:,0]])
    class LocalPatch:
        faces=np.arange(len(tri)); triangles=tri
        bounds=np.stack([tri.min(axis=(0,1)),tri.max(axis=(0,1))]);triangles_tree=None
        def intersection(self,box):
            box=np.asarray(box);return iter(np.flatnonzero(np.all(tri.max(axis=1)>=box[:3],axis=1)&np.all(tri.min(axis=1)<=box[3:],axis=1)))
    mesh=LocalPatch();mesh.triangles_tree=mesh
    expected=[]
    for point in samples:
        p=closest_point(tri,np.broadcast_to(point,(len(tri),3)))
        delta=p-point;expected.append(np.any(np.einsum('ij,ij->i',delta,delta)<tolerance*tolerance))
    np.testing.assert_array_equal(surface_contacts(mesh,samples,tolerance),expected)
