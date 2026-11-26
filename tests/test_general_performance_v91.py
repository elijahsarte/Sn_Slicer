"""General equivalence and work-elimination checks (no full slicing)."""
import hashlib
import numpy as np
import pytest
from shapely.geometry import Point
from sn_slicer import contours
from sn_slicer.proximity import surface_contacts
from sn_slicer.normal_conditioning import incident_cell_index
from sn_slicer.field_normals import coherent_vertex_normals


def scalar_projection(line, points):
    return np.array([line.project(p) for p in points])


def mixed_curve(n=100):
    t=np.linspace(0,np.pi,n)
    return np.vstack(([-12.,0.],np.column_stack((8*np.cos(t[::-1]),8*np.sin(t[::-1]))),[12.,0.],[12.,-4.],[-12.,-4.],[-12.,0.]))


@pytest.mark.parametrize('n',[20,100,800,8200])
@pytest.mark.parametrize('smoothing',[True,False])
def test_vector_projection_matches_scalar_geos(monkeypatch,n,smoothing):
    xy=mixed_curve(n)
    actual=contours.classify_contour(xy,smoothing=smoothing)
    monkeypatch.setattr(contours,'line_locate_point',scalar_projection)
    expected=contours.classify_contour(xy,smoothing=smoothing)
    np.testing.assert_array_equal(actual.segment_rotary,expected.segment_rotary)
    np.testing.assert_array_equal(actual.turns,expected.turns)
    assert actual.evidence==expected.evidence
    assert actual.segment_rotary.any() and not actual.segment_rotary.all()


@pytest.mark.parametrize('curve',[False,True])
def test_homogeneous_contours_do_not_project(monkeypatch,curve):
    theta=np.linspace(0,2*np.pi,5001)
    xy=np.column_stack((10*np.cos(theta),10*np.sin(theta))) if curve else np.array([[0,0],[10,0],[10,10],[0,10],[0,0]])
    monkeypatch.setattr(contours,'line_locate_point',lambda *a:pytest.fail('homogeneous contour must not project'))
    result=contours.classify_contour(xy)
    assert result.segment_rotary.tolist()==[curve]*(len(xy)-1)


@pytest.mark.parametrize('inclusive',[True,False])
def test_all_distant_points_never_construct_triangle_index(inclusive):
    class BoundsOnly:
        faces=[0]
        bounds=np.array([[0.,0.,0.],[1.,1.,1.]])
        @property
        def triangles(self):pytest.fail('unnecessary triangle materialization')
        @property
        def triangles_tree(self):pytest.fail('unnecessary tree construction')
    assert not surface_contacts(BoundsOnly(),np.full((40000,3),50.),.01,inclusive=inclusive).any()


def test_strict_zero_tolerance_never_constructs_geometry():
    class NoGeometry:
        faces=[0]
        @property
        def bounds(self):pytest.fail('strict zero has no possible hits')
    assert not surface_contacts(NoGeometry(),[[0.,0.,0.]],0).any()


@pytest.mark.parametrize('seed',[0,1,3,23,93])
def test_incident_index_matches_original_scan_with_duplicates_and_unused_vertices(seed):
    rng=np.random.default_rng(seed);cells=rng.integers(0,100,(300,4));order,offsets=incident_cell_index(cells,120)
    for vertex in range(120):
        actual=np.unique(order[offsets[vertex]:offsets[vertex+1]])
        np.testing.assert_array_equal(actual,np.flatnonzero(np.any(cells==vertex,axis=1)))


def test_cone_solver_reuses_one_incidence_for_both_passes(monkeypatch):
    import sn_slicer.field_normals as fn
    import sn_slicer.normal_conditioning as nc
    calls=[]; original=fn.incident_cell_index
    def count(*a):
        calls.append(1);return original(*a)
    monkeypatch.setattr(fn,'incident_cell_index',count)
    monkeypatch.setattr(nc,'incident_cell_index',lambda *a:pytest.fail('index already built'))
    cells=np.array([[0,1,2,3],[0,1,2,4]])
    normals=np.array([[1.,0,0],[-.2,1,0]]);normals/=np.linalg.norm(normals,axis=1)[:,None]
    _,stats=coherent_vertex_normals(np.zeros((5,3)),cells,normals,np.array([100.,1.]))
    assert not stats['unresolved_vertices'] and calls==[1]


def test_import_digest_is_identical_without_reading_whole_file(monkeypatch,tmp_path):
    import trimesh
    from pathlib import Path
    from sn_slicer.geometry import load_document
    path=tmp_path/'box.stl';trimesh.creation.box().export(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(Path,'read_bytes',lambda *a:pytest.fail('digest must stream'))
    assert load_document(path).digest==digest
