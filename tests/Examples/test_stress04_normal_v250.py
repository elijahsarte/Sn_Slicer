"""Stress 04 .249 run 20261219T224811-1861c587, event 82.

chunk-003-chart-01, layout 2, strength .25 gradient_local_untangling.
Probe 20261219T224847-4095cb25 retained the 12 cells incident on
vertex 953 and a separate convex-combination witness for this chart.
"""
from pathlib import Path
import numpy as np
from sn_slicer.field_normals import coherent_vertex_normals


def test_nonfolding_candidate_has_conflicting_incident_normals():
    with np.load(Path(__file__).parent/'fixtures/stress04_normal_v250.npz') as data:
        normals = data['normals']
        w = data['dual']
        assert len(normals)==12 and np.all(w>=0.)
        np.testing.assert_allclose(w.sum(),1.)
        assert np.linalg.norm(w@normals)<1e-12
        _,stats = coherent_vertex_normals(data['vertices'],data['cells'],normals,data['weights'])
        center = int(np.flatnonzero(data['vertex_ids']==953)[0])
        assert center in stats['unresolved_vertices']
        witness = next(row for row in stats['forward_conflicts'] if row['vertex']==center)
        ids = np.asarray(witness['cells'])
        assert all(center in cell for cell in data['cells'][ids])
        weights = np.asarray(witness['weights'])
        assert np.all(weights>0.)
        np.testing.assert_allclose(weights.sum(),1.)
        assert np.linalg.norm(weights@normals[ids]) <= witness['cosine_upper_bound'] < 1e-6
