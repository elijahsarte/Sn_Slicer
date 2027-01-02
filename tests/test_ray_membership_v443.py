"""Regression tests for thin near-axis parent membership (.443)."""
from types import SimpleNamespace

import numpy as np
import trimesh

from sn_slicer.proximity import closed_membership, ray_membership, surface_contacts


def test_ray_membership_matches_closed_membership_on_large_batch(monkeypatch):
    rng = np.random.default_rng(7)
    audit = SimpleNamespace(checkpoint=lambda: None)
    for mesh in (trimesh.creation.box(extents=(4., 3., 2.)),
                 trimesh.creation.icosphere(subdivisions=4)):
        lo, hi = mesh.bounds
        inside = rng.normal(size=(12, 3))
        inside /= np.linalg.norm(inside, axis=1)[:, None]
        inside *= 0.25
        outside = rng.uniform(lo - 1., hi + 1., size=(12, 3))
        # Surface points use exact contact, not ambiguous volume membership.
        probes = np.vstack((inside, outside, inside[:4]))
        expected = closed_membership(mesh, probes, audit)[0]
        np.testing.assert_array_equal(ray_membership(mesh, probes, audit), expected)
        assert surface_contacts(mesh, mesh.vertices[[0]], 0., audit.checkpoint,
                                inclusive=True)[0]

        original = mesh.contains
        monkeypatch.setattr(mesh, 'contains',
                            lambda points: (_ for _ in ()).throw(FloatingPointError()))
        fallback = closed_membership(mesh, probes, audit)[0]
        np.testing.assert_array_equal(ray_membership(mesh, probes, audit), fallback)
        monkeypatch.setattr(mesh, 'contains', original)
