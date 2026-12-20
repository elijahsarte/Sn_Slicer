"""Only the optional retry may relabel vertices, and only within its slot."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial import Delaunay

from sn_slicer import meshing
from sn_slicer.config import Settings


@pytest.mark.parametrize("decline", ["rank", "timeout", "error"])
def test_spatial_retry_keeps_facets_holes_and_normalized_fallback(tmp_path, monkeypatch, decline):
    mesh = trimesh.creation.box()
    vertices = np.asarray(mesh.vertices)
    cells = Delaunay(vertices).simplices
    sliver = np.array([[.1,.1,.1], [.2,.1,.1], [.1,.2,.1], [.11,.11,np.nextafter(.1,1.)]])
    holes = np.array([[.2, .3, .4]])
    monkeypatch.setattr(meshing, 'closed_void_points', lambda *args: holes)
    now = [0.]
    monkeypatch.setattr(meshing, 'time', SimpleNamespace(monotonic=lambda: now[0],
                        sleep=lambda dt: now.__setitem__(0, now[0]+dt)))
    calls = []

    class Worker:
        def __init__(self, command, **kwargs):
            folder = Path(kwargs['cwd'])
            calls.append(command[-1])
            with np.load(folder / 'input.npz') as sent:
                np.testing.assert_array_equal(sent['holes'], holes)
                np.testing.assert_array_equal(sent['vertices'][sent['faces']], mesh.triangles)
                expected = vertices[np.lexsort(vertices.T)] if len(calls) == 2 else vertices
                np.testing.assert_array_equal(sent['vertices'], expected)
            self.returncode = 0
            result = dict(status='ok')
            if len(calls) == 2 and decline == 'timeout':
                self.returncode = None
                return
            if len(calls) == 2 and decline == 'error':
                result = dict(status='error', message='Rejected extra proposal')
            elif len(calls) <= 2:
                np.savez(folder/'output.npz', points=np.vstack((vertices, sliver)),
                         cells=np.vstack((cells, np.arange(8, 12))))
            else:
                np.savez(folder/'output.npz', points=vertices, cells=cells)
            (folder/'response.json').write_text(json.dumps(result))

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -9

        def wait(self, timeout):
            return self.returncode

    monkeypatch.setattr(meshing.subprocess, 'Popen', Worker)
    audit = SimpleNamespace(directory=tmp_path, emit=lambda *a, **kw: None, checkpoint=lambda: None)
    allowance = meshing.MeshingAllowance(40.)
    allowance.variant_slots = 2
    allowance.quality_overflowed = True
    points, result = meshing.tetrahedralize_variant(mesh, Settings(), audit, (0,1,2), allowance)
    assert calls == ['unrefined', 'unrefined', 'normalized-quality']
    assert allowance[0] == (30. if decline == 'timeout' else 40.)
    np.testing.assert_array_equal(points, vertices)
    np.testing.assert_array_equal(result, cells)
    if decline == "rank":
        reports = list(tmp_path.glob("tetgen-ill-conditioned-*.npz"))
        assert len(reports) == 2
        expected = vertices[np.lexsort(vertices.T)]
        for filename in reports:
            with np.load(filename) as saved:
                if np.array_equal(saved['vertices'], expected):
                    np.testing.assert_array_equal(saved['vertices'][saved['faces']], mesh.triangles)
                    np.testing.assert_array_equal(saved['holes'], holes)
                    break
        else:
            pytest.fail('Missing the exact reindexed worker input')
