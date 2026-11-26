"""Regression extracted from the recorded v90 prepared wall, not a model-specific algorithm."""
import json
from pathlib import Path
import numpy as np
from sn_slicer.conventional import PathSegment
from sn_slicer.field import MappedPath
from sn_slicer.path_arrival import reversed_open_path,closed_wall_starts
from sn_slicer.math3d import transform_points


def test_recorded_wall_was_excluded_by_closed_only_search_and_is_now_reversible():
    data=json.loads((Path(__file__).parent/'fixtures/stress15_arrival_v90.json').read_text())
    a={key:np.asarray(value) for key,value in data['arrays'].items()}; meta=data['meta']
    p=PathSegment(a['source'],meta['layer'],meta['role'],meta['height'],thickness=meta['thickness'],widths=a['widths'])
    m=MappedPath(a['points'],a['normals'],a['scales'],a['mapped_source'],a['thickness_scales'])
    assert not list(closed_wall_starts(p,m))
    rev,values=reversed_open_path(p,m)
    np.testing.assert_allclose(transform_points(np.asarray(data['frame']),m.points[0]),data['failed_point'],atol=1e-10)
    np.testing.assert_allclose(rev.points[0],data['previous_source_start'],atol=1e-12)
    np.testing.assert_array_equal(rev.widths,p.widths[::-1])
    np.testing.assert_array_equal(values.volume_scales,m.volume_scales[::-1])
    np.testing.assert_array_equal(values.thickness_scales,m.thickness_scales[::-1])
    np.testing.assert_array_equal(values.normals,m.normals[::-1])
    def volume(path,mapped):
        return np.linalg.norm(np.diff(path.points,axis=0),axis=1)*path.widths*path.thickness*(mapped.volume_scales[:-1]+mapped.volume_scales[1:])/2
    np.testing.assert_allclose(volume(p,m),volume(rev,values)[::-1],rtol=1e-13)
