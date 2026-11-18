"""Regression coverage for the record-driven algorithm-debugger data model."""
import numpy as np

from sn_slicer.algorithm_trace_visual import (
    trace_geometry, trace_location, mathematical_details, scalar_details,
    subdivision_frame,
)


def test_recorded_subdivision_shows_exact_child_geometry_and_length():
    event = {'stage':'deferred_subdivision', 'sequence':42,
             'data':{'depth':2, 'source_start':[1,2,0], 'midpoint':[2,3,0],
                     'source_end':[3,2,0]},
             'math':{'source_start':[1,2,0], 'midpoint':[2,3,0],
                     'source_end':[3,2,0], 'original_extrusion':.4}}
    geometry=trace_geometry(event)
    assert geometry['frame'].startswith('Part')
    np.testing.assert_allclose(geometry['points']['Subdivision midpoint'],[2,3,0])
    assert {line[3] for line in geometry['lines']} >= {'source','first','second'}
    assert np.allclose(subdivision_frame(event,.25)[1], [2,3,0])
    assert trace_location(event)['recorded']
    lines=dict(mathematical_details(event))
    assert 'Actual recorded subdivision' in lines
    assert '1.414213' in lines['Actual recorded subdivision']


def test_world_space_solver_tip_does_not_mix_part_space_locations():
    event={'stage':'ik_iteration',
           'math':{'target':[30,1,2], 'TCP':[30.1,1,2], 'point_part':[1,2,.4],
                   'residual':[1.,0.,0.], 'q':[0.,0.,0.]}}
    geometry=trace_geometry(event)
    assert geometry['frame'].startswith('Machine / world')
    assert 'Segment end / requested point' not in geometry['points']
    np.testing.assert_allclose(trace_location(event)['end'],[1,2,.4])
    derived=dict(mathematical_details(event))
    assert 'Tool-tip error (derived)' in derived
    assert '0.1 mm' in derived['Tool-tip error (derived)']


def test_unrecognized_future_stage_has_recorded_scalar_diagram_without_fake_geometry():
    event={'stage':'future_evaluation_999', 'message':'Custom mathematical gate',
           'data':{'feasible':False,'distance':1.234,'reason':'insufficient margin'},
           'math':{'score':.4}}
    geometry=trace_geometry(event)
    assert not geometry['points'] and not geometry['lines']
    assert 'no drawable 3D geometry' in geometry['annotations'][0]
    values=dict(scalar_details(event))
    assert values['input.distance']=='1.234'
    assert values['input.feasible']=='False'
    assert values['math.score']=='0.4'


def test_inverse_field_diagram_uses_both_actual_domains():
    event={'stage':'inverse_map',
           'math':{'deformed_point':[1,2,3], 'original_point':[3,2,1],
                   'barycentric':[.2,.3,.3,.2]}}
    geometry=trace_geometry(event)
    assert 'Mapped original position' in geometry['points']
    assert geometry['lines'][0][3]=='mapping'
    assert 'Barycentric weight sum (derived)' in dict(mathematical_details(event))


def test_collision_diagram_uses_component_frame_origins_only():
    a=np.eye(4);b=np.eye(4);b[:3,3]=[10,0,3]
    event={'stage':'collision','data':{'pair':['head','bed']},
           'math':{'frames':{'head':a.tolist(),'bed':b.tolist()}}}
    geom=trace_geometry(event)
    assert geom['frame'].startswith('Machine')
    assert any(line[3]=='error' for line in geom['lines'])
    assert 'NOT collision contact surfaces' in geom['annotations'][0]


def test_collision_without_transforms_still_displays_measured_fraction():
    event={'stage':'collision_sample', 'data':{'fraction':.25,'clear':True,'samples':9},
           'math':{'q':[0,1,2]}}
    assert not trace_geometry(event)['points']
    assert dict(scalar_details(event))['input.fraction']=='0.25'
