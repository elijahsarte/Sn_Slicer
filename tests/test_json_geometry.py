"""Failure-JSON inspection never invents geometric data or mixes frames."""
import numpy as np
from sn_slicer.json_geometry import geometry_from_json, observed_jacobian, vec3


def test_original_time_limit_failure_has_only_real_part_geometry():
    record = {'type':'PlanningError','code':'SEGMENT_TIME_LIMIT',
              'details': {'point':[.8705168934,12.74408036,.4], 'normal':[0,0,1],
                          'work_limit':96},
              'context': {'chunk':'chunk-001','layer':0,'contour':0,'instruction':4,'point':2}}
    geo=geometry_from_json(record)
    assert geo.frames()==['part']
    assert len(geo.points['part'])==1
    assert len(geo.vectors['part'])==1
    assert geo.points['world']==[]
    assert 'cannot' in geo.note.lower()


def test_enriched_failure_shows_two_spaces_without_fabrication():
    sample={'point_part':[1,2,3], 'normal_part':[0,0,1], 'tangent_part':[0,1,0],
            'target_world':[4,5,6], 'tcp_world':[4.1,5,6],
            'position_error_world':[.1,0,0],
            'normal_world':[0,0,1], 'tool_up_world':[0,0,1],
            'q':[10,20,30], 'residual':[1,2,3], 'seed_index':0}
    record={'stage':'failure', 'data':{'details': {'point':[1,2,3], 'normal':[0,0,1]},
                                    'geometry_debug':{'recent_solver_evaluations':[sample]}}}
    geo=geometry_from_json(record)
    assert geo.frames()==['part','world']
    assert geo.focus('world').tolist()==[4,5,6]
    assert all(v['key']!='q' for frame in geo.frames() for v in geo.vectors[frame])
    assert len(geo.vectors['world'])==3


def test_missing_data_is_explicit_not_invented():
    geo=geometry_from_json({'stage':'field', 'data':{'quality':1.0}})
    assert geo.frames()==[]
    assert 'No geometry has been invented' in geo.note


def test_true_one_axis_perturbations_only():
    base={'q':[1.,2.],'residual':[3.,6.],'seed_index':0}
    tests=[base, {'q':[1.000001,2.], 'residual':[3.000002,6.],'seed_index':0},
          {'q':[1.,2.000001], 'residual':[3.,6.000003],'seed_index':0}]
    jac=observed_jacobian(tests)
    assert jac is not None and len(jac['columns'])==2
    assert np.allclose(jac['columns']['0']['derivatives'],[2.,0.],atol=1e-6)
    assert np.allclose(jac['columns']['1']['derivatives'],[0.,3.],atol=1e-6)
    assert observed_jacobian([base]) is None


def test_invalid_vector_rejected():
    assert vec3([1,2,3,4]) is None
    assert vec3(['a',1,2]) is None
    assert vec3([float('nan'),0,0]) is None


def test_recorded_segment_adds_genuine_start_end_midpoint():
    geo=geometry_from_json({'type':'PlanningError','details':{'point':[2,0,0]},
                            'geometry_debug':{'current_segment':{
                                'start':[0,0,0],'end':[2,0,0], 'midpoint':[1,0,0],
                                'normal':[0,0,1],'tangent':[1,0,0]}}})
    assert {'start','end','midpoint'} <= {item['key'] for item in geo.points['part']}


def test_failure_json_contains_actual_math_and_current_subsegment(tmp_path):
    import json
    from sn_slicer.config import Settings
    from sn_slicer.audit import Audit, PlanningError
    settings = Settings(record_state=False, log_steps=False)
    audit = Audit(settings, directory=tmp_path)
    try:
        audit.record_segment_geometry([0,0,0],[2,1,.4],[0,0,1],[1,0,0],2,23)
        audit.record_solver_evaluation({'q':np.array([1.,2.]),
                                         'residual':np.array([.2,.5]),
                                         'point_part':np.array([2,1,.4]),
                                         'normal_part':np.array([0,0,1]),
                                         'target_world':np.array([2,1,.4]),
                                         'tcp_world':np.array([2.02,1,.4]),
                                         'position_error_world':np.array([.02,0,0]),
                                         'seed_index':0})
        audit.failure(PlanningError('SEGMENT_TIME_LIMIT','Test deadline'))
        data=json.loads((audit.directory/'failure.json').read_text())
        assert data['geometry_debug']['current_segment']['start']==[0,0,0]
        assert data['geometry_debug']['recent_solver_evaluations'][0]['q']==[1.,2.]
        assert 'finite_difference_jacobian' in data['geometry_debug']['equations']
        assert geometry_from_json(data).frames()==['part','world']
    finally:
        audit.close()
