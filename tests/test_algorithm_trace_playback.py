"""Regression: real event-by-event stepping and physically truthful IK teaching."""
import sqlite3
import numpy as np
import pytest

from sn_slicer.algorithm_trace_playback import (
    adjacent_evaluation, recorded_joint_state, solver_breakdown,
    animated_joints, stage_story,
)
from sn_slicer.config import Settings


def test_adjacent_evaluation_uses_every_actual_record_and_crosses_groups():
    db=sqlite3.connect(':memory:')
    db.execute('CREATE TABLE events(sequence INTEGER PRIMARY KEY, stage TEXT)')
    db.executemany('INSERT INTO events VALUES(?,?)', [(1,'start'),(2,'ik_iteration'),
       (3,'ik_iteration'),(4,'ik_iteration'),(10,'ik_candidate'),(14,'failure')])
    assert adjacent_evaluation(db, 2, 1, 1, 14)==3
    assert adjacent_evaluation(db, 4, 1, 1, 14)==10
    assert adjacent_evaluation(db, 10, 1, 1, 14)==14
    assert adjacent_evaluation(db, 14, 1, 1, 14) is None
    assert adjacent_evaluation(db, 10, -1, 1, 14)==4
    assert adjacent_evaluation(db, 3, -1, 1, 14)==2
    assert adjacent_evaluation(db, 2, -1, 1, 14) is None
    with pytest.raises(ValueError):adjacent_evaluation(db,2,0,1,14)


def test_recorded_joint_state_accepts_numpy_and_rejects_bad_vectors():
    assert np.array_equal(recorded_joint_state({'math':{'q':np.array([3.,4.])}},2),[3,4])
    assert np.array_equal(recorded_joint_state({'math':{'q_end':np.array([5.,6.])}},2),[5,6])
    assert recorded_joint_state({'math':{'q':[1,float('nan')]}},2) is None
    assert recorded_joint_state({'math':{'q':[1,2,3]}},2) is None
    assert recorded_joint_state({'math':{}},2) is None


def test_solver_breakdown_reconstructs_exact_weighted_objective():
    event={'stage':'ik_iteration','math':{'target':[1,1,1], 'TCP':[1.1,1,1],
           'target_up':[0,0,1],'tool_up':[0,0,1],
           'residual':[1.,0.,0.,0.,0.,0.,0.00001]}}
    values=solver_breakdown(event)
    assert values['residual_length']==7
    assert values['objective']==pytest.approx(1.+1e-10)
    assert values['terms'][0][4]==pytest.approx(1.)
    assert values['terms'][1][4]==0.


def test_intermediate_motion_is_illustrative_not_a_logged_evaluation():
    assert np.array_equal(animated_joints([1,2],[3,5],0),[1,2])
    assert np.array_equal(animated_joints([1,2],[3,5],1),[3,5])
    assert np.allclose(animated_joints([1,2],[3,5],.5),[2,3.5])
    title,description=stage_story({'stage':'unknown_future_215'})
    assert 'recorded' in description.lower() and 'invent' in description.lower()


def test_gpu_mode_defaults_auto_for_old_settings_and_accepts_off():
    assert Settings().gpu_mode == 'auto'
    assert Settings.model_validate({'gpu_mode':'off'}).gpu_mode == 'off'
    with pytest.raises(ValueError):Settings(gpu_mode='force_gpu_everywhere')


def test_finite_difference_like_event_exposes_measured_residual_secant():
    from sn_slicer.algorithm_trace_playback import measured_one_axis_difference
    a={'stage':'ik_iteration','math':{'q':[1,2], 'seed_index':0,'residual':[5.,7.]}}
    b={'stage':'ik_iteration','math':{'q':[1+1e-8,2], 'seed_index':0,
                                     'residual':[5+3e-8,7+2e-8]}}
    result=measured_one_axis_difference(a,b,['X','Y'])
    assert result['axis']=='X' and result['small_probe_like']
    assert np.allclose(result['residual_secant'],[3.,2.],atol=1e-6)
    b['math']['q']=[1+1e-8,2+1e-8]
    assert measured_one_axis_difference(a,b,['X','Y']) is None
