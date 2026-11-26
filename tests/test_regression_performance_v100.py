"""Generic regression witnesses independent of the recorded model."""
import json
import numpy as np
from sn_slicer.audit import Audit,PlanningError,json_value,SOLVER_HISTORY_SIZE
from sn_slicer.config import Settings,default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.collision import CollisionWorld
from sn_slicer.isolated_motion import MotionReuseDeclined
from sn_slicer.performance import profile_run
from types import SimpleNamespace
import pytest


def test_solver_ring_preserves_original_values_and_json(tmp_path):
    a=Audit(Settings(record_state=False,record_replay=False),tmp_path)
    expected=[]
    try:
        for i in range(SOLVER_HISTORY_SIZE+7):
            q=np.array([float(i),np.nan,np.inf,-np.inf]);payload={'q':q,'residual':q[:2],'nested':{'matrix':np.eye(4)},'seed_index':i,'labels':['x','y']}
            expected.append(json_value({**payload,'context':{}}));a.record_solver_evaluation(payload)
            q[:]=100.;payload['nested']['matrix'][:]=99.;payload['labels'].append('mutated')
        a.failure(PlanningError('TEST','test'))
        result=json.loads((a.directory/'failure.json').read_text())
        assert result['geometry_debug']['recent_solver_evaluations']==expected[-SOLVER_HISTORY_SIZE:]
    finally:a.close()


def test_declined_run_profile_status(tmp_path):
    a=Audit(Settings(record_state=False,record_replay=False),tmp_path)
    try:
        planner=SimpleNamespace(audit=a,settings=a.settings,kinematics=None)
        @profile_run
        def trial(p):raise MotionReuseDeclined('bounded worker')
        with pytest.raises(MotionReuseDeclined):trial(planner)
        assert json.loads((a.directory/'performance.json').read_text())['status']=='declined'
    finally:a.close()


def test_cached_local_box_geometry_is_exact():
    k=Kinematics(default_machine());s=Settings();w=CollisionWorld(k,s,SimpleNamespace(checkpoint=lambda:None))
    for name,b in w.bounds.items():
        c,h=w._box_geometry[name];np.testing.assert_array_equal(c,b.mean(axis=0));np.testing.assert_array_equal(h,(b[1]-b[0])/2)


def test_coordinate_prefix_jacobian_independent_finite_difference():
    k=Kinematics(default_machine());g=k.generic_ik;q=k.home.copy();q[:3]=[14.,-9.,43.];p=np.array([2.,4.,5.]);n=np.array([0.,0.,1.]);t=np.array([1.,0.,0.]);
    r,j,_=g.calculate(q,p,n,t,q,rotary=True)
    for i in g.active_indices(False):
        dq=np.zeros(len(q));dq[i]=1e-4
        plus=g.calculate(q+dq,p,n,t,q,rotary=True,derivatives=False)[0];minus=g.calculate(q-dq,p,n,t,q,rotary=True,derivatives=False)[0]
        np.testing.assert_allclose(j[:,i],(plus-minus)/2e-4,atol=2e-7,rtol=2e-7)
