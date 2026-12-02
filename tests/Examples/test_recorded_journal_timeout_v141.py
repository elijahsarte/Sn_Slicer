"""Actual v140 circular-wall timeout; reproduce the deadline-accounting hazard.
The archive does not timestamp individual queue waits, so the exact attribution
of the recorded stall remains unproved. No collision acceptance is inferred.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import threading
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import sn_slicer.audit as audit_module
from sn_slicer.audit import Audit, PlanningError

F=json.loads((Path(__file__).parent/'fixtures/recorded_journal_timeout_v141.json').read_text())

def test_recorded_edge_is_ordinary_rotary_continuation():
    a,b=map(np.asarray,(F['segment']['start'],F['segment']['end']))
    assert .44<np.linalg.norm(b-a)<.45
    assert np.linalg.norm(a[:2])==pytest.approx(np.linalg.norm(b[:2]),abs=1e-6)
    prev=[x['instruction'] for x in F['preceding_instructions'] if x['instruction']['kind']=='extrude']
    assert len(prev)==17
    joints=np.asarray([x['joints'] for x in prev])
    assert np.allclose(np.diff(joints,axis=0)[:,5],8.)
    assert np.allclose(joints[:,[3,4,6,7]],0.)
    predicted=Rotation.from_euler('z',-8,degrees=True).apply(a)
    assert np.linalg.norm(predicted-b)<1e-6
    assert F['last_interpolation']['data']['error']<1e-12
    assert F['sweep']['max_s']>F['segment_time_limit']
    assert F['logging_storage']['backpressure_wait_s']>F['segment_time_limit']

def test_recorded_scale_journal_stall_is_not_search_exhaustion(monkeypatch):
    clock=NS(now=100.)
    monkeypatch.setattr(audit_module,'time',NS(monotonic=lambda:clock.now))
    a=Audit.__new__(Audit);a._background=NS(backpressure_seconds=0.)
    a._deadline=None;a._deadline_details={};a.pause=threading.Event();a.pause.set()
    a.cancel=threading.Event();a._runtime_changes=[]
    a._background_progress=lambda:None;a._apply_runtime_options=lambda:None
    with a.deadline(F['segment_time_limit']):
        # Simulate one queue stall on the observed sweep-time scale.
        wait=F['sweep']['max_s'];clock.now+=wait+.005
        a._background.backpressure_seconds+=wait
        a.checkpoint()
        clock.now+=F['segment_time_limit']
        with pytest.raises(PlanningError):a.checkpoint()
