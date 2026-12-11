from contextlib import contextmanager
from types import SimpleNamespace as NS
import numpy as np
import pytest
from sn_slicer import coherent_wall as cw
from sn_slicer.audit import PlanningError
from test_profiled_seam_v179 import closed_profile
from test_deposition_recovery_v130 import add_trial
from test_independent_profiled_wall_v187 import setup_case


def test_original_forward_is_available_without_changing_profile():
    p,m=closed_profile()
    options=cw.profiled_traversals(p,m)
    original=[o for o in options if o[:2]==(0,False)]
    assert len(original)==1 and original[0][2] is p and original[0][3] is m

@pytest.mark.parametrize('outcome',['success','late','volume','collision','future'])
def test_whole_wall_retry_is_atomic(monkeypatch,outcome):
    pts=np.array([[0.,0.,0.],[.16,0.,0.],[.16,0.,1.84],[0.,0.,1.84],[0.,0.,0.]])
    initial,path,m,n,_=setup_case(pts)
    calls=[]; allowances=[]
    @contextmanager
    def budget(seconds):
        allowances.append(seconds)
        with initial.audit.deadline(seconds):yield
    initial.audit.optional_search_deadline=budget
    initial.world.check_pose=lambda *a:NS(clear=outcome!='collision')
    monkeypatch.setattr(cw,'rigid_tool_normal_obstruction',lambda *a:True)
    monkeypatch.setattr(cw,'preserves_future_access',lambda *a:outcome!='future')
    monkeypatch.setattr(cw,'profiled_traversals',lambda *a:[(0,False,path,m)])
    expected=float(np.sum(np.linalg.norm(np.diff(m.source_points,axis=0),axis=1)*(m.volume_scales[:-1]+m.volume_scales[1:])*.5)*path.thickness*initial.settings.line_width)
    class Planner(NS):
        def _plan_path_impl(self,*args):
            calls.append(1);assert len(initial.support.beads)==1
            add_trial(NS(planner=self));self.current_point=pts[-1].copy()
            self.plan.instructions[-1]=NS(kind='extrude',extrusion=expected*(.5 if outcome=='volume' else 1.))
            if len(calls)<=2 or outcome=='late':raise PlanningError('SEGMENT_TIME_LIMIT','recorded timeout')
            return True
    p=Planner(**vars(initial));result=cw.try_profiled_seams(p,NS(to_part=np.eye(4)),path,m,pts,n,1.,976)
    assert result==(outcome=='success');assert len(calls)==3
    assert len(p.support.beads)==(2 if result else 1)
    assert allowances[-1]==min(2*p.settings.segment_time_limit,p.settings.arrival_time_limit)
    assert any(e[1][0]=='profiled_wall_proof_committed' for e in p.audit.events if e[0]=='emit')==result
