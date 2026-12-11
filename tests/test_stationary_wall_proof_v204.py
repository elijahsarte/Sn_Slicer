from types import SimpleNamespace as NS
from contextlib import contextmanager
from dataclasses import replace
import numpy as np
import pytest
from sn_slicer import sharp_return_wall as w
from sn_slicer.audit import PlanningError
from test_independent_profiled_wall_v187 import setup_case
from test_deposition_recovery_v130 import add_trial

@pytest.mark.parametrize('outcome',['success','late','volume','collision','future','endpoint'])
def test_stationary_proof_commits_only_complete_checked_wall(monkeypatch,outcome):
    pts=np.array([[0.,0.,0.],[.8,0.,0.],[.8,0.,.1],[.8,0.,2.],[0.,0.,2.],[0.,0.,0.]])
    initial,path,m,n,_=setup_case(pts); path=replace(path,annular_axis=(0.,0.,1.))
    @contextmanager
    def budget(seconds):
        with initial.audit.deadline(seconds):yield
    initial.audit.optional_search_deadline=budget
    initial.world.check_pose=lambda *a:NS(clear=outcome!='collision')
    monkeypatch.setattr(w,'preserves_future_access',lambda *a:outcome!='future')
    expected=float(np.sum(np.linalg.norm(np.diff(m.source_points,axis=0),axis=1)*(m.volume_scales[:-1]+m.volume_scales[1:])*.5)*path.thickness*initial.settings.line_width)
    class Planner(NS):
        def _plan_path_impl(self,chunk,proposal,values,*args):
            assert proposal is path and values is m
            assert self._in_profiled_seam_trial and self._defer_local_access_in_complete_trial
            assert len(initial.support.beads)==1
            add_trial(NS(planner=self));self.current_point=pts[-1].copy()+(1 if outcome=='endpoint' else 0)
            self.plan.instructions[-1]=NS(kind='extrude',extrusion=expected*(.5 if outcome=='volume' else 1.))
            if outcome=='late':raise PlanningError('NO_DEPOSITION_ROUTE','recorded blocked edge')
            return True
    p=Planner(**vars(initial));ends=np.arange(1,len(pts));strategies=np.zeros(len(ends),bool)
    assert w.stationary_local_proof_eligible(path,m,pts,n,ends,p.settings)
    ok=w.try_stationary_local_proof(p,NS(to_part=np.eye(4)),path,m,pts,n,ends,strategies,1.,0)
    assert ok==(outcome=='success')
    assert len(p.support.beads)==(2 if ok else 1)
    assert len(p.plan.instructions)==(2 if ok else 1)
    assert p.plan.stats.get('stationary_local_wall_proofs',0)==int(ok)


def test_stationary_gate_does_not_change_varying_normal_recovery():
    pts=np.array([[0.,0.,0.],[.8,0.,0.],[.8,0.,.1],[.8,0.,2.],[0.,0.,2.],[0.,0.,0.]])
    p,path,m,n,_=setup_case(pts);ends=np.arange(1,len(pts));
    assert w.stationary_local_proof_eligible(path,m,pts,n,ends,p.settings)
    varying=n.copy();varying[1]=[1.,0.,0.]
    assert not w.stationary_local_proof_eligible(path,m,pts,varying,ends,p.settings)
    assert not w.stationary_local_proof_eligible(replace(path,role='solid'),m,pts,n,ends,p.settings)
    assert not w.stationary_local_proof_eligible(path,m,pts[:-1],n[:-1],ends[:-1],p.settings)
