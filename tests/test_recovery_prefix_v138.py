"""Private prefix reuse and recovery-policy order, independent of native index."""
from types import SimpleNamespace as NS
from copy import copy
import numpy as np
import pytest
from sn_slicer.support import MaterialSupport
from sn_slicer.config import Settings
from sn_slicer.deposition_recovery import try_height_profile
from sn_slicer.audit import PlanningError
from contextlib import nullcontext


def test_trial_prefix_arrays_preserve_order_duplicates_and_private_suffix():
    owner=MaterialSupport(Settings(),None,bead_index=object())
    owner.beads=[(np.full(3,i,dtype=float),np.eye(3)*i,np.full(3,i+.5)) for i in range(100)]
    owner.geometry_arrays([0]); trial=copy(owner);trial.beads=list(owner.beads)+[(np.full(3,100.),np.eye(3)*100,np.full(3,100.5))]
    trial._geometry_prefix=(owner,100); trial._geometry_cache={'owner':id(trial.beads),'count':0,'arrays':None}
    ids=[100,4,0,100,99,4]
    expect=tuple(np.asarray(a) for a in zip(*(trial.beads[i] for i in ids)))
    for a,b in zip(trial.geometry_arrays(ids),expect):np.testing.assert_array_equal(a,b)
    assert trial._geometry_cache['arrays'] is None
    assert owner._geometry_cache['count']==100
    trial._bead_limit=100
    with pytest.raises(ValueError):trial.geometry_arrays([100])


@pytest.mark.parametrize('intervals, seconds', [(1, 3.), (4, 12.)])
def test_direct_probe_is_first_when_source_position_is_already_valid(monkeypatch, intervals, seconds):
    import sn_slicer.deposition_recovery as r
    calls=[]; start=np.zeros(3); end=np.array([.12,0.,0.]); n=np.array([0.,0.,1.]); t=np.array([1.,0.,0.])
    class Audit:
        def emit(self,*a,**k):pass
        def deadline(self,seconds,**k):calls.append(seconds);return nullcontext()
        def checkpoint(self):pass
    class Trial:
        def __init__(self,p):
            self.planner=NS(audit=p.audit,support=NS(beads=[1]),current_point=start.copy(),plan=NS(instructions=[]));self.b=1;self.n=0
        def commit(self):calls.append('commit')
    monkeypatch.setattr(r,'needs_rearrival',lambda *a,**k:True)
    monkeypatch.setattr(r,'EdgeTrial',Trial)
    p=NS(settings=Settings(),audit=Audit(),_actual_point=lambda:start,plan=NS(stats={},instructions=[]),support=NS(beads=[1,2]))
    def execute(planner,*a,**k):
        planner.support.beads.append(2);planner.current_point=end.copy()
    assert try_height_profile(p,start,end,n,n,t,False,.1,[.4,.416],[1.,1.],.4,intervals,execute)
    # Revision 205 budgets each actual height interval independently.
    assert calls==[seconds,'commit']
