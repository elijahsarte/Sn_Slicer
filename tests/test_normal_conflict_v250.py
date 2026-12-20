"""Diagnostic evidence must be checked against the original normals."""
from types import SimpleNamespace

import numpy as np
import pytest

from sn_slicer.field_normals import _forward_conflict


@pytest.mark.parametrize('marginals',[None,[],[0.,0.],[np.nan,-1.],[-1.,-.01]])
def test_missing_or_inconclusive_dual_proves_nothing(marginals):
    result = SimpleNamespace(ineqlin=SimpleNamespace(marginals=marginals))
    normals = np.array([[1.,0.,0.],[-1.,0.,0.]])
    assert _forward_conflict(7,np.array([11,13]),normals,result) is None


def test_small_lp_margin_alone_cannot_report_a_conflict():
    result = SimpleNamespace(ineqlin=SimpleNamespace(marginals=[-1.,-1.]))
    normals = np.array([[1.,0.,0.],[1.,0.,0.]])
    assert _forward_conflict(7,np.array([11,13]),normals,result) is None
