from types import SimpleNamespace

import pytest

from sn_slicer import field_normals


@pytest.mark.parametrize('status', [0, 1, 2, 3, 4])
def test_only_solver_error_retries_same_program_once(monkeypatch, status):
    calls = []

    def solve(objective, **kwargs):
        calls.append((objective, kwargs))
        return SimpleNamespace(status=status)

    monkeypatch.setattr(field_normals, "linprog", solve)
    program = dict(A_ub=[[1.]], b_ub=[2.], bounds=[(0., 1.)], method="highs")
    assert field_normals._solve_forward_lp([1.], **program).status == status
    expected = [([1.], dict(program, options={"threads": 1}))]
    if status == 4:
        expected.append(([1.], program))
    assert calls == expected
