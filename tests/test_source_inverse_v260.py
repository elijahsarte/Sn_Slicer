"""Source inverse failures are geometry rejections, independent of machine axes."""
import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.field import _check_source_inverse


def test_exact_anisotropic_cells_survive_in_both_orientations():
    edges = np.diag([1., 1e-12, 10.])
    _check_source_inverse(np.stack([edges, edges[::-1]]))


def test_singular_source_reports_recoverable_conditioning():
    with pytest.raises(PlanningError) as error:
        _check_source_inverse(np.zeros((1, 3, 3)))
    assert error.value.code == 'FIELD_DOMAIN_CONDITIONING'
    assert not error.value.details['kinematics_evaluated']


def test_base_weight_error_is_checked_independently(monkeypatch):
    inverse = np.eye(3)[None]
    inverse[0, :, 0] += 4e-8
    monkeypatch.setattr(np.linalg, 'inv', lambda edges: inverse)
    with pytest.raises(PlanningError) as error:
        _check_source_inverse(np.eye(3)[None])
    assert error.value.details['cells'] == [0]


def test_later_fold_retains_earlier_inverse_diagnostic(monkeypatch):
    from types import SimpleNamespace
    from sn_slicer.config import Settings
    from sn_slicer.field import RotationField

    def initialize(self, *args):
        if args[7] == (1, 2, 0):
            raise PlanningError('FIELD_DOMAIN_CONDITIONING', 'Inverse mismatch',
                                bad_cells=1, cells=[37], barycentric_tolerance=1e-7)
        raise PlanningError('FIELD_FOLD', 'Fold')

    monkeypatch.setattr(RotationField, '_initialize', initialize)
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None)
    with pytest.raises(PlanningError) as caught:
        RotationField(None, Settings(), audit)
    assert caught.value.code == 'FIELD_FOLD'
    variants = caught.value.details['mesh_variants']
    assert [v['code'] for v in variants] == ['FIELD_FOLD', 'FIELD_DOMAIN_CONDITIONING', 'FIELD_FOLD']
    assert variants[1]['cells'] == [37]
    assert variants[1]['bad_cells'] == 1
    assert variants[1]['barycentric_tolerance'] == 1e-7
