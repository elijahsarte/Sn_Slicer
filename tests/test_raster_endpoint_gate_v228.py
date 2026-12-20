"""Terminal contact is necessary, never sufficient, for a supported row."""
import numpy as np
import pytest

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer.deposition_routes import _raster_endpoints_possible
from sn_slicer.instruction_shortcuts import ProofAudit
from sn_slicer.support import MaterialSupport


@pytest.mark.parametrize('height', [.8, 1.])
def test_direct_or_midheight_terminal_contacts_still_need_full_proof(height):
    s = Settings(layer_height=.4, line_width=.45, max_bridge_span=5.)
    m = MaterialSupport(s, None)
    n = np.array([0., 0., 1.])
    line = np.array([[0., 0., 1.2], [4., 0., 1.2]])
    m.add([0., -1., height], [0., 1., height], n, .4)
    frozen = m.frozen()
    m.add([4., -1., height], [4., 1., height], n, .4)
    assert not _raster_endpoints_possible(frozen, line, n, .4, 'solid')
    assert _raster_endpoints_possible(m, line, n, .4, 'solid')
    assert m.check_path(line, [n,n], .4, 'solid', ProofAudit(None)).bridges
    s.max_bridge_span = .5
    assert _raster_endpoints_possible(m, line, n, .4, 'solid')
    with pytest.raises(PlanningError) as failure:
        m.check_path(line, [n,n], .4, 'solid', ProofAudit(None))
    assert failure.value.details['rejected_spans'][0]['reason'] == 'span_exceeds_limit'


def test_anchor_only_cannot_rescue_a_wall_or_disabled_bridge():
    s = Settings(layer_height=.4, line_width=.45, max_bridge_span=5.)
    m = MaterialSupport(s, None)
    n = np.array([0., 0., 1.])
    line = np.array([[0., 0., 1.2], [4., 0., 1.2]])
    # At z=1.4 the center probe touches the lower surface but the
    # ordinary underside is 0.2 mm below it.
    m.add([0., 0., 1.4], [4., 0., 1.4], n, .4)
    assert _raster_endpoints_possible(m, line, n, .4, 'solid')
    assert not _raster_endpoints_possible(m, line, n, .4, 'wall')
    s.max_bridge_span = 0
    assert not _raster_endpoints_possible(m, line, n, .4, 'solid')
