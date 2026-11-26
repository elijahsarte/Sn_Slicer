"""Recorded .105 chart-search exhaustion; retain actual source and native PLC."""
import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
from sn_slicer.field_layouts import bounded_attachment_trials,complementary_pair_plane

FIX=Path(__file__).parent/'fixtures'
F=json.loads((FIX/'stress03_chart_v106.json').read_text())

def test_recorded_two_layout_failures_do_not_exhaust_new_trial_frontier():
    failure=F['failure'];trials=failure['details']['partition_trials']
    assert failure['code']=='FIELD_CHART_SEARCH' and not failure['details']['kinematics_evaluated']
    assert [x['code'] for x in trials]==['FIELD_MESHER_TIME_LIMIT','FIELD_CHART_SEARCH']
    # Recorded first two failures, synthetic third proposal checks dispatch
    # only; this is NOT a claim that a third real partition is printable.
    sentinel=object();candidates=[*trials,sentinel]
    assert list(bounded_attachment_trials(iter(candidates)))[2]==(3,sentinel)
    # The later rejoining proposal takes one slot ahead of the six legacy
    # layout options. A frontier that already tried slot one still gets six.
    assert list(bounded_attachment_trials(iter(range(100)))) == list(enumerate(range(7), 1))
    assert list(bounded_attachment_trials(iter(range(100)), start=2)) == list(enumerate(range(6), 2))

@pytest.mark.parametrize('fraction',[.2,.35,.5,.65,.8])
def test_recorded_source_plane_is_complementary(fraction):
    # Use the real native boundary for the projection predicate, with test
    # roots chosen from its principal extent (not recorded attachment roots).
    with np.load(FIX/'stress03_native_boundary_v106.npz') as a:
        v=a['vertices'];faces=a['faces']
    assert np.isfinite(v).all() and faces.shape[1]==3
    axis=np.argmax(np.ptp(v,axis=0));first=v[v[:,axis].argmin()];second=v[v[:,axis].argmax()]
    n,d=complementary_pair_plane(first,second,fraction)
    assert n@first<d<n@second
    signed=v@n-d
    np.testing.assert_allclose(signed, -(v@(-n)+d),atol=1e-12)
    assert (signed<0).any() and (signed>0).any()


def test_actual_source_model_preserved_for_native_reproduction():
    with np.load(FIX/'stress03_model_v106.npz') as a:
        mesh=trimesh.Trimesh(a['vertices'],a['faces'],process=False)
    assert len(mesh.vertices)==12935 and len(mesh.faces)==25894
    assert mesh.is_watertight and np.isfinite(mesh.volume) and mesh.volume>0


def test_recorded_parent_attachment_geometry_is_preserved():
    with np.load(FIX/'stress03_attachment_v106.npz') as a:
        parent=trimesh.Trimesh(a['parent_vertices'],a['parent_faces'],process=False)
        support=a['support_points'];frame=a['chunk_frame']
    assert len(parent.vertices)==516 and len(parent.faces)==1028
    assert support.shape==(253,3) and np.isfinite(support).all()
    assert parent.is_watertight and parent.volume==pytest.approx(4364.75217899,rel=1e-8)
    np.testing.assert_allclose(frame[:3,:3].T@frame[:3,:3],np.eye(3),atol=1e-8)
