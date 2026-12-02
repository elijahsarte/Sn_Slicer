"""Actual v137 run, chunk-002 layer 62 path 1054 and isolated layer 26 path 579."""
from pathlib import Path
import numpy as np
import pytest
from sn_slicer.config import Settings
from sn_slicer.position_budget import first_piece_length,scaled_position_tolerance
from sn_slicer.deposition_routes import TargetRouteSpace

X=np.load(Path(__file__).parent/'fixtures'/'recorded_gear_recovery_v138.npz')

def test_recorded_whole_edge_is_resolved_not_a_microstep():
    j=int(X['edge_index']); p=X['points']; h=X['heights']; length=np.linalg.norm(p[j]-p[j-1]); s=Settings()
    np.testing.assert_array_equal(p[j],X['failed_end'])
    assert length==pytest.approx(.11864095383446)
    assert first_piece_length(length,h[j-1:j+1],.4)==pytest.approx(.0296602384586)
    assert scaled_position_tolerance(s,length/4)==pytest.approx(.000148301192293)


def test_recorded_inclined_path_heading_is_projected_in_normal_plane():
    n=X['previous_normal']; t=X['previous_tangent']; space=TargetRouteSpace.at(X['previous_end'],n,t)
    assert abs(n@t)>.7
    assert np.degrees(np.arcsin(abs(n@t)))>45
    assert abs(space.forward@n)<1e-12
    assert np.linalg.norm(space.forward)==pytest.approx(1.)


def test_isolated_budget_stop_was_a_resolved_edge():
    assert np.linalg.norm(X['worker_end']-X['worker_start'])==pytest.approx(.02077213977307132)


def test_clearance_candidate_validates_the_same_heading_as_ik():
    from types import SimpleNamespace as NS
    from sn_slicer.deposition_routes import target_candidates
    from sn_slicer.kinematics import Candidate,Pose
    n=X['previous_normal'];t=X['previous_tangent'];point=X['previous_end']
    # An exact rigid endpoint oracle isolates the validation predicate, not
    # physical collision or real machine reach. No native index is involved.
    def solve(point,target,heading,q,settings,audit,rotary):
        frame=np.eye(4);frame[:3,:3]=np.column_stack((np.cross(heading,target),heading,target))
        return [Candidate(Pose(q,{'bed':np.eye(4),'tool':frame},point,target),(0,0,0,0,0),0,0,0,rotary)]
    kin=NS(analytic_cartesian=True,tool_tangent=np.array([0.,1.,0.]),solve=solve)
    planner=NS(settings=Settings(),kinematics=kin,audit=NS(checkpoint=lambda:None),q=np.zeros(1),machine=NS(bed='bed',tool='tool'),world=NS(check_pose=lambda *a:NS(clear=True)))
    options=list(target_candidates(planner,point,n,t,True,deposition=False,nearby=True))
    assert options
    pose=options[0][0][0].pose; up=pose.up; heading=pose.frames['tool'][:3,1]; projected=t-up*(up@t); projected/=np.linalg.norm(projected)
    np.testing.assert_allclose(heading,projected,atol=1e-12)
    assert np.degrees(np.arccos(np.clip(heading@t,-1.,1.)))>3.
