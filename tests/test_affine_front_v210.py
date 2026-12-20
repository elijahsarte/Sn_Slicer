"""Check relative machine versus material motion independently of machine axes."""
import numpy as np
import pytest

from sn_slicer.affine_shortcut import _minimum_front_gap


@pytest.mark.parametrize('copies', [1, 2, 7])
@pytest.mark.parametrize('speed', [-1., 0., .5, 1., 1.5])
def test_affine_minimum_matches_all_copies(copies, speed):
    axis = np.array([1., -2., 2.])/3.
    extent = np.array([.25, .3, .6])
    centers = np.array([[1.,-2.,3.],[.7,-1.,2.],[2.,-1.,3.]])
    fronts = np.array([.4,.8,.8])
    rise = (copies-1)*.8
    shift = rise*(speed*axis + np.array([0., .3, .3]))
    expected = min((center+fraction*shift)@axis-front-fraction*rise-extent@abs(axis)
                   for fraction in np.linspace(0.,1.,copies)
                   for center,front in zip(centers,fronts))
    assert _minimum_front_gap(centers,extent,fronts,axis,shift,rise) == pytest.approx(expected)


def test_static_fixture_loses_initial_clearance_before_terminal_parity():
    centers = np.array([[0.,0.,3.],[0.,0.,3.]])
    extent = np.full(3,.2)
    axis = np.array([0.,0.,1.])
    fronts = np.array([.4,.8])
    assert _minimum_front_gap(centers, extent, fronts, axis, np.zeros(3), 0.) > 0
    assert _minimum_front_gap(centers, extent, fronts, axis, np.zeros(3), 3.2) < 0


def test_terminal_collision_blocks_completion_and_export(tmp_path, monkeypatch):
    """Inject a failing terminal oracle only after the entire chunk is deposited."""
    import trimesh
    from sn_slicer.audit import Audit, PlanningError
    from sn_slicer.collision import CollisionResult
    from sn_slicer.config import Settings, default_machine
    from sn_slicer.geometry import Document
    from sn_slicer.planner import Planner

    mesh = trimesh.creation.box([4., 4., .8])
    mesh.apply_translation([0., 0., .4])
    settings = Settings(layer_height=.4, walls=1, hollow=False, infill=1.,
                        output_directory=str(tmp_path/'out'), record_replay=False,
                        visual_enabled=False)
    audit = Audit(settings, tmp_path)
    planner = Planner(Document(mesh, 'slab', 'slab', np.zeros(3)), default_machine(), settings, audit)
    emit = audit.emit
    check = planner.world.check_pose
    deposited = False

    def observe(stage, *args, **kwargs):
        nonlocal deposited
        if stage == 'chunk_complete':
            deposited = True
        return emit(stage, *args, **kwargs)

    def terminal_oracle(pose, contact=None, **kwargs):
        if deposited:
            assert len(planner.support.beads)
            np.testing.assert_array_equal(pose.q, planner.q)
            np.testing.assert_array_equal(contact, planner.current_point)
            return CollisionResult(False, 'injected terminal obstruction', ('fixture', 'printed_material'))
        return check(pose, contact, **kwargs)

    monkeypatch.setattr(audit, 'emit', observe)
    monkeypatch.setattr(planner.world, 'check_pose', terminal_oracle)
    try:
        with pytest.raises(PlanningError) as error:
            planner.run()
        assert error.value.code == 'FINAL_POSE_COLLISION'
        assert error.value.details['pair'] == ('fixture', 'printed_material')
        assert not planner.plan.complete
        assert not list((tmp_path/'out').glob('*.snjob'))
    finally:
        audit.close()
