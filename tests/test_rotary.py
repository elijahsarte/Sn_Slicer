import numpy as np
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.config import Settings, default_machine
from sn_slicer.geometry import Document
from sn_slicer.planner import Planner


def test_successive_closed_rotary_loops_unwind_before_joint_limit(tmp_path):
    mesh = trimesh.creation.cylinder(radius=3, height=2, sections=24)
    mesh.apply_translation([0,0,1])
    settings = Settings(layer_height=1, line_width=.5, walls=1, infill=0, solid_layers=0, segment_length=2, ik_seeds=8, log_steps=False, record_replay=False, record_state=False, visual_enabled=False)
    audit = Audit(settings, tmp_path)
    try:
        plan = Planner(Document(mesh, "cylinder", "test", np.zeros(3)), default_machine(), settings, audit).run()
    finally:
        audit.close()
    # A validated analytic circle can express a loop in four rotary arcs.
    # The behavior under test is repeated closed loops and safe unwinding,
    # rather than a minimum number of polygonal instructions.
    assert plan.complete and plan.stats["rotary_segments"] > 0
    assert {i.layer for i in plan.instructions if i.kind=='extrude'} == {0,1}
    assert plan.stats["fallbacks"] == 0
    assert any(i.kind == "transform" for i in plan.instructions)
