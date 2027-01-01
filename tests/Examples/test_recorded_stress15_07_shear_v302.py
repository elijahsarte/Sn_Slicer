"""Recorded stress_15/07 chunk-001 field domain: bounded shear chart (v302).

The domain and mesh come from investigation run 20261225T012813-5cd61ad6
(chunk-001, the bed-rooted root chunk).  In the prior revision every rotation,
compatibility, gradient and untangling candidate was rejected.  The recorded
domain is reused through the production domain cache so this test exercises
the real field search without tetrahedralizing again.
"""
from pathlib import Path

import numpy as np
import trimesh

from sn_slicer.audit import Audit
from sn_slicer.chunks import _support_transition
from sn_slicer.config import Settings
from sn_slicer.field import RotationField

FIXTURE = Path(__file__).with_name("fixtures") / "stress15_07_chunk001_domain_v302.npz"


class Recorder:
    def __init__(self, audit):
        self.audit = audit
        self.events = []
        self.states = {}

    def __getattr__(self, name):
        return getattr(self.audit, name)

    def emit(self, stage, message, **kwargs):
        self.events.append((stage, message, kwargs.get("data")))
        return self.audit.emit(stage, message, **kwargs)

    def set_state(self, key, value):
        self.states[key] = value
        return self.audit.set_state(key, value)


def test_recorded_chunk001_accepts_affine_height_shear_chart(tmp_path):
    data = np.load(FIXTURE)
    mesh = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    original = data["original"]
    cells = data["cells"]
    settings = Settings(record_state=False, chord_tolerance=0.035, layer_height=0.3,
                        run_directory=str(tmp_path / "runs"), output_directory=str(tmp_path / "out"),
                        visual_enabled=False, parallel_slicing=False)
    audit = Audit(settings, tmp_path)
    recorder = Recorder(audit)
    cached = (mesh, original, cells, None)
    try:
        field = RotationField(mesh, settings, recorder, None, substrate=None,
                              _domain_cache={(0, 1, 2): cached, (1, 2, 0): cached, (2, 0, 1): cached})
        attempts = recorder.states["field_attempts"]
        accepted = [row for row in attempts if row.get("accepted")]
        assert len(accepted) == 1
        assert accepted[0]["method"] == "affine_height_shear"
        assert accepted[0]["supported_order"] is True
        assert accepted[0]["minimum_volume_ratio"] > 0.05
        proposal = accepted[0]["solver"]
        assert proposal["ramp_start_mm"] == 4.0
        assert np.isclose(proposal["ramp_end_mm"], 24.9)
        fixed = data["fixed"]
        np.testing.assert_array_equal(field.warped[fixed], data["fixed_positions"])
        assert _support_transition(field.mesh, settings, initial_bed=True) is None
        assert np.isfinite(field.scales).all() and np.all(field.scales > 0)
        # The first layer plane keeps its original height above the bed.  The
        # rejected bed-anchored ramp mapped this corner point to z = 0.023 mm
        # and the planner found no collision-free arrival route.
        mapped = field.map_point(np.array([-20.775, -20.775, 0.3]))
        np.testing.assert_allclose(mapped[0], [-20.775, -20.775, 0.3], atol=1e-9)
        # Revision .303: the z=3.3 cap layer cavity must be the three clean
        # tower cores.  A hairline mitre needle from the z=4.2 tower footprint
        # previously became a 3.4 mm wall-inset spike and unsupported walls.
        from sn_slicer.geometry import polygons, section
        from sn_slicer.hollow import hollow_section

        def section_at(z):
            return section(field.mesh, z)
        outer = section_at(3.3)
        shell = hollow_section(outer, sample_z=3.3, bounds=tuple(field.mesh.bounds[:, 2]),
                               section_at=section_at,
                               wall_thickness=settings.hollow_wall_thickness,
                               cap_thickness=settings.hollow_cap_thickness)
        cavities = polygons(outer.difference(shell))
        assert len(cavities) == 3
        sides = [p for p in cavities if abs(p.centroid.x) > 10]
        assert len(sides) == 2
        for cavity in sides:
            minx, miny, maxx, maxy = cavity.bounds
            np.testing.assert_allclose([minx, miny, maxx, maxy],
                                       [14 * np.sign(cavity.centroid.x) - 0.6, -0.6,
                                        14 * np.sign(cavity.centroid.x) + 0.6, 0.6], atol=1e-6)
        inset = shell.buffer(-settings.line_width * 1.5, join_style="mitre")
        rings = [np.asarray(ring.coords) for p in polygons(inset) for ring in p.interiors]
        near = [c for c in rings if c[:, 0].max() > 12 and c[:, 0].min() < 16]
        assert len(near) == 1
        np.testing.assert_allclose([near[0][:, 0].min(), near[0][:, 1].min(),
                                    near[0][:, 0].max(), near[0][:, 1].max()],
                                   [12.725, -1.275, 15.275, 1.275], atol=1e-6)
    finally:
        audit.close()
