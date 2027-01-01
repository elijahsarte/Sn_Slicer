"""General recursive core refinement after the bed-rooted split (v310).

The recorded chunk-001 mesh from investigation run 20261225T012813-5cd61ad6
keeps a second support transition at 25.5 mm inside its vertical footprint
prisms.  Refining that core must keep every removed protrusion attached to
the final supported core and conserve volume.
"""
from pathlib import Path

import numpy as np
import trimesh

from sn_slicer.chunks import (_attachment_mask, _refine_core,
                              _support_transition)
from sn_slicer.config import Settings

FIXTURE = Path(__file__).resolve().parent / "Examples" / "fixtures" / "stress15_07_chunk001_domain_v302.npz"


class Audit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass


def test_recorded_core_refinement_removes_second_transition_and_keeps_branches(tmp_path):
    data = np.load(FIXTURE)
    mesh = trimesh.Trimesh(data["vertices"], data["faces"], process=False)
    settings = Settings(record_state=False, chord_tolerance=0.035, layer_height=0.3,
                        run_directory=str(tmp_path / "runs"), output_directory=str(tmp_path / "out"),
                        visual_enabled=False, parallel_slicing=False)
    transition = _support_transition(mesh, settings, initial_bed=True)
    assert transition is not None
    split_height, _ = transition
    assert np.isclose(split_height, 25.5)
    result = _refine_core(mesh, transition, None, settings, Audit(), "chunk-001")
    assert result is not None
    core, branches, height = result
    assert np.isclose(height, 25.5)
    assert _support_transition(core, settings, initial_bed=True) is None
    assert len(branches) == 6
    assert core.volume > 10000.0
    assert np.isclose(core.volume + sum(b.volume for b in branches), mesh.volume,
                      rtol=1e-6, atol=1e-4)
    for branch in branches:
        assert branch.volume >= settings.minimum_chunk_volume
        assert _attachment_mask(core, branch, settings, Audit()).any()
