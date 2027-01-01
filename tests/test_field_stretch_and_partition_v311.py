"""Bounded field conditioning and clean exact partition complements (v311)."""
from pathlib import Path

import numpy as np
import trimesh

from sn_slicer.chunks import decompose
from sn_slicer.config import Settings
from sn_slicer.field import MAXIMUM_VOLUME_STRETCH, _candidate_rejections
from sn_slicer.meshing import boundary_edge_incidence

MODEL = Path(__file__).resolve().parents[1] / "examples" / "stress_15" / "07.stl"


class Audit:
    def checkpoint(self):
        pass

    def emit(self, *args, **kwargs):
        pass

    def set_state(self, *args, **kwargs):
        pass

    def scope(self, *args, **kwargs):
        import contextlib
        return contextlib.nullcontext()


def test_overstretched_candidate_is_rejected_as_stretch_gate():
    rows = [dict(finite=True, minimum_volume_ratio=.051,
                 maximum_volume_ratio=MAXIMUM_VOLUME_STRETCH*2,
                 above_substrate=True, normal_coherent=True, supported_order=None)]
    assert _candidate_rejections(rows) == {'stretch': 1}


def test_decomposed_chunks_have_clean_boundary_incidence_and_conserve_volume(tmp_path):
    settings = Settings(record_state=False, chord_tolerance=0.035, layer_height=0.3,
                        line_width=0.45, hollow=True, solid_layers=3,
                        run_directory=str(tmp_path / "runs"),
                        output_directory=str(tmp_path / "out"),
                        visual_enabled=False, parallel_slicing=False)
    source = trimesh.load(MODEL, force='mesh', process=True)
    chunks = decompose(source, settings, Audit())
    assert len(chunks) == 20
    assert np.isclose(sum(c.mesh.volume for c in chunks), source.volume,
                      rtol=1e-6, atol=1e-4)
    for chunk in chunks:
        assert chunk.mesh.is_volume and chunk.mesh.is_watertight
        assert not np.any(boundary_edge_incidence(chunk.mesh)[0])
    outer = [c for c in chunks if c.parent == 'chunk-001' and c.mesh.volume > 900.]
    assert len(outer) == 6
    from sn_slicer.preparation import MAX_NESTED_ATTACHMENT_LAYOUTS
    assert MAXIMUM_VOLUME_STRETCH == 4.0
    assert MAX_NESTED_ATTACHMENT_LAYOUTS == 2
