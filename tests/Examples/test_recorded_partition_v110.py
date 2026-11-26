"""Native overlap proof for the exact partition from a supplied stopped run."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.chunks import Chunk
from sn_slicer.config import Settings
from sn_slicer.preparation import certify_chunks


FIXTURES = Path(__file__).parent / 'fixtures'


def recorded_partition():
    witness = json.loads((FIXTURES / 'stress04_partition_v110.json').read_text(encoding='utf-8'))
    chunks = []
    with np.load(FIXTURES / 'stress04_partition_v110.npz') as arrays:
        for i, record in enumerate(witness['chunks']):
            mesh = trimesh.Trimesh(arrays[f'{i}_vertices'], arrays[f'{i}_faces'], process=False)
            chunks.append(Chunk(record['id'], mesh, arrays[f'{i}_frame'], parent=record['parent'],
                                after=tuple(record['after']), support_points=arrays[f'{i}_support']))
    return witness, chunks


def test_stress04_recorded_contact_allows_independent_preparation():
    witness, chunks = recorded_partition()
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None,
                            set_state=lambda *args: None)
    report = certify_chunks(chunks, SimpleNamespace(volume=witness['source_volume_mm3']),
                            Settings.model_validate(witness['settings']), audit)
    assert witness['recorded_overlap_mm3'] > report['predicate_tolerance_mm3']
    assert report['overlap_volume'] < 1e-9
    assert all(row['preparation_eligible'] for row in report['chunks'])
    assert report['chunks'][2]['prerequisites'] == ['chunk-001', 'chunk-002']


def test_recorded_contact_proof_still_rejects_a_true_overlapping_solid():
    witness, chunks = recorded_partition()
    # Floating this positive-volume wedge inside an existing chunk supplies a
    # genuine overlap while retaining the total-volume check in isolation.
    contained = trimesh.creation.box((1., 1., 1.))
    contained.apply_translation((0., 0., 2.))
    chunks.append(Chunk('overlap-control', contained, np.eye(4)))
    audit = SimpleNamespace(checkpoint=lambda: None, emit=lambda *args, **kwargs: None,
                            set_state=lambda *args: None)
    report = certify_chunks(chunks, SimpleNamespace(volume=witness['source_volume_mm3'] + contained.volume),
                            Settings.model_validate(witness['settings']), audit)
    assert report['overlap_volume'] == pytest.approx(contained.volume)
    assert all('Chunk interiors overlap' in row['preparation_reasons'] for row in report['chunks'])
