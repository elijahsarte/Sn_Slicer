"""Reproduce the saved Stress 04 geometry digest before loading material."""

import gzip
import json
from pathlib import Path

import pytest

from sn_slicer.audit import Audit
from sn_slicer.config import Machine, Settings
from sn_slicer.geometry import load_document
from sn_slicer.planner import Planner
from sn_slicer.recovery import ResumePoint


def test_stress04_replays_section_adoptions_with_geometry_workers(tmp_path, monkeypatch):
    here = Path(__file__).parent
    fixture = here / 'fixtures' / 'stress04_resume_adoptions_v112.json.gz'
    with gzip.open(fixture, 'rt', encoding='utf-8') as stream:
        recorded = json.load(stream)
    model = load_document(here.parents[1] / 'examples' / 'stress_15' / '04.stl')
    assert model.digest == recorded['source_sha256']
    settings = Settings.model_validate(recorded['settings']).model_copy(update={'record_state': False})
    audit = Audit(settings, tmp_path)
    planner = Planner(model, Machine.model_validate(recorded['machine']), settings, audit)
    resume = ResumePoint(fixture, [], recorded['checkpoint'], {}, selection_history=recorded['selection_history'],
                         shortcut_adoptions=recorded['adoptions'])

    class HashVerified(Exception):
        pass

    def verified(saved):
        assert saved is resume
        assert planner._parallel_preparer is not None
        assert 'chunk-003' in planner._parallel_preparer.selected
        assert planner._parallel_preparer.selected.isdisjoint({'chunk-001', 'chunk-002'})
        raise HashVerified

    # The production digest is compared before _restore_prefix. Stop here so
    # the fixture needs no reconstructed beads or substitute machine motions.
    monkeypatch.setattr(planner, '_restore_prefix', verified)
    try:
        with pytest.raises(HashVerified):
            planner.run(resume=resume)
    finally:
        audit.close()
