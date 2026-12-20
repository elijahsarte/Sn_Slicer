"""Stress 04 layout 2 chart 01, run 20261219T231914-272845fb events 962–967.
The .252 surface was checked in a .253 geometry replay. Its terminal
section has positive area but no bead-sized path. Do not invent a path.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.config import Settings
from sn_slicer.conventional import conventional_paths
from sn_slicer.preparation import _LayerControl


def test_terminal_section_is_examined_without_duplicating_the_previous_layer():
    with np.load(Path(__file__).parent/'fixtures/stress04_terminal_v254.npz') as data:
        mesh = trimesh.Trimesh(data['vertices'],data['faces'],process=False)
    sections = []
    def emit(stage,message,**kwargs):
        if stage=='section':
            sections.append(kwargs['data'])
    audit = SimpleNamespace(emit=emit,checkpoint=lambda:None)
    control = _LayerControl()
    control.next_layer = 315
    paths = list(conventional_paths(mesh,Settings(layer_height=.4,hollow=True),audit,
                                  adaptive_gaps=True,preformed_shell=True,control=control))
    assert [row['layer'] for row in sections]==[315,316]
    assert sections[0]['area']==pytest.approx(1.9755210713)
    assert 0<sections[1]['area']<1e-8
    assert 126.4<sections[1]['sample_height']<mesh.bounds[1,2]
    assert {p.layer for p in paths}=={315}
