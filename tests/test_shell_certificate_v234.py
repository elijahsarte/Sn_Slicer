"""The owner must check native shell results before partitioning."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sn_slicer.audit import PlanningError
from sn_slicer.config import Settings
from sn_slicer import hollow_solid


@pytest.mark.parametrize('fault', ['nan', 'empty', 'kernel', None])
def test_owner_checks_cavity_and_kernel(tmp_path, monkeypatch, fault):
    settings = Settings()
    source = trimesh.creation.box([10.,10.,10.])
    inner = trimesh.creation.box([4.,4.,4.])
    cavity = inner.volume
    inner.invert()
    shell = trimesh.util.concatenate([source,inner])
    sides, radius = hollow_solid.shell_kernel(settings.hollow_wall_thickness, settings.chord_tolerance)
    if fault == 'nan':
        cavity = np.nan
    elif fault == 'empty':
        shell, cavity = source, 0.
    elif fault == 'kernel':
        radius *= .5

    def worker(command, **kwargs):
        np.savez(Path(kwargs['cwd'])/'shell.npz', vertices=shell.vertices, faces=shell.faces,
                 cavity_volume=cavity, kernel_sides=sides, kernel_radius=radius)
        return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr(hollow_solid.subprocess, 'Popen', worker)
    audit = SimpleNamespace(directory=tmp_path, emit=lambda *a, **kw: None)
    if fault is None:
        assert hollow_solid.prepare_hollow_solid(source, settings, audit).volume == 936.
    else:
        with pytest.raises(PlanningError) as exc:
            hollow_solid.prepare_hollow_solid(source, settings, audit)
        assert exc.value.code == 'FIELD_SHELL_GEOMETRY'
