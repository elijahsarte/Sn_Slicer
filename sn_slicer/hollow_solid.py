"""Whole-source hollow material for recovery with more than one chart."""

from math import asin, ceil, cos, pi, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np


def shell_kernel(wall, tolerance):
    # A circumscribed polygon contains the required wall disk; its corners
    # add at most the configured chord tolerance in the lateral direction.
    angle = 2*asin(sqrt((tolerance/(wall+tolerance))/2))
    if angle <= pi/256:
        raise ValueError('The requested shell tolerance needs more than 256 kernel sides')
    count = max(8, 4*ceil(pi/(4*angle)))
    return count, wall/cos(pi/count)


def erode_shell(vertices, faces, wall, cap, tolerance):
    """Remove only translations of a prism contained in the complete solid."""
    from manifold3d import CrossSection, Error, Manifold, Mesh64

    solid = Manifold(Mesh64(np.array(vertices, dtype=np.float64, order='C', copy=True),
                             np.array(faces, dtype=np.uint64, order='C', copy=True)))
    if solid.status() != Error.NoError:
        raise ValueError(f'Invalid source shell boundary: {solid.status()}')
    count, radius = shell_kernel(wall, tolerance)
    angles = np.arange(count)*2*pi/count
    footprint = CrossSection([radius*np.column_stack((np.cos(angles), np.sin(angles)))])
    kernel = Manifold.extrude(footprint, 2*cap).translate((0., 0., -cap))
    cavity = solid.minkowski_difference(kernel)
    if cavity.status() != Error.NoError:
        raise ValueError(f'Whole-source erosion failed: {cavity.status()}')
    volume = float(cavity.volume())
    if not np.isfinite(volume) or volume <= 0.:
        raise ValueError('The continuous shell proposal contains no cavity')
    shell = solid-cavity
    if shell.status() != Error.NoError:
        raise ValueError(f'Invalid material shell: {shell.status()}')
    raw = shell.to_mesh64()
    return {'vertices': np.asarray(raw.vert_properties)[:, :3], 'faces': np.asarray(raw.tri_verts),
            'cavity_volume': volume, 'kernel_sides': count, 'kernel_radius': radius}


def prepare_hollow_solid(mesh, settings, audit):
    """Run native erosion under a bounded, cancellable process allowance."""
    import trimesh

    from .audit import PlanningError

    wall = settings.hollow_wall_thickness
    cap = settings.hollow_cap_thickness
    tolerance = settings.chord_tolerance
    try:
        expected_kernel = shell_kernel(wall, tolerance)
    except ValueError as error:
        raise PlanningError('FIELD_SHELL_GEOMETRY', str(error), phase='geometry_preparation') from error
    audit.emit('field_shell_begin',
               f'Preparing the complete hollow shell before partitioning with a {settings.field_meshing_time_limit:g} s native allowance',
               data=dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                         seconds=settings.field_meshing_time_limit, phase='geometry_preparation'))
    with TemporaryDirectory(prefix='shell-', dir=audit.directory) as tmp:
        folder = Path(tmp)
        np.savez(folder/'input.npz', vertices=mesh.vertices, faces=mesh.faces)
        command = [sys.executable, '-B', str(Path(__file__).resolve()), str(folder),
                   str(wall), str(cap), str(tolerance)]
        start = time.monotonic()
        end = start + settings.field_meshing_time_limit
        with (folder/'native.log').open('wb') as log:
            worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                      cwd=folder, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                while worker.poll() is None:
                    audit.checkpoint()
                    now = time.monotonic()
                    if now >= end:
                        raise PlanningError('FIELD_SHELL_TIME_LIMIT', 'Whole-source shell exceeded the native time allowance',
                                            phase='geometry_preparation', seconds=settings.field_meshing_time_limit,
                                            elapsed_s=now-start, bounded_search=True, kinematics_evaluated=False,
                                            machine_printability='undetermined')
                    time.sleep(.05)
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=5)
        target = folder/'shell.npz'
        if worker.returncode or not target.is_file():
            message = (folder/'native.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()
            raise PlanningError('FIELD_SHELL_GEOMETRY', 'Whole-source shell did not produce a valid solid',
                                phase='geometry_preparation', return_code=worker.returncode, native_detail=message[-4:])
        with np.load(target, allow_pickle=False) as data:
            shell = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
            cavity = float(data['cavity_volume'])
            sides = data['kernel_sides'].item()
            radius = float(data['kernel_radius'])
    volumes = (mesh.volume, shell.volume, cavity)
    if (not all(np.isfinite(v) and v > 0. for v in volumes)
            or (sides, radius) != expected_kernel
            or not shell.is_volume or not np.allclose(shell.bounds, mesh.bounds, rtol=0., atol=1e-6)
            or abs(shell.volume+cavity-mesh.volume) > max(1e-6, abs(mesh.volume)*1e-9)):
        raise PlanningError('FIELD_SHELL_GEOMETRY', 'Whole-source shell failed its boundary or volume checks',
                            phase='geometry_preparation', source_volume=mesh.volume, shell_volume=shell.volume,
                            cavity_volume=cavity, kernel_matches=(sides, radius) == expected_kernel)
    audit.emit('field_partition_shell', 'Constructed the complete source shell before chart allocation',
               data={'wall_thickness_mm':wall, 'cap_thickness_mm':cap, 'kernel_sides':sides,
                     'maximum_kernel_wall_mm':radius, 'cavity_volume_mm3':cavity, 'shell_volume_mm3':shell.volume})
    return shell


if __name__ == '__main__':
    run = Path(sys.argv[1])
    with np.load(run/'input.npz', allow_pickle=False) as source:
        result = erode_shell(source['vertices'], source['faces'], *map(float, sys.argv[2:]))
    np.savez(run/'shell.npz', **result)
