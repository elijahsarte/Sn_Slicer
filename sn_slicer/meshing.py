"""Contain native mesher failures and keep parent cancellation responsive."""

from .performance import timed
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile
import time
import uuid

import numpy as np

from .audit import PlanningError


class MeshingAllowance(list):
    """One shared countdown, with observations from this source boundary."""

    def __init__(self, seconds):
        super().__init__([seconds])
        self.quality_overflowed = False


def closed_void_points(mesh, audit):
    """Find an interior point for each explicitly inward-oriented shell."""
    if mesh.body_count <= 1:
        return np.empty((0, 3))
    import trimesh

    points = []
    clearance = max(1e-8, float(mesh.extents.max())*1e-10)
    for boundary in mesh.split(only_watertight=False, repair=False):
        if boundary.volume >= 0.:
            continue
        audit.checkpoint()
        cavity = boundary.copy()
        cavity.invert()
        if not cavity.is_volume:
            raise PlanningError('FIELD_VOID_WITNESS', 'An internal boundary is not a closed cavity', phase='geometry_preparation')
        faces = np.argsort(-cavity.area_faces, kind='stable')[:32]
        triangles = cavity.triangles[faces]
        edges = np.linalg.norm(triangles-np.roll(triangles, 1, axis=1), axis=2)
        altitude = 2*cavity.area_faces[faces]/np.maximum(edges.max(axis=1), 1e-30)
        step = np.minimum(altitude/4, cavity.extents.min()/8)
        for scale in (1., .25, .0625, .015625, .00390625, .0009765625):
            audit.checkpoint()
            candidates = cavity.triangles_center[faces]-scale*step[:, None]*cavity.face_normals[faces]
            candidates = candidates[cavity.contains(candidates)]
            if len(candidates):
                candidates = candidates[~mesh.contains(candidates)]
            if len(candidates):
                _, distance, _ = trimesh.proximity.closest_point(mesh, candidates)
                valid = np.flatnonzero(distance > clearance)
                if len(valid):
                    points.append(candidates[valid[0]])
                    break
        else:
            raise PlanningError('FIELD_VOID_WITNESS', 'No interior tetrahedralizer witness was found for an enclosed cavity',
                                phase='geometry_preparation', cavity_volume=cavity.volume)
    return np.asarray(points, dtype=float).reshape(-1, 3)


def tetrahedralize_variant(mesh,settings,audit,permutation,remaining):
    """Undo exact library-coordinate permutations; share native time allowance."""
    if tuple(permutation) not in ((0,1,2),(1,2,0),(2,0,1)):
        raise ValueError('Only proper cyclic coordinate permutations are supported')
    if remaining[0]<=0:
        raise PlanningError('FIELD_MESHER_TIME_LIMIT','Cumulative native meshing allowance exhausted; machine printability remains undetermined',
                            seconds=settings.field_meshing_time_limit,phase='geometry_preparation')
    matrix=np.eye(3)[list(permutation)]
    native=mesh if tuple(permutation)==(0,1,2) else mesh.copy()
    if native is not mesh:native.vertices=np.asarray(mesh.vertices)@matrix.T
    started=time.monotonic()
    deadline=started+remaining[0]
    tried=set()
    allowance=remaining if isinstance(remaining, MeshingAllowance) else None
    try:
        if allowance is not None and allowance.quality_overflowed:
            # On the same physical boundary, refinement already exceeded the
            # limit. Try the cheaper boundary-only mode before redoing it.
            audit.emit('field_domain', 'Trying boundary-only meshing first after observed refinement overflow',
                       data={'boundary_changed':False, 'cell_limit':settings.field_max_cells})
            try:
                points,cells=tetrahedralize(native,settings,audit,_unrefined=True,_deadline=deadline,
                                            _tried=tried,_allowance=allowance)
            except PlanningError as error:
                if error.code not in {'FIELD_CELL_LIMIT','FIELD_DOMAIN_VOLUME','FIELD_DOMAIN_CONDITIONING',
                                      'FIELD_DOMAIN_RECOVERY'} or time.monotonic()>=deadline:
                    raise
                points,cells=tetrahedralize(native,settings,audit,_deadline=deadline,_tried=tried,_allowance=allowance)
        else:
            points,cells=tetrahedralize(native,settings,audit,_deadline=deadline,_tried=tried,_allowance=allowance)
        return (points if tuple(permutation)==(0,1,2) else points@matrix),cells
    finally:
        remaining[0]-=time.monotonic()-started


@timed('geometry.tetrahedralize')
def tetrahedralize(mesh,settings,audit, _unrefined=False, _deadline=None, _normalized_quality=False, _tried=None,
                   _allowance=None):
    if _deadline is None:
        _deadline=time.monotonic()+settings.field_meshing_time_limit
    mode='unrefined' if _unrefined else 'normalized-quality' if _normalized_quality else 'quality'
    if _tried is None:
        _tried=set()
    if mode in _tried:
        raise PlanningError('FIELD_DOMAIN_CONDITIONING','The bounded meshing modes could not produce a numerically invertible domain; repair or repartition the boundary. Machine printability remains undetermined.',
                            phase='geometry_preparation',machine_printability='undetermined',attempted_modes=sorted(_tried))
    _tried.add(mode)
    # Use a subprocess rather than multiprocessing: independent preparation
    # workers can themselves be daemonic, and still need native crash isolation.
    with tempfile.TemporaryDirectory(prefix='tetgen-',dir=audit.directory) as temp:
        folder=Path(temp)
        holes = closed_void_points(mesh, audit)
        np.savez(folder/'input.npz',vertices=np.asarray(mesh.vertices),faces=np.asarray(mesh.faces,dtype=np.int32), holes=holes)
        command=[sys.executable,'-B',str(Path(__file__).with_name('meshing_worker.py')),
                 str(folder),str(settings.field_max_cells),str(settings.field_max_steiner_points)]
        if _unrefined:
            command.append('unrefined')
        elif _normalized_quality:
            command.append('normalized-quality')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        started=time.monotonic();process=None
        with (folder/'native.txt').open('wb') as log:
            try:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                    cwd=folder,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                while process.poll() is None:
                    audit.checkpoint()
                    if time.monotonic()>_deadline:
                        raise PlanningError('FIELD_MESHER_TIME_LIMIT','Native meshing reached its time budget; machine printability remains undetermined',
                                            seconds=settings.field_meshing_time_limit,phase='geometry_preparation')
                    time.sleep(.05)
            finally:
                if process is not None and process.poll() is None:
                    process.kill();process.wait(timeout=5)
        response=folder/'response.json'
        if process.returncode or not response.exists():
            destination=audit.directory/('tetgen-failure-'+uuid.uuid4().hex[:10]+'.txt')
            destination.write_bytes((folder/'native.txt').read_bytes())
            if not _unrefined and 'unrefined' not in _tried and process.returncode in (3221225477, -1073741819, -11):
                np.savez(destination.with_suffix('.npz'), vertices=mesh.vertices, faces=mesh.faces)
                audit.emit('field_domain', 'Retrying the native mesher without quality refinement on the same boundary',
                           level='WARNING', data={'native_diagnostic': str(destination), 'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit, _unrefined=True, _deadline=_deadline,_tried=_tried,_allowance=_allowance)
            raise PlanningError('FIELD_MESHER_PROCESS','Native tetrahedral mesher exited unexpectedly; the application remains running. Machine printability has not been determined.',
                                exit_code=process.returncode,native_diagnostic=str(destination),phase='geometry_preparation')
        result=json.loads(response.read_text(encoding='utf-8'))
        if result['status']=='cell_limit':
            report=audit.directory/('tetgen-cell-limit-'+uuid.uuid4().hex[:10]+'.json')
            report.write_text(json.dumps(result))
            if _allowance is not None and mode == 'quality':
                _allowance.quality_overflowed=True
            if not _unrefined and 'unrefined' not in _tried:
                audit.emit('field_domain','Retrying the same boundary without optional quality refinement after exceeding the cell limit',
                           level='WARNING',data={'boundary_changed':False,'preserve_input_facets':True,
                                                 'count':result['count'],'limit':result['limit'],'diagnostic':str(report)})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance)
            raise PlanningError('FIELD_CELL_LIMIT','Tetrahedral domain exceeds the configured cell limit after boundary-preserving recovery',
                                count=result['count'],limit=result['limit'],phase='geometry_preparation',diagnostic=str(report))
        if result['status']=='error':
            report=audit.directory/('tetgen-report-'+uuid.uuid4().hex[:10]);report.mkdir()
            for name in ('input.npz','native.txt','response.json','_skipped.face','_skipped.node'):
                source=folder/name
                if source.is_file():shutil.copyfile(source,report/name)
            audit.emit('native_mesher_report','Retained the rejected native boundary and mesher diagnostics',
                       level='WARNING',data={'diagnostics':str(report),'reason':result['message']})
            if not _unrefined and 'unrefined' not in _tried and 'self-intersection' in result['message']:
                # A valid Boolean PLC can contain features below TetGen's
                # default relative epsilon. Retry the identical boundary in
                # normalized coordinates before proposing geometric cleanup.
                audit.emit('field_domain','Retrying the same boundary with normalized tight-tolerance meshing',
                           level='WARNING',data={'boundary_changed':False,'relative_epsilon':1e-12,
                                                'quality_refinement':False})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance)
            if not _unrefined and 'unrefined' not in _tried and 'Internal TetGen error' in result['message']:
                audit.emit('field_domain', 'Retrying facet recovery with bounded boundary subdivision and no quality refinement',
                           level='WARNING', data={'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit, _unrefined=True, _deadline=_deadline,_tried=_tried,_allowance=_allowance)
            if 'Internal TetGen error' in result['message']:
                destination=audit.directory/('tetgen-boundary-'+uuid.uuid4().hex[:10]+'.npz')
                np.savez(destination, vertices=mesh.vertices, faces=mesh.faces)
                raise PlanningError('FIELD_DOMAIN_RECOVERY',
                    'The mesher could not recover this chunk boundary after a bounded retry. Repair or repartition the boundary; machine printability remains undetermined.',
                    cause=result['message'], input_mesh=str(destination), phase='geometry_preparation')
            raise RuntimeError(result['message'])
        with np.load(folder/'output.npz',allow_pickle=False) as data:
            points,cells=np.array(data['points'],copy=True),np.array(data['cells'],copy=True)
        if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all()
                or cells.ndim!=2 or cells.shape[1]!=4 or not len(cells)
                or not np.issubdtype(cells.dtype,np.integer) or cells.min()<0 or cells.max()>=len(points)):
            raise PlanningError('FIELD_TETRAHEDRALIZATION','The mesher returned invalid tetrahedra',phase='geometry_preparation')
        edges=points[cells[:,1:]]-points[cells[:,0,None]]
        volumes=np.abs(np.linalg.det(edges))/6
        if (not np.isfinite(volumes).all() or np.any(volumes==0)
                or abs(volumes.sum()-mesh.volume)>max(1e-6,abs(mesh.volume)*1e-6)):
            report=audit.directory/('tetgen-invalid-domain-'+uuid.uuid4().hex[:10]+'.npz')
            np.savez(report,vertices=mesh.vertices,faces=mesh.faces,points=points,cells=cells)
            if not _unrefined and 'unrefined' not in _tried:
                audit.emit('field_domain','Retrying a rejected tetrahedral domain with normalized coordinates and preserved input facets',
                           level='WARNING',data={'boundary_changed':False,'preserve_input_facets':True,'diagnostic':str(report)})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance)
            raise PlanningError('FIELD_DOMAIN_VOLUME','Tetrahedra do not conserve the closed chunk volume',
                                phase='geometry_preparation',zero_volume_cells=int(np.count_nonzero(volumes==0)),
                                nonfinite_cells=int(np.count_nonzero(~np.isfinite(volumes))),
                                tetrahedral_volume=float(volumes.sum()),source_volume=float(mesh.volume),
                                diagnostic=str(report))
        # Nonzero floating determinants do not imply a numerically invertible
        # tetrahedron. Rank at working precision is the standard SVD criterion
        # sigma_min > 3*eps*sigma_max, independent of units or translation.
        singular=np.linalg.svd(edges,compute_uv=False)
        unresolved=singular[:,-1]<=3*np.finfo(float).eps*singular[:,0]
        if unresolved.any():
            report=audit.directory/('tetgen-ill-conditioned-'+uuid.uuid4().hex[:10]+'.npz')
            np.savez(report,vertices=mesh.vertices,faces=mesh.faces,points=points,cells=cells,
                     singular_values=singular,bad_cells=np.flatnonzero(unresolved))
            audit.emit('field_domain','Retrying numerically rank-deficient tetrahedra with normalized quality meshing on the identical boundary',
                       level='WARNING',data={'boundary_changed':False,'bad_cells':int(unresolved.sum()),
                                             'rank_relative_threshold':3*np.finfo(float).eps,'diagnostic':str(report)})
            return tetrahedralize(mesh,settings,audit,_normalized_quality=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance)
        return points,cells
