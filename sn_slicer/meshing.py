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
        self.variant_slots = 1


def closed_void_points(mesh, audit):
    """Find an interior point for each explicitly inward-oriented shell."""
    if mesh.body_count <= 1:
        return np.empty((0, 3))
    import trimesh
    from .proximity import closed_membership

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
            inside, resolved = closed_membership(cavity, candidates, audit)
            candidates = candidates[inside if resolved is None else inside & resolved]
            if not len(candidates):
                continue
            inside, resolved = closed_membership(mesh, candidates, audit)
            outside = ~inside
            if resolved is not None:
                outside &= resolved
            candidates = candidates[outside]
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


def boundary_edge_incidence(mesh):
    """Detect split vertex IDs hiding multiple sheets on one geometric edge."""
    vertices = np.asarray(mesh.vertices)
    unique, ids = np.unique(vertices, axis=0, return_inverse=True)
    if len(unique) == len(vertices):
        return 0, 0
    # Exact equality only. Do not move, weld or discard any source vertex.
    faces = ids.reshape(-1)[mesh.faces]
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    overloaded = int(np.count_nonzero(counts > 2))
    return overloaded, int(counts.max()) if overloaded else 0


def _check_boundary_incidence(mesh):
    overloaded, maximum = boundary_edge_incidence(mesh)
    if overloaded:
        raise PlanningError('FIELD_DOMAIN_INTERSECTION',
                            'Coincident boundary edges carry more than two incident faces',
                            phase='geometry_preparation', machine_printability='undetermined',
                            kinematics_evaluated=False, overloaded_edges=overloaded,
                            maximum_incidence=maximum)


def tetrahedralize_variant(mesh,settings,audit,permutation,remaining, *, boundary_first=False):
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
    # Dict insertion order records the native modes on this permutation.
    # Recursive retries and the outer fallback share exactly this history.
    tried={}
    allowance=remaining if isinstance(remaining, MeshingAllowance) else None
    try:
        if boundary_first or (allowance is not None and allowance.quality_overflowed):
            # Tighter sliver repairs can still cause near-singular refined
            # cells. Both mode orders use the same cumulative native deadline.
            reason = ('Trying boundary-only meshing first after tighter sliver repair'
                      if boundary_first else 'Trying boundary-only meshing first after observed refinement overflow')
            audit.emit('field_domain', reason,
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
    except PlanningError as exc:
        if tried:
            attempts = list(tried.values())
            attempts[-1].setdefault('code', exc.code)
            exc.details['meshing_attempts'] = attempts
        raise
    finally:
        remaining[0]-=time.monotonic()-started


@timed('geometry.tetrahedralize')
def tetrahedralize(mesh,settings,audit, _unrefined=False, _deadline=None, _normalized_quality=False, _tried=None,
                   _allowance=None, _reindex=False, _precise_quality=False, _merge_unrefined=False,
                   _scaled_unrefined=False, _holes=None):
    started=time.monotonic()
    if _deadline is None:
        _deadline=started+settings.field_meshing_time_limit
    mode=('scaled-unrefined' if _scaled_unrefined else 'merge-unrefined' if _merge_unrefined
          else 'unrefined' if _unrefined
          else 'normalized-quality' if _normalized_quality
          else 'precise-quality' if _precise_quality else 'quality')
    attempt_key = 'unrefined-zyx' if _reindex else mode
    if _tried is None:
        _tried={}
    if not _tried:
        _check_boundary_incidence(mesh)
    if attempt_key in _tried:
        raise PlanningError('FIELD_DOMAIN_CONDITIONING','The bounded meshing modes could not produce a numerically invertible domain; repair or repartition the boundary. Machine printability remains undetermined.',
                            phase='geometry_preparation',machine_printability='undetermined',attempted_modes=sorted(_tried))
    attempt = _tried[attempt_key] = {'mode': mode}
    if _reindex:
        attempt['vertex_order'] = 'zyx'

    def spatial_retry(deadline, evidence):
        """One optional boundary relabeling, preserving the caller's fallback."""
        if not _allowance.quality_overflowed or 'unrefined-zyx' in _tried:
            return None
        audit.emit('field_domain', 'Retrying the same boundary with spatially ordered vertex IDs',
                   level='WARNING', data=dict(evidence, vertex_order='zyx'))
        try:
            proposal = tetrahedralize(mesh,settings,audit,_unrefined=True,_reindex=True,
                                      _deadline=deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            from .field import _check_source_inverse
            nodes, indices = proposal
            _check_source_inverse(nodes[indices[:,1:]]-nodes[indices[:,0,None]])
            return proposal
        except PlanningError as error:
            if error.code not in {'FIELD_DOMAIN_CONDITIONING','FIELD_DOMAIN_RECOVERY',
                                  'FIELD_DOMAIN_VOLUME','FIELD_CELL_LIMIT','FIELD_MESHER_TIME_LIMIT'}:
                raise
            _tried['unrefined-zyx'].update(code=error.code, details=error.details)
            audit.emit('field_domain', 'Spatially ordered domain declined', level='WARNING',
                       data={'code':error.code, 'details':error.details})
            return None

    # Use a subprocess rather than multiprocessing: independent preparation
    # workers can themselves be daemonic, and still need native crash isolation.
    with tempfile.TemporaryDirectory(prefix='tetgen-',dir=audit.directory) as temp:
        folder=Path(temp)
        # Every retry in this call chain uses the identical mesh boundary.
        # Recomputing closed-cavity witnesses inside each mesher mode can
        # consume the entire shared native deadline before a later mode runs.
        holes = closed_void_points(mesh, audit) if _holes is None else _holes
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        if _reindex:
            order = np.lexsort(vertices.T)
            inverse = np.empty(len(order), dtype=np.int32)
            inverse[order] = np.arange(len(order))
            vertices, faces = vertices[order], inverse[faces]
        np.savez(folder/'input.npz',vertices=vertices,faces=faces,holes=holes)
        command=[sys.executable,'-B',str(Path(__file__).with_name('meshing_worker.py')),
                 str(folder),str(settings.field_max_cells),str(settings.field_max_steiner_points)]
        if _scaled_unrefined:
            command.append('scaled-unrefined')
        elif _merge_unrefined:
            command.append('merge-unrefined')
        elif _unrefined:
            command.append('unrefined')
        elif _normalized_quality:
            command.append('normalized-quality')
        elif _precise_quality:
            command.append('precise-quality')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        process=None
        timeout_error=None
        with (folder/'native.txt').open('wb') as log:
            try:
                audit.checkpoint()
                if time.monotonic() < _deadline:
                    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                        cwd=folder,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    while process.poll() is None:
                        audit.checkpoint()
                        left = _deadline-time.monotonic()
                        if left <= 0:
                            break
                        time.sleep(min(.05,left))
                finished=time.monotonic()
                # Preserve observed native crashes even on a late poll.
                if process is None or (finished >= _deadline and process.returncode in (None,0)):
                    timeout_error = PlanningError(
                        'FIELD_MESHER_TIME_LIMIT',
                        'Native meshing reached its time budget; machine printability remains undetermined',
                        seconds=max(0.,_deadline-started),elapsed_s=finished-started,
                        phase='geometry_preparation',machine_printability='undetermined',
                        bounded_search=True,kinematics_evaluated=False)
            except PlanningError as exc:
                if exc.code != 'FIELD_SEARCH_TIME_LIMIT':
                    raise
                timeout_error = exc
            finally:
                if process is not None and process.poll() is None:
                    process.kill();process.wait(timeout=5)
        if timeout_error is not None:
            # Keep the enclosing chart's clock and completed frames separate
            # from this worker's attempt. The child has already been reaped.
            evidence=audit.directory/('tetgen-timeout-'+uuid.uuid4().hex[:10]+'.npz')
            details = dict(worker_started=process is not None, mode=mode,
                           cell_limit=settings.field_max_cells,
                           steiner_limit=settings.field_max_steiner_points)
            if _reindex:
                details['vertex_order'] = 'zyx'
            try:
                shutil.copyfile(folder/'input.npz',evidence)
            except OSError as exc:
                details['input_save_error'] = str(exc)
            else:
                details['input_mesh'] = str(evidence)
            timeout_error.details.update(details)
            attempt.update(code=timeout_error.code,**details)
            for key in ('seconds','limit_s','elapsed_s','phase','machine_printability',
                        'bounded_search','kinematics_evaluated'):
                if key in timeout_error.details:
                    attempt[key] = timeout_error.details[key]
            raise timeout_error
        response=folder/'response.json'
        if process.returncode or not response.exists():
            attempt.update(code='FIELD_MESHER_PROCESS', exit_code=process.returncode)
            destination=audit.directory/('tetgen-failure-'+uuid.uuid4().hex[:10]+'.txt')
            destination.write_bytes((folder/'native.txt').read_bytes())
            # Preserve the bytes actually dispatched, including cavity points
            # and the coordinate permutation, before temporary cleanup.
            source = destination.with_suffix('.npz')
            shutil.copyfile(folder/'input.npz', source)
            attempt.update(native_diagnostic=str(destination), input_mesh=str(source))
            if not _unrefined and not _merge_unrefined and not _scaled_unrefined and 'unrefined' not in _tried and process.returncode in (3221225477, -1073741819, -11, -6) and time.monotonic() < _deadline:
                audit.emit('field_domain', 'Retrying the native mesher without quality refinement on the same boundary',
                           level='WARNING', data={'native_diagnostic': str(destination), 'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit, _unrefined=True, _deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            if _unrefined and not _reindex and 'merge-unrefined' not in _tried and process.returncode in (3221225477, -1073741819, -11, -6) and time.monotonic() < _deadline:
                audit.emit('field_domain', 'Retrying the native mesher in centered unrefined facet-merge mode on the same boundary',
                           level='WARNING', data={'native_diagnostic': str(destination), 'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit, _merge_unrefined=True, _deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            if _merge_unrefined and 'scaled-unrefined' not in _tried and process.returncode in (3221225477, -1073741819, -11, -6) and time.monotonic() < _deadline:
                audit.emit('field_domain', 'Retrying the native mesher in centered 10x scaled unrefined mode on the same boundary',
                           level='WARNING', data={'native_diagnostic': str(destination), 'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit, _scaled_unrefined=True, _deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            raise PlanningError('FIELD_MESHER_PROCESS','Native tetrahedral mesher exited unexpectedly; the application remains running. Machine printability has not been determined.',
                                exit_code=process.returncode,native_diagnostic=str(destination),input_mesh=str(source),
                                phase='geometry_preparation',machine_printability='undetermined')
        result=json.loads(response.read_text(encoding='utf-8'))
        if result['status']=='cell_limit':
            report=audit.directory/('tetgen-cell-limit-'+uuid.uuid4().hex[:10]+'.json')
            retry = not _unrefined and not _merge_unrefined and not _scaled_unrefined and 'unrefined' not in _tried
            evidence = dict(mode=mode, steiner_limit=settings.field_max_steiner_points)
            if _reindex:
                evidence['vertex_order'] = 'zyx'
            if not retry:
                # Keep the actual dispatched coordinates and cavity witnesses.
                # Both paths are inside this audit directory, so rename in place.
                source = report.with_suffix('.npz')
                try:
                    (folder/'input.npz').replace(source)
                except OSError as exc:
                    evidence['input_save_error'] = str(exc)
                else:
                    evidence['input_mesh'] = str(source)
            report.write_text(json.dumps({**result, **evidence}))
            attempt.update(code='FIELD_CELL_LIMIT', count=result['count'],
                           limit=result['limit'], diagnostic=str(report), **evidence)
            if _allowance is not None and mode == 'quality':
                _allowance.quality_overflowed=True
            if retry:
                audit.emit('field_domain','Retrying the same boundary without optional quality refinement after exceeding the cell limit',
                           level='WARNING',data={'boundary_changed':False,'preserve_input_facets':True,
                                                 'count':result['count'],'limit':result['limit'],'diagnostic':str(report)})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            raise PlanningError('FIELD_CELL_LIMIT','Tetrahedral domain exceeds the configured cell limit after boundary-preserving recovery',
                                count=result['count'],limit=result['limit'],phase='geometry_preparation',
                                machine_printability='undetermined',kinematics_evaluated=False,diagnostic=str(report),
                                **evidence)
        if result['status']=='error':
            report=audit.directory/('tetgen-report-'+uuid.uuid4().hex[:10]);report.mkdir()
            for name in ('input.npz','native.txt','response.json','_skipped.face','_skipped.node'):
                source=folder/name
                if source.is_file():shutil.copyfile(source,report/name)
            attempt.update(code='FIELD_DOMAIN_RECOVERY', diagnostic=str(report),
                           cause=result['message'])
            audit.emit('native_mesher_report','Retained the rejected native boundary and mesher diagnostics',
                       level='WARNING',data={'diagnostics':str(report),'reason':result['message']})
            spurious_coplanar = ('All vertices are coplanar' in result['message']
                                 and len(vertices) >= 4
                                 and float(np.ptp(vertices, axis=0).min()) > 1e-6)
            recoverable_msg = ('self-intersection' in result['message']
                               or 'Internal TetGen error' in result['message']
                               or spurious_coplanar)
            if not _unrefined and not _merge_unrefined and not _scaled_unrefined and 'unrefined' not in _tried and recoverable_msg:
                if 'self-intersection' in result['message']:
                    audit.emit('field_domain','Retrying the same boundary with normalized tight-tolerance meshing',
                               level='WARNING',data={'boundary_changed':False,'relative_epsilon':1e-12,
                                                    'quality_refinement':False})
                elif spurious_coplanar:
                    audit.emit('field_domain','Retrying a non-coplanar boundary after a spurious coplanar mesher report',
                               level='WARNING',data={'boundary_changed':False,'relative_epsilon':1e-12,
                                                    'span_mm':np.ptp(vertices,axis=0).tolist()})
                else:
                    audit.emit('field_domain', 'Retrying facet recovery with bounded boundary subdivision and no quality refinement',
                               level='WARNING', data={'boundary_changed': False})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            if _unrefined and not _reindex and 'merge-unrefined' not in _tried and recoverable_msg and time.monotonic() < _deadline:
                audit.emit('field_domain', 'Retrying facet recovery in centered unrefined facet-merge mode on the same boundary',
                           level='WARNING', data={'boundary_changed': False, 'relative_epsilon': 1e-12,
                                                 'cause': result['message']})
                return tetrahedralize(mesh,settings,audit,_merge_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            if _merge_unrefined and 'scaled-unrefined' not in _tried and recoverable_msg and time.monotonic() < _deadline:
                audit.emit('field_domain', 'Retrying facet recovery in centered 10x scaled unrefined mode on the same boundary',
                           level='WARNING', data={'boundary_changed': False, 'relative_epsilon': 1e-12,
                                                 'cause': result['message']})
                return tetrahedralize(mesh,settings,audit,_scaled_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            if _reindex:
                raise PlanningError('FIELD_DOMAIN_RECOVERY', 'Reindexed boundary declined by native mesher',
                                    phase='geometry_preparation', diagnostic=str(report))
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
        conserved = (np.isfinite(volumes).all()
                     and abs(volumes.sum()-mesh.volume) <= max(1e-6,abs(mesh.volume)*1e-6))
        zero_cells = int(np.count_nonzero(volumes == 0))
        if not conserved or zero_cells:
            report=audit.directory/('tetgen-invalid-domain-'+uuid.uuid4().hex[:10]+'.npz')
            np.savez(report,vertices=vertices,faces=faces,holes=holes,points=points,cells=cells)
            attempt.update(code='FIELD_DOMAIN_VOLUME', diagnostic=str(report))
            if not _unrefined and 'unrefined' not in _tried:
                audit.emit('field_domain','Retrying a rejected tetrahedral domain with normalized coordinates and preserved input facets',
                           level='WARNING',data={'boundary_changed':False,'preserve_input_facets':True,'diagnostic':str(report)})
                return tetrahedralize(mesh,settings,audit,_unrefined=True,_deadline=_deadline,_tried=_tried,_allowance=_allowance,
                                      _holes=holes)
            # A zero determinant can coexist with an otherwise conserved
            # domain. Reject it, then try an independent tessellation within
            # half this slot before falling back to the original quality mode.
            if (_unrefined and not _reindex and _allowance is not None
                    and _allowance.variant_slots > 1 and zero_cells and conserved):
                now = time.monotonic()
                if now < _deadline:
                    recovered = spatial_retry(
                        now+(_deadline-now)/(2*_allowance.variant_slots),
                        dict(boundary_changed=False, zero_volume_cells=zero_cells,
                             diagnostic=str(report)))
                    if recovered is not None:
                        return recovered
            raise PlanningError('FIELD_DOMAIN_VOLUME','Tetrahedra do not conserve the closed chunk volume',
                                phase='geometry_preparation',zero_volume_cells=zero_cells,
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
            np.savez(report,vertices=vertices,faces=faces,holes=holes,points=points,cells=cells,
                     singular_values=singular,bad_cells=np.flatnonzero(unresolved))
            attempt.update(code='FIELD_DOMAIN_CONDITIONING', diagnostic=str(report),
                           bad_cells=int(unresolved.sum()))
            evidence = dict(boundary_changed=False, bad_cells=int(unresolved.sum()),
                            rank_relative_threshold=3*np.finfo(float).eps, diagnostic=str(report))
            if _reindex:
                raise PlanningError('FIELD_DOMAIN_CONDITIONING', 'Reindexed domain remains rank deficient',
                                    phase='geometry_preparation', **evidence)
            if 'normalized-quality' in _tried:
                audit.emit('field_domain', 'Rejected rank-deficient tetrahedra after normalized quality meshing',
                           level='WARNING', data=evidence)
                raise PlanningError('FIELD_DOMAIN_CONDITIONING',
                                    'The bounded meshing modes could not produce a numerically invertible domain. Machine printability remains undetermined.',
                                    phase='geometry_preparation', machine_printability='undetermined',
                                    kinematics_evaluated=False, attempted_modes=sorted(_tried), **evidence)
            # Optional recovery work must not consume all
            # remaining cyclic variants after the boundary-only mode failed.
            slots = _allowance.variant_slots if _allowance is not None else 1
            now = time.monotonic()
            scoped = _unrefined and slots > 1 and now < _deadline
            end = now + (_deadline-now)/slots if scoped else _deadline
            if scoped:
                recovered = spatial_retry(now+(end-now)/2, evidence)
                if recovered is not None:
                    return recovered
            audit.emit('field_domain','Retrying numerically rank-deficient tetrahedra with normalized quality meshing on the identical boundary',
                       level='WARNING',data=evidence)
            refinement_start = time.monotonic()
            try:
                return tetrahedralize(mesh,settings,audit,_normalized_quality=True,_deadline=end,
                                      _holes=holes,
                                      _tried=_tried,_allowance=_allowance)
            except PlanningError as error:
                if scoped and error.code == 'FIELD_MESHER_TIME_LIMIT' and time.monotonic() < _deadline:
                    retry_seconds = max(0., end-refinement_start)
                    error.details.update(variant_retry_timeout=True, seconds=retry_seconds,
                                         machine_printability='undetermined', bounded_search=True)
                    audit.emit('field_domain', 'Normalized meshing retry expired before the shared deadline',
                               level='WARNING', data={'retry_limit_s':retry_seconds,'remaining_variants':slots-1})
                raise
        if mode == 'quality':
            from .field import _check_source_inverse
            try:
                _check_source_inverse(edges)
            except PlanningError as error:
                if 'precise-quality' in _tried or time.monotonic() >= _deadline:
                    raise
                audit.emit(
                    'field_domain',
                    'Retrying a source-cell inverse failure with centered tight-tolerance quality meshing',
                    level='WARNING',
                    data={'boundary_changed': False,
                          'bad_cells': error.details.get('bad_cells'),
                          'barycentric_tolerance': error.details.get('barycentric_tolerance')})
                return tetrahedralize(
                    mesh, settings, audit, _precise_quality=True,
                    _deadline=_deadline, _tried=_tried, _allowance=_allowance)
        return points,cells
