"""Rotation-field deformation and inverse mapping derived from main.ipynb.

All adapted notebook algorithms are individually attributed below. This module
does not execute notebook cells, use notebook globals, or load notebook pickle.
"""
from __future__ import annotations

from .performance import timed

import itertools
from collections import OrderedDict
from dataclasses import dataclass

import networkx as nx
import numpy as np
import trimesh
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import lsqr, spsolve
from scipy.spatial.transform import Rotation

from .audit import PlanningError
from .math3d import PATH_POSITION_EPSILON, unit, transform_points
from .notebook_math import barycentric_coordinates

# Local bindings only. Other sparse callers keep their own profile scopes.
spsolve = timed('field.rotation_solve')(spsolve)
lsqr = timed('field.compatibility_lsqr')(lsqr)


@dataclass
class MappedPath:
    points: np.ndarray
    normals: np.ndarray
    volume_scales: np.ndarray
    source_points: np.ndarray
    thickness_scales: np.ndarray | None = None


class _TetrahedralBoundary:
    """Reuse native tetrahedral boundary incidence across field proposals."""

    def __init__(self, grid):
        self.grid = grid
        self.remap = None

    def mesh(self, points):
        if self.remap is None:
            import pyvista as pv

            candidate = pv.UnstructuredGrid(self.grid.cells, self.grid.celltypes, points)
            surface = candidate.extract_surface(algorithm="dataset_surface").triangulate()
            faces = np.asarray(surface.faces).reshape(-1, 4)[:, 1:]
            positions = np.asarray(surface.points)
            ids = surface.point_data.get("vtkOriginalPointIds")
            if (ids is not None and len(ids) == len(positions) and np.issubdtype(ids.dtype, np.integer)
                    and len(ids) and ids.min() >= 0 and ids.max() < len(points)
                    and np.array_equal(points[ids].astype(positions.dtype, copy=False), positions)):
                # The native surface of this linear tetrahedral grid depends
                # on cell incidence and local face order. Every later proposal
                # changes only the coordinates of these same source vertices.
                self.remap = np.array(ids), faces.copy(), positions.dtype
        else:
            ids, faces, dtype = self.remap
            positions = points[ids].astype(dtype, copy=False)
            faces = faces.copy()
        mesh = trimesh.Trimesh(positions, faces)
        if mesh.volume < 0:
            mesh.invert()
        return mesh


class _CellWindow:
    """Reuse a small conservative inverse-cell query across nearby samples."""

    def __init__(self, tree, lower, upper, half_width):
        self.tree = tree
        self.lower, self.upper = lower, upper
        self.half_width = half_width
        self.window_lower = self.window_upper = None
        self.ids = None

    def candidates(self, point, query_lower, query_upper):
        if (self.window_lower is None or (query_lower < self.window_lower).any()
                or (query_upper > self.window_upper).any()):
            self.window_lower = np.nextafter(point-self.half_width, -np.inf)
            self.window_upper = np.nextafter(point+self.half_width, np.inf)
            # Roundoff at very large coordinates can swallow the whole width.
            self.window_lower = np.minimum(self.window_lower, query_lower)
            self.window_upper = np.maximum(self.window_upper, query_upper)
            intersection = self.tree.intersection(tuple(self.window_lower)+tuple(self.window_upper))
            ids = np.fromiter(itertools.islice(intersection, 97), dtype=int)
            self.ids = ids if len(ids) <= 96 else None
            if self.ids is not None:
                self.window_cells_lower, self.window_cells_upper = self.lower[ids], self.upper[ids]
        if self.ids is None:
            return None
        overlaps = ((self.window_cells_lower <= query_upper) & (self.window_cells_upper >= query_lower)).all(axis=1)
        return self.ids[overlaps]


def _compact_inverse_roundoff(output,source,resolve,h,audit):
    """Remove only certified redundant nanometre subdivision nodes.

    Original numerical compaction, not a notebook extraction. Keep one-sided
    height markers. Check source-volume equivalence and the actual inverse map.
    """
    records=[];sources=[];removed=0;maximum_volume_residual=0.
    for record,point in zip(output,source):
        records.append(record);sources.append(point)
        while len(records)>=3:
            a,b,c=records[-3:];sa,sb,sc=sources[-3:]
            lengths=np.array([np.linalg.norm(b[0]-a[0]),np.linalg.norm(c[0]-b[0])])
            if not np.any((lengths>0)&(lengths<PATH_POSITION_EPSILON)):break
            edge=sc-sa;denom=float(np.dot(edge,edge))
            if denom==0 or not (a[2]==b[2]==c[2]):break
            u=float(np.dot(sb-sa,edge)/denom)
            if not 0<u<1 or np.linalg.norm(sb-(sa+u*edge))>1e-12:break
            if np.linalg.norm(b[0]-(a[0]+u*(c[0]-a[0])))>1e-12:break
            # Do not move a real one-sided physical-height transition.
            heights=np.array([a[3],b[3],c[3]])*h
            if abs(heights[1]-((1-u)*heights[0]+u*heights[2]))>1e-10:break
            blend=unit((1-u)*a[1]+u*c[1])
            if np.linalg.norm(blend-b[1])>1e-12:break
            original_volume=a[2]*(np.linalg.norm(sb-sa)+np.linalg.norm(sc-sb))
            merged_volume=a[2]*np.linalg.norm(sc-sa)
            residual=abs(original_volume-merged_volume)
            if residual>64*np.finfo(float).eps*max(original_volume,merged_volume):break
            valid=True
            for fraction in (() if resolve is None else (.25,.5,.75)):
                exact=resolve(sa+(sc-sa)*fraction)
                expected=(1-fraction)*a[0]+fraction*c[0]
                normal=unit((1-fraction)*a[1]+fraction*c[1])
                height=((1-fraction)*a[3]+fraction*c[3])*h
                if (exact[2]!=a[2] or np.linalg.norm(exact[0]-expected)>1e-10
                        or np.linalg.norm(exact[1]-normal)>1e-12
                        or abs(exact[3]*h-height)>1e-10):
                    valid=False;break
            if not valid:break
            del records[-2];del sources[-2];removed+=1
            maximum_volume_residual=max(maximum_volume_residual,float(residual))
    if removed:
        audit.emit('inverse_roundoff_compaction','Coalesced redundant nanometre inverse-map subdivisions',level='DEBUG',
                   data={'removed_points':removed,'source_volume_integral_residual':maximum_volume_residual,
                         'height_markers_retained':True,'reference':'prepared_polyline' if resolve is None else 'inverse_map_quarter_samples',
                         'maximum_height_interpolation_error_mm':1e-10,'filament_dropped':0})
    return records,sources


def compact_mapped_roundoff(mapped,h,audit):
    """Coalesce redundant nodes of an already prepared piecewise-linear path.

    The existing polyline, not an unqueried inverse field, is the reference.
    The helper proves collinearity, normal/height interpolation and conserved
    source-volume integral before each merge. Duplicate one-sided height
    markers cannot satisfy its strict interior source parameter and stay put.
    """
    if mapped.thickness_scales is None or len(mapped.points)<3:return mapped
    lengths=np.linalg.norm(np.diff(mapped.points,axis=0),axis=1)
    if not np.any((lengths>0)&(lengths<PATH_POSITION_EPSILON)):return mapped
    records=list(zip(mapped.points,mapped.normals,mapped.volume_scales,mapped.thickness_scales))
    output,source=_compact_inverse_roundoff(records,mapped.source_points,None,h,audit)
    if len(output)==len(records):return mapped
    return MappedPath(np.asarray([p[0] for p in output]),np.asarray([p[1] for p in output]),
                      np.asarray([p[2] for p in output]),np.asarray(source),
                      np.asarray([p[3] for p in output]))


class IdentityField:
    def __init__(self, mesh):
        self.mesh = mesh
        self.active = False

    @timed('field.map_path')
    def map_path(self, points, settings, audit, thickness=None):
        points = np.asarray(points)
        return MappedPath(points, np.tile([0., 0, 1], (len(points), 1)), np.ones(len(points)), points)


def _check_source_inverse(edges):
    """Verify the source-space barycentric map at its own vertices."""
    try:
        inverse = np.linalg.inv(edges.transpose(0, 2, 1))
    except np.linalg.LinAlgError as exc:
        raise PlanningError('FIELD_DOMAIN_CONDITIONING', 'Source cell inversion failed',
                            phase='geometry_preparation', machine_printability='undetermined',
                            kinematics_evaluated=False) from exc
    # Use the same contraction as LayerSpacing. The base vertex maps to
    # zero displacement. At the other three, its weight must also be zero.
    tail = np.einsum('nij,nkj->nki', inverse, edges)
    error = np.maximum(np.abs(tail - np.eye(3)).max(axis=(1, 2)),
                       np.abs(1. - tail.sum(axis=2)).max(axis=1))
    bad = np.flatnonzero(~np.isfinite(error) | (error > 1e-7))
    if len(bad):
        # Retain the first failing cell even if a later variant is used.
        # These three edge vectors suffice to replay the inversion without
        # retaining an entire domain. Keep nonfinite errors JSON-safe.
        first = int(bad[0])
        witness = dict(cell=first, edges=edges[first].tolist(),
                       maximum_error=float(error[first]) if np.isfinite(error[first]) else None)
        raise PlanningError('FIELD_DOMAIN_CONDITIONING',
                            'Source cell inverse failed its vertex round trip',
                            phase='geometry_preparation', machine_printability='undetermined',
                            kinematics_evaluated=False, bad_cells=len(bad),
                            cells=bad[:32].tolist(), barycentric_tolerance=1e-7,
                            inverse_witness=witness)


@timed('field.nearest_faces')
def _nearest_field_faces(mesh, centers, audit):
    """Amortize Trimesh index setup while limiting point/triangle expansion."""
    from .proximity import SurfaceIndex

    near = np.empty(len(centers), dtype=np.int64)
    if not len(centers):
        return near
    # Use the same nearest-referenced-vertex distance as Trimesh only to
    # size batches. Never substitute the vertex for a surface query.
    budget = 32768
    index = SurfaceIndex(mesh)
    vertices = None
    if len(centers) > 16 and len(mesh.faces) * 128 > budget:
        audit.checkpoint()
        vertices = index.vertices

    def query(first, end):
        audit.checkpoint()
        near[first:end] = index.closest_point(centers[first:end])[2]

    for start in range(0, len(centers), 128):
        block = centers[start:start+128]
        end = start + len(block)
        first = start
        if vertices is not None and len(block) > 16:
            tree = index.tree
            if not callable(getattr(tree, 'count', None)):
                for i in range(start, end, 16):
                    query(i, min(i+16, end))
                continue
            distance = vertices.query(block)[0][:, None] + trimesh.constants.tol.merge
            total = 0
            for i, bounds in enumerate(np.hstack((block-distance, block+distance)), start):
                if i % 16 == 0:
                    audit.checkpoint()
                count = tree.count(bounds)
                if total + count > budget and i > first:
                    query(first, i)
                    first, total = i, 0
                total += count
        query(first, end)
    return near


MAXIMUM_VOLUME_STRETCH = 4.0


def _candidate_rejections(rows):
    """Count the first failed chart gate without retaining full solver records."""
    counts = {}
    for row in rows:
        if not isinstance(row, dict) or not {'finite', 'minimum_volume_ratio', 'above_substrate'} <= row.keys():
            continue
        if not row['finite']:
            gate = 'nonfinite'
        elif row['minimum_volume_ratio'] <= .05:
            gate = 'volume'
        elif row.get('maximum_volume_ratio', 0.) > MAXIMUM_VOLUME_STRETCH:
            gate = 'stretch'
        elif not row['above_substrate']:
            gate = 'substrate'
        elif not row.get('normal_coherent', True):
            gate = 'forward_normal'
        elif row.get('section_error'):
            gate = 'open_contour'
        elif row.get('supported_order') is False:
            gate = 'layer_overlap'
        else:
            continue
        counts[gate] = counts.get(gate, 0) + 1
    return counts


def _minimum_excess_witness(rows):
    """Keep one measured section per variant, breaking equal areas by trial order."""
    best = None
    area = float('inf')
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.get('supported_order') is not False:
            continue
        section = row.get('unsupported_section')
        if not isinstance(section, dict):
            continue
        value = section.get('excess_area_mm2')
        if not isinstance(value, (int, float)) or not 0 <= value < area:
            continue
        area = value
        best = dict(candidate_index=index, method=row.get('method'), strength=row.get('strength'),
                    unsupported_section=section)
        solver = row.get('solver')
        if isinstance(solver, dict):
            for key in ('distance_smoothing', 'build_coordinate_scale'):
                if key in solver:
                    best[key] = solver[key]
    return best


class RotationField:
    def __init__(self, mesh, settings, audit, support_points=None, substrate=None, radial=False, fixed_region=None,
                 *,_contact_mode='auto',_meshing_remaining=None,_domain_cache=None,_chart_to_source=None,
                 _defer_large_repairs=False):
        # Original library-search recovery, not extracted from the notebook.
        # Exact proper coordinate permutations change TetGen's tessellation,
        # then are undone before every field/support/physical calculation.
        if _contact_mode not in ('auto','preserve'):raise ValueError('Unknown attachment coordinate proposal')
        self._contact_mode=_contact_mode
        self._defer_large_repairs = _defer_large_repairs
        self._has_deferred_repairs = False
        from .meshing import MeshingAllowance
        remaining=MeshingAllowance(settings.field_meshing_time_limit) if _meshing_remaining is None else _meshing_remaining
        failures=[]
        recoverable={'FIELD_DOMAIN_CONDITIONING','FIELD_FOLD','FIELD_NORMAL_CHART',
                     'FIELD_SUBSTRATE_ORDER','FIELD_SUBSTRATE_CHART','FIELD_CELL_NORMAL','OPEN_CONTOUR'}
        if _domain_cache is not None and _contact_mode == 'auto':
            recoverable.add('FIELD_DOMAIN_RECOVERY')
        last_error = None
        native_timeout = None
        cell_limit = None
        permutations = ((0,1,2),(1,2,0),(2,0,1))
        for index, permutation in enumerate(permutations):
            if _domain_cache and remaining[0]<=0. and permutation not in _domain_cache:
                native_timeout = native_timeout or PlanningError(
                    'FIELD_MESHER_TIME_LIMIT', 'Cumulative native meshing allowance exhausted',
                    seconds=settings.field_meshing_time_limit, phase='geometry_preparation',
                    machine_printability='undetermined')
                failures.append({'permutation':permutation,'code':native_timeout.code})
                continue
            if isinstance(remaining, MeshingAllowance):
                remaining.variant_slots = len(permutations) - index
            try:
                # Retain the original no-cache call contract for independent
                # callers and old regression fixtures.
                if _domain_cache is None:
                    self._initialize(mesh,settings,audit,support_points,substrate,radial,fixed_region,
                                     permutation,remaining)
                else:
                    self._initialize(mesh,settings,audit,support_points,substrate,radial,fixed_region,
                                     permutation,remaining,_domain_cache,_chart_to_source)
                return
            except PlanningError as exc:
                if self._has_deferred_repairs:
                    exc.details.update(deferred_large_repairs=True)
                rejection = {'permutation': permutation, 'code': exc.code}
                rows = exc.details.get('candidates')
                if isinstance(rows, list):
                    counts = _candidate_rejections(rows)
                    if counts:
                        rejection['candidate_rejections'] = counts
                    if 'layer_overlap' in counts:
                        witness = _minimum_excess_witness(rows)
                        if witness is not None:
                            rejection['minimum_excess_witness'] = witness
                # A later variant can fail for another reason. Keep the
                # bounded source inverse witness with the affected variant.
                if exc.code == 'FIELD_DOMAIN_CONDITIONING' and 'barycentric_tolerance' in exc.details:
                    for key in ('bad_cells', 'cells', 'barycentric_tolerance', 'inverse_witness'):
                        if key in exc.details:
                            rejection[key] = exc.details[key]
                if 'meshing_attempts' in exc.details:
                    rejection['meshing_attempts'] = exc.details['meshing_attempts']
                if exc.code == 'FIELD_MESHER_TIME_LIMIT' and (
                        _domain_cache or (exc.details.get('variant_retry_timeout') and remaining[0] > 0.)):
                    if exc.details.get('variant_retry_timeout'):
                        rejection['retry_limit_s'] = exc.details['seconds']
                    native_timeout = exc
                    failures.append(rejection)
                    audit.checkpoint()
                    continue
                if exc.code == 'FIELD_CELL_LIMIT' and _domain_cache is not None and substrate is not None:
                    cell_limit = exc
                elif exc.code in recoverable:
                    last_error = exc
                else:
                    # Preserve earlier cyclic diagnostics without retrying
                    # or replacing the terminal error.
                    if failures or 'candidate_rejections' in rejection:
                        exc.details['mesh_variants'] = [*failures, rejection]
                    raise
                failures.append(rejection)
                if exc.code == 'FIELD_SUBSTRATE_ORDER' and isinstance(rows, list):
                    nonfolded_gaps = [
                        float(r['support_minimum_z']) - float(r['minimum_z'])
                        for r in rows
                        if (isinstance(r, dict) and r.get('finite')
                            and r.get('minimum_volume_ratio', 0.) > .05
                            and r.get('minimum_z') is not None
                            and r.get('support_minimum_z') is not None)
                    ]
                    if nonfolded_gaps and min(nonfolded_gaps) > max(settings.layer_height, .5):
                        break
                if permutation==(2,0,1):
                    break
                audit.checkpoint()
                audit.emit('field_mesh_variant','Trying an alternative library tessellation on the identical boundary',
                           level='WARNING',data={'rejected':failures[-1],
                           'native_meshing_seconds_remaining':remaining[0],'boundary_changed':False,
                           'machine_axes_changed':False})
            finally:
                if isinstance(remaining, MeshingAllowance):
                    remaining.variant_slots = 1
        error = native_timeout or cell_limit or last_error
        error.details['mesh_variants'] = failures
        if self._has_deferred_repairs:
            error.details['deferred_large_repairs'] = True
        raise error

    @timed('field.initialize')
    def _initialize(self, mesh, settings, audit, support_points, substrate, radial, fixed_region,
                    mesh_permutation, meshing_remaining, domain_cache=None, chart_to_source=None):
        import pyvista as pv
        from .meshing import tetrahedralize_variant
        self.active = True
        self.settings, self.audit = settings, audit
        self._point_cache = OrderedDict() if settings.instruction_shortcut_version >= 5 else None
        # Rigid chart changes preserve cell incidence, orientation, volume and
        # singular values mathematically. Reuse the previously validated
        # conditioned boundary and tetrahedra, NOT a prior deformation or field.
        # Recheck floating-point rank in this frame; a rejected reuse returns
        # to the normal mesher. Cache is scoped to one immutable source chunk.
        reused = False
        reused_faces = None
        conditioning_limit = 0.
        input_vertices = np.asarray(mesh.vertices, dtype=float).copy()
        to_source = np.eye(4) if chart_to_source is None else chart_to_source
        if domain_cache is not None and mesh_permutation in domain_cache:
            source_mesh, source_points, source_cells, nearest_faces = domain_cache[mesh_permutation]
            inverse = np.linalg.inv(to_source)
            points = transform_points(inverse, source_points)
            edges = points[source_cells[:,1:]]-points[source_cells[:,0,None]]
            singular = np.linalg.svd(edges,compute_uv=False)
            if (np.isfinite(singular).all() and np.all(singular[:,-1]>3*np.finfo(float).eps*singular[:,0])):
                try:
                    _check_source_inverse(edges)
                except PlanningError as error:
                    audit.emit('field_domain', 'Rebuilding a numerically unstable transformed domain',
                               level='WARNING', data=error.details)
                else:
                    mesh = source_mesh.copy(); mesh.apply_transform(inverse)
                    self.original,self.cells = points,source_cells.copy()
                    reused = True
                    reused_faces = nearest_faces
                    # A cached domain may already have numerical boundary
                    # conditioning; keep the same bounded vertex tracking.
                    conditioning_limit = min(1e-6, settings.chord_tolerance*1e-3)
                    audit.emit('field_domain_reuse','Reused a validated tetrahedral domain in a different rigid chart',
                               data={'cells':len(self.cells),'variant':mesh_permutation,'field_recomputed':True})
        if not reused:
            if meshing_remaining[0]<=0.:
                raise PlanningError('FIELD_MESHER_TIME_LIMIT', 'Cumulative native meshing allowance exhausted',
                                    seconds=settings.field_meshing_time_limit, phase='geometry_preparation',
                                    machine_printability='undetermined')
            # Boolean boundaries can contain coincident vertices differing only in
            # floating-point roundoff. Weld at a sub-micrometre numerical tolerance
            # before TetGen; keep the source mesh unchanged and reject any loss of
            # watertightness/volume. This is not design-intent smoothing.
            repaired_slivers = False
            domain = mesh.copy()
            domain.merge_vertices(digits_vertex=8)
            domain.update_faces(domain.unique_faces())
            domain.update_faces(domain.nondegenerate_faces(height=1e-9))
            domain.remove_unreferenced_vertices()
            if domain.is_volume and abs(domain.volume-mesh.volume) <= max(1e-7, abs(mesh.volume)*1e-9):
                audit.emit("field_domain", "Conditioned coincident boundary vertices for tetrahedralization", data={"vertices_before": len(mesh.vertices), "vertices_after": len(domain.vertices), "weld_decimal_places": 8, "volume_change": domain.volume-mesh.volume})
                mesh = domain
            if settings.instruction_shortcut_version >= 6:
                from .boundary_weld import weld_boundary
                mesh,weld=weld_boundary(mesh,min(1e-6,settings.chord_tolerance*1e-3))
                if weld is not None:
                    audit.emit('field_domain','Conditioned subnanometre boundary edges' if weld['accepted'] else
                               'Retained boundary after declining a numerical weld',data=weld)
                    if weld['accepted']:
                        conditioning_limit = max(conditioning_limit, float(weld.get('maximum_surface_change_mm', 0.)))
                # New numerical conditioning, not a notebook extraction. Retain
                # source coordinates and topology; remove nanometre-scale facets
                # before they create effectively flat TetGen cells.
                from scipy.spatial import cKDTree
                from .solid_boolean import simplify_boundary
                tolerance=min(1e-6,settings.chord_tolerance*1e-3)
                # A nominal cleanup can exceed the volume limit even when
                # a smaller tolerance removes the same degenerate facets.
                # Retry from the unchanged input, never a rejected proposal.
                volume_limit = max(1e-6, abs(mesh.volume)*1e-9)
                for attempt in range(3):
                    if attempt:
                        audit.checkpoint()
                        tolerance *= .5
                    conditioned = simplify_boundary(mesh, tolerance)
                    if len(conditioned.faces) >= len(mesh.faces):
                        break
                    if not conditioned.is_volume or conditioned.euler_number != mesh.euler_number:
                        break
                    change = conditioned.volume-mesh.volume
                    if not abs(change) <= volume_limit:
                        if attempt == 0 and mesh.nondegenerate_faces(height=1e-9).all():
                            break
                        continue
                    if attempt and not conditioned.nondegenerate_faces(height=1e-9).all():
                        continue
                    source_tree = cKDTree(mesh.vertices)
                    moved = float(source_tree.query(conditioned.vertices)[0].max())
                    if moved <= 1e-12 and len(conditioned.split()) == len(mesh.split()):
                        audit.emit('field_domain','Removed numerical boundary slivers within a certified nanometre bound',
                                   data={'maximum_surface_change_mm':tolerance,'retained_vertex_movement_mm':moved,
                                         'faces_before':len(mesh.faces),'faces_after':len(conditioned.faces),
                                         'volume_change':change,'conditioning_attempt':attempt+1})
                        mesh = conditioned
                        repaired_slivers = attempt > 0
                        conditioning_limit = max(conditioning_limit, tolerance)
                    break
            # ADAPTED from main.ipynb cell 2, lines 23-31 (TetGen conversion).
            audit.emit("tetrahedralize", "Creating a volumetric domain for the rotation field")
            try:
                options = {'boundary_first': True} if repaired_slivers else {}
                self.original,self.cells=tetrahedralize_variant(mesh,settings,audit,mesh_permutation,
                                                                meshing_remaining,**options)
            except PlanningError:
                # Resource/cancellation/child-exit diagnostics are already precise;
                # PlanningError inherits RuntimeError and must not be reclassified.
                raise
            except RuntimeError as exc:
                if "self-intersection" not in str(exc):
                    raise PlanningError("FIELD_TETRAHEDRALIZATION", "Tetrahedral meshing failed", cause=str(exc)) from exc
                # Manifold cuts can leave almost coincident boundary edges that
                # TetGen calls intersecting. Retry a bounded geometric cleanup,
                # never a coarse decimation or a silent replacement of the model.
                from .solid_boolean import simplify_boundary
                tolerance = min(1e-6, settings.chord_tolerance*1e-3)
                conditioned = simplify_boundary(mesh, tolerance)
                volume_limit = max(1e-6, mesh.area*tolerance)
                volume_change = float(conditioned.volume-mesh.volume)
                euler_before = int(mesh.euler_number)
                euler_after = int(conditioned.euler_number)
                components_before = len(mesh.split())
                components_after = len(conditioned.split())
                max_surface_displacement = 0.0
                if (conditioned.is_volume and euler_after == euler_before
                        and components_after == components_before
                        and abs(volume_change) <= volume_limit):
                    from scipy.spatial import cKDTree
                    from trimesh.proximity import closest_point
                    orig_v = np.asarray(mesh.vertices, dtype=float)
                    cond_v = np.asarray(conditioned.vertices, dtype=float)
                    if len(orig_v) and len(cond_v):
                        moved_fwd = cKDTree(cond_v).query(orig_v)[0] > tolerance
                        if moved_fwd.any():
                            _, sdist, _ = closest_point(conditioned, orig_v[moved_fwd])
                            max_surface_displacement = max(max_surface_displacement, float(sdist.max()))
                        if max_surface_displacement <= tolerance + 1e-12:
                            moved_rev = cKDTree(orig_v).query(cond_v)[0] > tolerance
                            if moved_rev.any():
                                _, sdist, _ = closest_point(mesh, cond_v[moved_rev])
                                max_surface_displacement = max(max_surface_displacement, float(sdist.max()))
                if (not conditioned.is_volume or euler_after != euler_before
                        or components_after != components_before
                        or abs(volume_change) > volume_limit
                        or max_surface_displacement > tolerance + 1e-12):
                    raise PlanningError("FIELD_DOMAIN_INTERSECTION",
                                        "The chunk boundary cannot be tetrahedralized without exceeding numerical cleanup tolerance",
                                        cause=str(exc), tolerance=tolerance,
                                        euler_before=euler_before, euler_after=euler_after,
                                        components_before=components_before, components_after=components_after,
                                        volume_change=volume_change,
                                        max_surface_displacement_mm=max_surface_displacement) from exc
                audit.emit("field_domain", "Retrying intersecting numerical boundary edges with bounded simplification", level="WARNING", data={"maximum_surface_change_mm": tolerance, "max_surface_displacement_mm": max_surface_displacement, "faces_before": len(mesh.faces), "faces_after": len(conditioned.faces), "volume_change": volume_change})
                mesh = conditioned
                conditioning_limit = max(conditioning_limit, tolerance)
                try:
                    self.original,self.cells=tetrahedralize_variant(mesh,settings,audit,mesh_permutation,meshing_remaining)
                except PlanningError:
                    raise
                except RuntimeError as retry:
                    raise PlanningError("FIELD_DOMAIN_INTERSECTION", "The chunk boundary still intersects after bounded numerical cleanup; no printer program was produced", cause=str(retry), tolerance=tolerance) from retry
        if (self.original.ndim!=2 or self.original.shape[1]!=3 or not np.isfinite(self.original).all()
                or self.cells.ndim!=2 or self.cells.shape[1]!=4 or not len(self.cells)
                or not np.issubdtype(self.cells.dtype,np.integer) or self.cells.min()<0 or self.cells.max()>=len(self.original)):
            raise PlanningError("FIELD_TETRAHEDRALIZATION", "Tetrahedral meshing returned an empty or nonfinite domain")
        if len(self.cells) > settings.field_max_cells:
            raise PlanningError("FIELD_CELL_LIMIT", "Tetrahedral domain exceeds the configured cell limit",
                                count=len(self.cells), limit=settings.field_max_cells,
                                phase='geometry_preparation', machine_printability='undetermined',
                                kinematics_evaluated=False)
        if not reused:
            _check_source_inverse(self.original[self.cells[:, 1:]] - self.original[self.cells[:, 0, None]])
        if domain_cache is not None and not reused:
            source_mesh=mesh.copy();source_mesh.apply_transform(to_source)
            domain_cache[mesh_permutation]=(source_mesh,transform_points(to_source,self.original),self.cells.copy(),None)
        grid=pv.UnstructuredGrid(np.c_[np.full(len(self.cells),4),self.cells].ravel(),
                                 np.full(len(self.cells),int(pv.CellType.TETRA),dtype=np.uint8),self.original)
        audit.checkpoint()
        centers = self.original[self.cells].mean(axis=1)
        from .field_operators import tet_face_adjacency
        ii, jj, edge_weights = tet_face_adjacency(self.cells, centers)
        pairs = np.column_stack((ii, jj)) if len(ii) else np.empty((0, 2), dtype=np.int64)
        graph = None
        zmin = self.original[:, 2].min()
        seed_vertices = np.flatnonzero(self.original[:, 2] <= zmin+max(1e-5, settings.layer_height*0.1))
        if support_points is not None and len(support_points):
            from scipy.spatial import cKDTree
            contact_vertex_tolerance = 5e-8 if settings.instruction_shortcut_version >= 5 else 2e-6
            tracked_count = 0
            lost_count = 0
            if conditioning_limit > 0. and len(input_vertices):
                # Numerical boundary cleanup may weld or collapse a vertex that
                # was an exact attachment point. Track only original boundary
                # vertices that disappeared, and only to a surviving boundary
                # vertex inside the certified cleanup displacement bound. This
                # stays far tighter than the old chord-error snap that fixed
                # nearby interior vertices.
                points = np.asarray(support_points, dtype=float)
                original_distance, _ = cKDTree(input_vertices).query(points)
                boundary = np.asarray(mesh.vertices, dtype=float)
                moved, nearest = cKDTree(boundary).query(points)
                tracked = ((original_distance <= contact_vertex_tolerance)
                           & (moved > contact_vertex_tolerance)
                           & (moved <= conditioning_limit+contact_vertex_tolerance))
                tracked_count = int(tracked.sum())
                if tracked.any():
                    points = points.copy()
                    points[tracked] = boundary[nearest[tracked]]
                    support_points = points
                    audit.emit('field_domain', 'Tracked attachment vertices through numerical boundary conditioning',
                               level='INFO', data={'remapped_vertices': tracked_count,
                                   'maximum_displacement_mm': float(moved[tracked].max()),
                                   'conditioning_limit_mm': conditioning_limit})
                lost = ((original_distance <= contact_vertex_tolerance)
                        & (moved > contact_vertex_tolerance) & ~tracked)
                lost_count = int(lost.sum())
                if lost.any():
                    # Coplanar simplification can remove a contact vertex while
                    # retaining the same certified surface plane.  Resolve the
                    # lost point to its conditioned containing triangle before
                    # the strict domain-vertex match, so the surviving face
                    # vertices carry the attachment constraint.
                    from trimesh.proximity import closest_point
                    _, surface_distance, triangle_ids = closest_point(mesh, points[lost])
                    on_surface = ((triangle_ids >= 0)
                                  & (surface_distance <= conditioning_limit+contact_vertex_tolerance))
                    if on_surface.any():
                        faces = np.unique(np.asarray(mesh.faces)[triangle_ids[on_surface]])
                        replacement = np.asarray(mesh.vertices,dtype=float)[faces]
                        support_points = np.vstack([points[~lost], replacement])
                        audit.emit('field_domain', 'Resolved conditioned attachment surface vertices',
                                   level='INFO', data={'lost_attachment_vertices': lost_count,
                                       'surface_faces': int(len(np.unique(triangle_ids[on_surface]))),
                                       'replacement_vertices': int(len(faces)),
                                       'maximum_surface_distance_mm': float(surface_distance[on_surface].max()),
                                       'conditioning_limit_mm': conditioning_limit})
            dist, _ = cKDTree(support_points).query(self.original)
            # The chord-error setting is not an attachment tolerance. Using
            # 0.04 mm here fixed nearby interior vertices as if they were on
            # the contact surface, overconstraining the deformation.
            contact_vertices = np.flatnonzero(dist <= contact_vertex_tolerance)
            if not len(contact_vertices):
                raise PlanningError("FIELD_SUBSTRATE_UNRESOLVED", "The tetrahedral domain does not resolve the specified attachment vertices",
                                    phase="geometry_preparation", kinematics_evaluated=False,
                                    matching_vertices=len(contact_vertices), contact_tolerance_mm=contact_vertex_tolerance,
                                    minimum_vertex_distance_mm=float(dist.min()) if len(dist) else None,
                                    conditioning_limit_mm=conditioning_limit,
                                    tracked_vertices=tracked_count, lost_vertices=lost_count,
                                    support_point_count=int(len(support_points)),
                                    domain_vertex_count=int(len(self.original)))
            seed_vertices = contact_vertices
        if fixed_region is not None:
            # Optional domain constraint: an already conventional core need
            # not be distorted while its surrounding branch is parameterized.
            # Fix complete incident tetrahedra, retaining their exact affine
            # identity maps rather than only matching a few surface points.
            from .proximity import surface_contacts
            inside=np.zeros(len(self.original),dtype=bool)
            eligible=np.all((self.original>=fixed_region.bounds[0]-5e-8)
                            &(self.original<=fixed_region.bounds[1]+5e-8),axis=1)
            selected=np.flatnonzero(eligible)
            inside[selected]=fixed_region.contains(self.original[selected])
            missing=selected[~inside[selected]]
            inside[missing]=surface_contacts(fixed_region,self.original[missing],5e-8,audit.checkpoint,inclusive=True)
            incident=np.any(inside[self.cells],axis=1)
            seed_vertices=np.union1d(seed_vertices,np.unique(self.cells[incident]))
            audit.emit('fixed_core','Preserved a known conventional core in the field domain',
                       data={'vertices':len(seed_vertices),'incident_cells':int(incident.sum()),
                             'fixed_bounds':np.array([self.original[seed_vertices].min(0),self.original[seed_vertices].max(0)])})
        curved_support = support_points is not None and len(support_points) > 0 and np.ptp(np.asarray(support_points)[:, 2]) > settings.chord_tolerance
        contact_fixed = np.unique(seed_vertices)
        contact_locked = np.flatnonzero(np.isin(self.cells,contact_fixed).all(axis=1)) if curved_support else []
        attached_support = support_points is not None and len(support_points) > 0 and substrate is not None
        preserve_contact = bool(attached_support and (not curved_support or len(contact_locked)
                                                      or self._contact_mode=='preserve')
                                and settings.instruction_shortcut_version >= 5)
        if curved_support and not preserve_contact:
            fixed = np.unique(seed_vertices)
            locked = np.flatnonzero(np.isin(self.cells, fixed).all(axis=1))
            if len(locked):
                # Preflight before either optimizer: no free variable can
                # restore the volume of a tetrahedron fixed entirely to z=0.
                fixed_positions = self.original[fixed].copy(); fixed_positions[:, 2] = 0
                audit.set_state("field_domain", {"original": self.original, "cells": self.cells,
                                "fixed_vertices": fixed, "fixed_positions": fixed_positions,
                                "locked_cells": locked})
                raise PlanningError("FIELD_SUBSTRATE_CHART", "The curved attachment cannot be flattened into one noninverting slicing chart: fixed contact vertices would collapse tetrahedra. A different chunk partition or curved-layer chart is needed; machine reachability has not been tested.",
                                    phase="geometry_preparation", kinematics_evaluated=False,
                                    machine_printability="undetermined", locked_cells=locked,
                                    fixed_vertices=len(fixed), contact_tolerance_mm=contact_vertex_tolerance)
        seeds = np.flatnonzero(np.any(np.isin(self.cells, seed_vertices), axis=1))
        # ADAPTED from main.ipynb cell 3, lines 20-118: shortest paths from
        # supporting cells determine a build-direction field. The original
        # scalar radial gradient is generalized to a 3D direction per cell.
        notebook_field = radial or support_points is None or not len(support_points)
        predecessor = None
        if notebook_field:
            graph = nx.Graph()
            graph.add_nodes_from(range(len(self.cells)))
            if len(ii):
                graph.add_weighted_edges_from(zip(ii.tolist(), jj.tolist(), edge_weights.tolist()))
            distance, paths = nx.multi_source_dijkstra(graph, set(seeds))
            if len(distance) != len(self.cells):
                raise PlanningError("DISCONNECTED_FIELD", "Some tetrahedra cannot reach the chunk's supporting surface")
        else:
            from .field_operators import preferred_ancestors, support_predecessors_csr
            distance, predecessor = support_predecessors_csr(ii, jj, edge_weights, len(self.cells), seeds)
            if not np.isfinite(distance).all():
                raise PlanningError("DISCONNECTED_FIELD", "Some tetrahedra cannot reach the chunk's supporting surface")
        # Exact independent nearest-point queries in bounded point batches.
        # Trimesh's point/triangle expansion must not grow with every cell.
        if reused_faces is None:
            near_faces = _nearest_field_faces(mesh, centers, audit)
            if domain_cache is not None:
                entry = domain_cache[mesh_permutation]
                domain_cache[mesh_permutation] = (*entry[:3], near_faces)
        else:
            # A proper rigid transform preserves the closest-face distance
            # and face order. Use the face's normal in the new chart.
            near_faces = reused_faces
            audit.emit('field_nearest_faces_reused', 'Reused nearest boundary faces in a rigid chart',
                       level='DEBUG', data={'cells':len(centers), 'variant':mesh_permutation})
        normals = mesh.face_normals[near_faces]
        overhang = normals[:, 2] < -np.sin(np.deg2rad(settings.max_overhang))
        target = np.zeros((len(self.cells), 3))
        weights = np.full(len(self.cells), 0.05)
        reentrant = support_points is not None and len(support_points) > 0 and zmin < np.min(np.asarray(support_points)[:, 2])-settings.chord_tolerance
        # ADAPTED from main.ipynb cell 3, lines 20-118 and cell 4,
        # lines 111-216. Keep scalar ancestor selection and its exact cutoff.
        from .field_operators import assign_support_rotations
        pending = []
        for i in range(len(self.cells)):
            if not (overhang[i] or reentrant):
                continue
            if predecessor is None:
                path = paths[i]
                if len(path) <= 1:
                    continue
                preferred = max(0, len(path)-4)
                ancestors = path[preferred:-1] + path[:preferred][::-1]
            else:
                if predecessor[i] < 0:
                    continue
                ancestors = preferred_ancestors(predecessor, i)
            for ancestor in ancestors:
                displacement = centers[i]-centers[ancestor]
                if np.linalg.norm(displacement) >= PATH_POSITION_EPSILON:
                    break
            else:
                if predecessor is not None:
                    path = [i]
                    while predecessor[path[-1]] >= 0:
                        path.append(int(predecessor[path[-1]]))
                    path.reverse()
                raise PlanningError("FIELD_SUPPORT_DIRECTION", "Supporting cells do not define a resolved direction", cell=i, support_path=path)
            target[i] = displacement
            pending.append(i)
            if len(pending) == 4096:
                assign_support_rotations(target, weights, pending, settings.field_angle, reentrant)
                pending.clear()
                audit.checkpoint()
        if pending:
            assign_support_rotations(target, weights, pending, settings.field_angle, reentrant)
        weights[seeds] = 100
        target[seeds] = 0
        # ADAPTED from main.ipynb cell 4, lines 111-216, optimize_rotations.
        # Solve actual quadratic residuals, rather than passing squared losses
        # to least_squares (which squared them again in the notebook).
        from .field_operators import graph_laplacian,centered_cells
        laplacian = graph_laplacian(pairs,len(self.cells))
        lhs = diags(weights)+settings.field_smoothing*laplacian
        if notebook_field:
            from .notebook_field import rotation_vectors as notebook_rotations
            rotation_vectors = notebook_rotations(self.original, self.cells, centers, pairs, paths, distance, seeds, settings, audit)
            objective = "main.ipynb radial field; squared residuals and steep-overhang compensation"
        else:
            # The same sparse smoothing operator applies to all three
            # rotation coordinates (main.ipynb cell 4, lines 111-216).
            rotation_vectors = spsolve(lhs.tocsc(), weights[:, None]*target)
            if settings.instruction_shortcut_version >= 5:
                rotation_vectors *= settings.field_multiplier
                magnitudes = np.linalg.norm(rotation_vectors, axis=1)
                rotation_vectors *= np.minimum(1., np.deg2rad(settings.field_angle)/np.maximum(magnitudes, 1e-30))[:,None]
            objective = "sum_i w_i ||r_i-r_target_i||² + lambda sum_(i,j) ||r_i-r_j||²"
        audit.emit("rotation_field", "Solved support-aware smooth rotation field", data={"cells": len(self.cells), "maximum_angle": float(np.degrees(np.linalg.norm(rotation_vectors, axis=1)).max())}, math={"objective": objective, "rotations": rotation_vectors, "neighbors": pairs}, visual={"field_points": centers, "field_vectors": Rotation.from_rotvec(-rotation_vectors).apply(np.tile([0., 0, 1], (len(centers), 1)))})
        old_edges = np.transpose(self.original[self.cells[:, 1:]]-self.original[self.cells[:, 0, None]], (0, 2, 1))
        old_det = np.linalg.det(old_edges)
        invalid_cells = (old_det == 0) | ~np.isfinite(old_det)
        if np.any(invalid_cells):
            raise PlanningError("FIELD_SINGULAR_CELL", "The original tetrahedral domain contains a singular or nonfinite cell",
                                count=int(invalid_cells.sum()), cells=np.flatnonzero(invalid_cells)[:32])
        from .field_normals import cell_shape_quality
        cell_quality = cell_shape_quality(self.original, self.cells)
        tetrahedral_volume = float(np.abs(old_det).sum()/6)
        if abs(tetrahedral_volume-mesh.volume) > max(mesh.volume*1e-4, 1e-5):
            raise PlanningError("TET_VOLUME_MISMATCH", "Tetrahedralization changed enclosed volume; cavities or invalid boundaries require a different domain", source_volume=mesh.volume, tetrahedral_volume=tetrahedral_volume)
        # ADAPTED from main.ipynb cell 7, lines 1-114, calculate_deformation:
        # N=I-1/4, minimize centered vertex compatibility. This is linear with
        # fixed rotations; sparse LSQR replaces the notebook's nonlinear fit.
        a = centered_cells(self.cells,len(self.original))
        fixed = np.unique(seed_vertices)
        free = np.setdiff1d(np.arange(len(self.original)), fixed)
        fixed_positions = self.original[fixed].copy()
        curved_support = support_points is not None and len(support_points) > 0 and np.ptp(np.asarray(support_points)[:, 2]) > settings.chord_tolerance
        if curved_support and not preserve_contact:
            # Additional boundary constraint (new, not present in main.ipynb):
            # flatten a graph-like supporting surface in the slicing domain.
            # Its original curvature returns through the inverse field map.
            fixed_positions[:, 2] = 0
            audit.emit("substrate", "Flattening the curved attachment in the slicing domain", math={"original_contact": self.original[fixed], "flattened_contact": fixed_positions})
        free_operator = a[:, free]
        fixed_displacement = a[:, fixed] @ (fixed_positions-self.original[fixed])
        direct_compatibility = None
        direct_chart = self._contact_mode == 'preserve'
        if direct_chart:
            from .field_operators import DirectLeastSquares
            direct_compatibility = DirectLeastSquares(free_operator)
        centered = self.original[self.cells]-centers[:, None, :]
        # Keep a reproducible domain even when no candidate can be accepted.
        audit.set_state("field_domain", {"original": self.original, "cells": self.cells,
                        "fixed_vertices": fixed, "fixed_positions": fixed_positions,
                        "rotation_vectors": rotation_vectors})
        audit.emit("field_domain_check", "Preparing geometry candidates; machine reachability has not been tested",
                   data={"phase": "geometry_preparation", "kinematics_evaluated": False,
                         "cells": len(self.cells), "fixed_vertices": len(fixed), "free_vertices": len(free),
                         "direct_compatibility": direct_compatibility.status if direct_compatibility is not None else None})
        from .chunks import _support_transition
        from .deformation import GradientDeformation, untangle_local
        gradient_solver = None
        attempts = []
        accepted = False
        nonfolding = False
        selected_method = None
        self.shear_chart = None
        layer_domain = None
        parent_surface_index = None
        tilt_candidates = []
        near_miss_retry = None
        height_retry = None
        boundary = _TetrahedralBoundary(grid)
        accepted_forward_normals = None
        support_minimum = float(fixed_positions[:, 2].min()) if support_points is not None and len(support_points) else zmin
        minimum_build_z = support_minimum-settings.chord_tolerance
        repair_movement_limit = max(settings.chord_tolerance, min(.5, settings.layer_height))

        @timed('field.inspect_candidate')
        def inspect(candidate, method, fraction, solver=None, *, allow_tilt=False):
            nonlocal nonfolding, layer_domain, accepted_forward_normals, height_retry, near_miss_retry, substrate
            nonlocal parent_surface_index
            edges = np.transpose(candidate[self.cells[:, 1:]]-candidate[self.cells[:, 0, None]], (0, 2, 1))
            ratios = np.linalg.det(edges)/old_det
            finite = bool(np.isfinite(candidate).all() and np.isfinite(ratios).all())
            valid = finite and bool(np.all((ratios > 0.05) & (ratios <= MAXIMUM_VOLUME_STRETCH)))
            above = finite and float(candidate[:, 2].min()) >= minimum_build_z
            record = {"method": method, "strength": fraction, "finite": finite,
                      "minimum_volume_ratio": float(ratios.min()),
                      "maximum_volume_ratio": float(ratios.max()),
                      "folded_or_collapsed_cells": int(np.count_nonzero(ratios <= 0.05)),
                      "overstretched_cells": int(np.count_nonzero(ratios > MAXIMUM_VOLUME_STRETCH)),
                      "worst_cells": np.argsort(ratios)[:8], "minimum_z": float(candidate[:, 2].min()),
                      "support_minimum_z": support_minimum, "above_substrate": above,
                      "solver": solver, "supported_order": None}
            surface_mesh = None
            normal_coherent = True
            if valid and above:
                nonfolding = True
                if settings.instruction_shortcut_version>=5:
                    cell_inverse = np.linalg.inv(edges)
                    jacobians=old_edges@cell_inverse
                    gradients=np.linalg.solve(jacobians.transpose(0,2,1),np.broadcast_to([[[0.],[0.],[1.]]],(len(self.cells),3,1)))[...,0]
                    normals=unit(gradients)
                    from .field_normals import coherent_vertex_normals
                    try:
                        averaged,normal_statistics=coherent_vertex_normals(
                            self.original,self.cells,normals,np.abs(old_det),quality=cell_quality)
                    except TypeError as exc:
                        if 'quality' not in str(exc):raise
                        averaged,normal_statistics=coherent_vertex_normals(
                            self.original,self.cells,normals,np.abs(old_det))
                    dots=np.einsum('ij,ikj->ik',normals,averaged[self.cells])
                    normal_coherent=bool(np.all(dots>1e-6))
                    record['minimum_forward_normal_cosine']=float(dots.min())
                    record['normal_coherent']=normal_coherent
                    record['normal_smoothing']=normal_statistics
                    conflicts = normal_statistics.get('forward_conflicts')
                    if conflicts and height_retry is None:
                        height_retry = (candidate.copy(), fraction, method, conflicts)
                record['layer_order_evaluated']=normal_coherent
                if normal_coherent:
                    surface_mesh = boundary.mesh(candidate)
                    extra_support = None
                    support_diagnostics = {}
                    if preserve_contact:
                        if layer_domain is None:
                            from .field_spacing import LayerDomain
                            from .proximity import SurfaceIndex, indexed_parent
                            substrate = indexed_parent(substrate)
                            layer_domain = LayerDomain(self.original, self.cells)
                            parent_surface_index = SurfaceIndex(substrate)
                        from .field_substrate import parent_witness
                        extra_support = parent_witness(candidate, self.original, self.cells, jacobians,
                                                       averaged, substrate, settings, audit, support_diagnostics,
                                                       layer_domain=layer_domain, cell_inverse=cell_inverse,
                                                       build_gradient=gradients, allow_tilt=allow_tilt,
                                                       chart_to_chunk=chart_to_source,
                                                       surface_index=parent_surface_index)
                    try:
                        transition = _support_transition(surface_mesh, settings,
                                                         initial_bed=not curved_support and not preserve_contact,
                                                         extra_support=extra_support, diagnostics=support_diagnostics,
                                                         printed_footprint=preserve_contact)
                        record["supported_order"] = transition is None
                        record["first_unsupported_height"] = None if transition is None else transition[0]
                        if transition is not None:
                            record["unsupported_section"] = support_diagnostics
                            excess = support_diagnostics.get('excess_area_mm2')
                            if (not allow_tilt and not method.endswith('_phase_scale')
                                    and settings.instruction_shortcut_version >= 6
                                    and excess is not None
                                    and settings.line_width**2 < excess <= 1.25*settings.line_width**2
                                    and (near_miss_retry is None or excess < near_miss_retry[0])):
                                near_miss_retry = (excess, candidate.copy(), method, fraction, solver,
                                                   float(ratios.min()), float(ratios.max()))
                            miss = support_diagnostics.get('first_parent_miss')
                            if miss and not allow_tilt and settings.instruction_shortcut_version >= 6:
                                score = (miss['nearest_surface_distance_mm']/max(miss['height_mm'], 1e-12),
                                         support_diagnostics['excess_area_mm2'])
                                if len(tilt_candidates) < 3 or score < tilt_candidates[-1][0]:
                                    tilt_candidates.append((score, candidate.copy(), method, fraction, solver))
                                    tilt_candidates.sort(key=lambda item:item[0])
                                    del tilt_candidates[3:]
                        if allow_tilt:
                            record['tilted_parent_witnesses'] = support_diagnostics.get('tilted_parent_witnesses', 0)
                    except PlanningError as exc:
                        if exc.code != 'OPEN_CONTOUR':
                            raise
                        record['layer_order_evaluated'] = False
                        record['section_error'] = {'code':exc.code,'message':str(exc),'details':exc.details}
            record["accepted"] = bool(valid and above and record["supported_order"] and normal_coherent)
            if record["accepted"] and settings.instruction_shortcut_version >= 5:
                accepted_forward_normals = normals, averaged, normal_statistics
            attempts.append(record)
            audit.emit("deformation_candidate", "Accepted field candidate" if record["accepted"] else "Rejected field candidate",
                       level="INFO" if record["accepted"] else "WARNING", data=record,
                       math={"acceptance": f"all finite; 0.05 < det(E_new)/det(E_old) <= {MAXIMUM_VOLUME_STRETCH:g} for every cell; min(z) >= substrate_min - chord_tolerance; deformed layers supported",
                             "strength": fraction, "method": method,
                             "gradient_energy": "sum_c |det(E_old)|/6 * ||E_new*inverse(E_old) - R_c||_F^2",
                             "repair_energy": "min 0.5*||delta/movement_limit||^2, subject to det ratios >= 0.051 in every incident cell; fixed contact vertices unchanged"})
            return record["accepted"], edges, ratios, surface_mesh

        geodesic_retry = None

        def inspect_geodesic(geodesic_base, statistics, coordinate_scale):
            nonlocal accepted, warped, new_edges, ratios, surface_mesh, fraction, selected_method
            low = float(fixed_positions[:, 2].min())
            warped = geodesic_base.copy()
            warped[:,2] = low+(warped[:,2]-low)*coordinate_scale
            warped[fixed] = fixed_positions
            repaired, repair_statistics = untangle_local(self.original,self.cells,old_det,warped,fixed,audit,
                repair_movement_limit, max_bad_cells=128,max_vertices=256,max_affected=12000,
                minimum_z=minimum_build_z, max_ratio=MAXIMUM_VOLUME_STRETCH,
                defer_large_solve=self._defer_large_repairs)
            if repair_statistics.get('reason') == 'deferred_large_repair':
                self._has_deferred_repairs = True
            if repaired is not None:warped = repaired
            fraction = 1.
            accepted,new_edges,ratios,surface_mesh = inspect(warped,'geodesic_build_coordinate',fraction,
                {**statistics,'repair':repair_statistics,'build_coordinate_scale':coordinate_scale})
            if accepted:
                selected_method = 'geodesic_build_coordinate'

        def try_geodesic():
            nonlocal gradient_solver, geodesic_retry
            from .deformation import attachment_coordinate, geodesic_build_candidate
            if gradient_solver is None:
                gradient_solver = GradientDeformation(self.original, self.cells, old_edges, old_det, fixed,
                                                      fixed_positions, direct=direct_chart)
            coordinate = attachment_coordinate(self.original, self.cells, fixed, fixed_positions, audit)
            flat_fixed = len(fixed_positions) > 0 and float(np.ptp(fixed_positions[:, 2])) <= 1e-12
            for distance_smoothing in (0.,.01,.1,1.):
                warped, statistics = geodesic_build_candidate(self.original,self.cells,old_edges,old_det,
                                                              fixed,fixed_positions,audit,settings.field_angle,distance_smoothing,
                                                          gradient_solver=gradient_solver, coordinate=coordinate)
                if warped is None:continue
                geodesic_base = warped.copy()
                base_ratios = None
                if flat_fixed:
                    base_edges = np.transpose(geodesic_base[self.cells[:, 1:]]-geodesic_base[self.cells[:, 0, None]], (0, 2, 1))
                    base_ratios = np.linalg.det(base_edges)/old_det
                for coordinate_scale in (1.,1.25,1.5,2.):
                    if flat_fixed and coordinate_scale > 1. and np.isfinite(base_ratios).all():
                        # Scaling only Z by s>1 about a flat fixed plane multiplies
                        # every cell determinant ratio by exactly s. Strictly
                        # negative cells remain negative (and exceed the repair
                        # cap), and non-folded cells exceeding MAXIMUM_VOLUME_STRETCH
                        # can only stretch further.
                        if int(np.count_nonzero(base_ratios <= 0.)) > 128:
                            break
                        if float(base_ratios.min()) > .05 and coordinate_scale*float(base_ratios.max()) > MAXIMUM_VOLUME_STRETCH:
                            break
                    inspect_geodesic(geodesic_base, statistics, coordinate_scale)
                    if accepted:
                        return
                if settings.instruction_shortcut_version >= 6:
                    section = attempts[-1].get('unsupported_section', {})
                    excess = section.get('excess_area_mm2')
                    if (excess is not None and settings.line_width**2 < excess <= 1.1*settings.line_width**2
                            and (geodesic_retry is None or excess < geodesic_retry[0])):
                        geodesic_retry = (excess, geodesic_base, statistics)

        prefer_geodesic=bool(settings.instruction_shortcut_version>=5 and settings.prefer_geodesic_fields
                             and support_points is not None and len(support_points))
        if prefer_geodesic:try_geodesic()
        strengths = ([1., 1.25, 1.5, 2., *[.5**i for i in range(1,8)]]
                     if settings.instruction_shortcut_version >= 5 else [.5**i for i in range(8)])
        if self._contact_mode=='preserve':strengths=[0.,*strengths]
        prev_compat_x = [None, None, None]
        prev_compat_b = [None, None, None]
        prev_compat_bsq = [0., 0., 0.]
        for attempt, fraction in enumerate(strengths):
            if accepted:break
            audit.checkpoint()
            if attempt == 1 and not direct_chart:
                # Keep the configured first proposal on its existing solve.
                # Once it fails, the remaining strengths share the same
                # sparse operator even in the original attachment frame.
                from .field_operators import DirectLeastSquares
                direct_compatibility = DirectLeastSquares(free_operator)
                if direct_compatibility.factor is not None:
                    direct_chart = True
                    audit.emit("field_compatibility", "Reusing sparse factors after the first chart proposal failed",
                               level="DEBUG", data={"free_vertices": len(free)})
            scaled_rotations = rotation_vectors*fraction
            if settings.instruction_shortcut_version >= 5:
                magnitudes = np.linalg.norm(scaled_rotations,axis=1)
                scaled_rotations *= np.minimum(1., np.deg2rad(settings.field_angle)/np.maximum(magnitudes,1e-30))[:,None]
            matrices = Rotation.from_rotvec(scaled_rotations).as_matrix()
            identity = (fraction == 0. and np.array_equal(fixed_positions, self.original[fixed]))
            if identity:
                accepted, new_edges, ratios, surface_mesh = inspect(self.original, 'undeformed_attachment', fraction)
                if accepted:
                    # Use a separate array, as for the solved deforming paths.
                    warped = self.original.copy()
                    selected_method = 'undeformed_attachment'
                continue
            # ADAPTED from main.ipynb cell 7, lines 1-114: retain its
            # centered-cell compatibility objective and exact contact vertices.
            rhs = (np.einsum("nij,nkj->nki", matrices, centered)-centered).reshape(-1, 3)
            rhs -= fixed_displacement
            linear = self.original.copy(); linear[fixed] = fixed_positions
            solver_statistics = []
            linear_ok = True
            solved = direct_compatibility.solve(rhs) if direct_compatibility is not None else None
            if solved is not None:
                linear[free] += solved
                solver_statistics = {"solver": "verified_sparse_factorization"}
            else:
                for d in range(3):
                    b = rhs[:, d]
                    if not np.any(b):
                        solver_statistics.append({"coordinate": d, "status": 0, "iterations": 0})
                        continue
                    x0 = None
                    prev_x = prev_compat_x[d]
                    prev_bsq = prev_compat_bsq[d]
                    if prev_x is not None and prev_bsq > 0.:
                        alpha = float(np.dot(b, prev_compat_b[d]) / prev_bsq)
                        if np.isfinite(alpha) and alpha != 0.:
                            x0 = alpha * prev_x
                    result = lsqr(free_operator, b, atol=1e-9, btol=1e-9, iter_lim=3000, x0=x0)
                    solver_statistics.append({"coordinate": d, "status": result[1], "iterations": result[2]})
                    if result[1] not in (0, 1, 2): linear_ok = False
                    elif np.isfinite(result[0]).all():
                        bsq = float(np.dot(b, b))
                        if bsq > 0. and np.isfinite(bsq):
                            prev_compat_x[d] = result[0]
                            prev_compat_b[d] = b.copy()
                            prev_compat_bsq[d] = bsq
                    linear[free, d] += result[0]
            candidates = []
            if attempt == 0 and linear_ok and np.any(rotation_vectors) and len(free):
                from .notebook_field import refine_deformation
                displacement = refine_deformation(a, free, self.cells, rhs, linear[free]-self.original[free], audit)
                candidates.append((self.original.copy(), "quartic_compatibility", solver_statistics))
                candidates[-1][0][fixed] = fixed_positions
                candidates[-1][0][free] += displacement
            if linear_ok:
                candidates.append((linear, "linear_compatibility", solver_statistics))
            for warped, method, statistics in candidates:
                accepted, new_edges, ratios, surface_mesh = inspect(warped, method, fraction, statistics)
                if accepted: selected_method = method; break
            if not accepted:
                # A separate shape-aware energy penalizes gradient distortion
                # in thin cells instead of immediately sacrificing field angle.
                if gradient_solver is None:
                    gradient_solver = GradientDeformation(self.original, self.cells, old_edges, old_det, fixed,
                                                          fixed_positions, direct=direct_chart)
                warped, statistics = gradient_solver.solve(matrices, audit)
                if warped is not None:
                    accepted, new_edges, ratios, surface_mesh = inspect(warped, "volume_weighted_gradient", fraction, statistics)
                    if accepted: selected_method = "volume_weighted_gradient"
                    elif np.isfinite(warped).all():
                        repaired, repair_statistics = untangle_local(self.original, self.cells, old_det, warped, fixed, audit,
                            repair_movement_limit, ratios=ratios, minimum_z=minimum_build_z,
                            max_ratio=MAXIMUM_VOLUME_STRETCH, defer_large_solve=self._defer_large_repairs)
                        if repair_statistics.get('reason') == 'deferred_large_repair':
                            self._has_deferred_repairs = True
                        if repaired is not None:
                            warped = repaired
                            accepted, new_edges, ratios, surface_mesh = inspect(warped, "gradient_local_untangling", fraction, repair_statistics)
                            if accepted: selected_method = "gradient_local_untangling"
                        elif repair_statistics.get("attempted"):
                            audit.emit("deformation_repair", "Local cell repair did not converge; candidate remains rejected",
                                       level="WARNING", data={"strength": fraction, **repair_statistics})
            if accepted: break
        if (not accepted and not prefer_geodesic and settings.instruction_shortcut_version>=5
                and support_points is not None and len(support_points)):
            try_geodesic()
        if not accepted and height_retry is not None:
            from .field_normals import propose_forward_heights
            audit.checkpoint()
            base, fraction, prior_method, conflicts = height_retry
            proposal = propose_forward_heights(self.original,self.cells,base,fixed,conflicts,
                                               minimum_build_z,min(settings.chord_tolerance,repair_movement_limit))
            if proposal is not None:
                warped, statistics = proposal
                statistics['prior_method'] = prior_method
                accepted,new_edges,ratios,surface_mesh = inspect(
                    warped,'forward_height_repair',fraction,statistics)
                if accepted:
                    selected_method = 'forward_height_repair'
            if not accepted and curved_support and not preserve_contact:
                audit.checkpoint()
                anchored = propose_forward_heights(self.original,self.cells,base,fixed,conflicts,
                    support_minimum,min(settings.chord_tolerance,repair_movement_limit),anchor=True)
                if anchored is not None:
                    rooted, statistics = anchored
                    for scale in (1.,2.,4.,8.):
                        audit.checkpoint()
                        warped = rooted.copy()
                        warped[:,2] = support_minimum + (rooted[:,2]-support_minimum)*scale
                        warped[fixed] = fixed_positions
                        accepted,new_edges,ratios,surface_mesh = inspect(
                            warped,'anchored_forward_height',fraction,
                            dict(statistics,prior_method=prior_method,build_coordinate_scale=scale))
                        if accepted:
                            selected_method = 'anchored_forward_height'
                            break
                        if attempts[-1]['supported_order'] is not False:
                            break
        if not accepted:
            for _, warped, method, fraction, statistics in tilt_candidates:
                audit.checkpoint()
                accepted, new_edges, ratios, surface_mesh = inspect(warped, method, fraction, statistics, allow_tilt=True)
                if accepted:
                    selected_method = method
                    break
        if not accepted and geodesic_retry is not None:
            # Section phase can change non-monotonically with build scale.
            # Try one shorter chart only after the existing alternatives.
            audit.checkpoint()
            _, base, statistics = geodesic_retry
            inspect_geodesic(base, statistics, 1.95)
        if not accepted and near_miss_retry is not None and len(fixed_positions) > 0:
            # A valid, non-folded candidate can miss support by a tiny margin
            # solely because of section phase or borderline overhang slope.
            # On a flat attachment plane, affine Z-scaling keeps every fixed
            # vertex exact and multiplies every cell ratio by the exact scale.
            # On a non-flat attachment, ramp only z > max(fixed z) so every
            # fixed contact vertex stays unchanged, then run full inspect().
            _, nm_base, nm_method, nm_fraction, nm_solver, nm_min_r, nm_max_r = near_miss_retry
            flat_nm = float(np.ptp(fixed_positions[:, 2])) <= 1e-12
            if flat_nm:
                low_z = float(fixed_positions[:, 2].min())
                for scale in (0.95, 1.05, 1.15, 1.25, 1.5):
                    if nm_min_r * scale <= 0.05 or nm_max_r * scale > MAXIMUM_VOLUME_STRETCH:
                        continue
                    audit.checkpoint()
                    scaled = nm_base.copy()
                    scaled[:, 2] = low_z + (scaled[:, 2] - low_z) * scale
                    scaled[fixed] = fixed_positions
                    meta = {**(nm_solver if isinstance(nm_solver, dict) else {'base_solver': nm_solver}),
                            'base_method': nm_method, 'build_coordinate_scale': scale, 'flat_affine': True}
                    accepted, new_edges, ratios, surface_mesh = inspect(
                        scaled, f"{nm_method}_phase_scale", nm_fraction, meta)
                    if accepted:
                        warped, fraction, selected_method = scaled, nm_fraction, f"{nm_method}_phase_scale"
                        break
            else:
                z_top = float(fixed_positions[:, 2].max())
                if float(nm_base[:, 2].max()) > z_top + 2.0 * settings.layer_height:
                    above_top = nm_base[:, 2] > z_top
                    best_nm = None
                    best_nm_tilt = None
                    for scale in (1.05, 1.15, 1.25, 1.35, 1.45):
                        audit.checkpoint()
                        scaled = nm_base.copy()
                        scaled[above_top, 2] = z_top + (scaled[above_top, 2] - z_top) * scale
                        scaled[fixed] = fixed_positions
                        meta = {**(nm_solver if isinstance(nm_solver, dict) else {'base_solver': nm_solver}),
                                'base_method': nm_method, 'build_coordinate_scale': scale, 'flat_affine': False}
                        accepted, new_edges, ratios, surface_mesh = inspect(
                            scaled, f"{nm_method}_phase_scale", nm_fraction, meta)
                        if accepted:
                            warped, fraction, selected_method = scaled, nm_fraction, f"{nm_method}_phase_scale"
                            break
                        last = attempts[-1]
                        if last.get('overstretched_cells', 0) > 0 or last.get('folded_or_collapsed_cells', 0) > 0:
                            break
                        sec = last.get('unsupported_section') or {}
                        ex = sec.get('excess_area_mm2')
                        if ex is not None and (best_nm is None or ex < best_nm[0]):
                            best_nm = (ex, scale)
                        if (ex is not None and sec.get('first_parent_miss')
                                and ex <= 1.25 * settings.line_width**2
                                and (best_nm_tilt is None or ex < best_nm_tilt[0])):
                            best_nm_tilt = (ex, scaled, meta)
                    if not accepted and best_nm is not None and best_nm[0] <= 1.1 * settings.line_width**2:
                        base_s = best_nm[1]
                        for delta in (-0.02, 0.02, 0.04):
                            scale = round(base_s + delta, 4)
                            if scale <= 1.0:
                                continue
                            audit.checkpoint()
                            scaled = nm_base.copy()
                            scaled[above_top, 2] = z_top + (scaled[above_top, 2] - z_top) * scale
                            scaled[fixed] = fixed_positions
                            meta = {**(nm_solver if isinstance(nm_solver, dict) else {'base_solver': nm_solver}),
                                    'base_method': nm_method, 'build_coordinate_scale': scale,
                                    'flat_affine': False, 'phase_refinement': True}
                            accepted, new_edges, ratios, surface_mesh = inspect(
                                scaled, f"{nm_method}_phase_scale", nm_fraction, meta)
                            if accepted:
                                warped, fraction, selected_method = scaled, nm_fraction, f"{nm_method}_phase_scale"
                                break
                            last = attempts[-1]
                            sec = last.get('unsupported_section') or {}
                            ex = sec.get('excess_area_mm2')
                            if (ex is not None and sec.get('first_parent_miss')
                                    and ex <= 1.25 * settings.line_width**2
                                    and (best_nm_tilt is None or ex < best_nm_tilt[0])):
                                best_nm_tilt = (ex, scaled, meta)
                    if not accepted and best_nm_tilt is not None:
                        audit.checkpoint()
                        _, scaled_t, meta_t = best_nm_tilt
                        accepted, new_edges, ratios, surface_mesh = inspect(
                            scaled_t, f"{nm_method}_phase_scale", nm_fraction, meta_t, allow_tilt=True)
                        if accepted:
                            warped, fraction, selected_method = scaled_t, nm_fraction, f"{nm_method}_phase_scale"
        if (not accepted and settings.instruction_shortcut_version >= 6
                and not curved_support and float(np.ptp(fixed_positions[:, 2])) <= settings.chord_tolerance):
            # Original bounded fallback, not extracted from main.ipynb.  An
            # affine height shear above the fixed build plane turns horizontal
            # overhangs into printable slopes.  Each proposal still passes the
            # unchanged fold, substrate, forward-normal and layer-order gates.
            from .shear_chart import shear_candidates, apply_shear, overhang_slopes
            audit.checkpoint()
            bed_z = float(np.median(fixed_positions[:, 2]))
            surface = boundary.mesh(self.original)
            slopes, _ = overhang_slopes(surface, settings, bed_z)
            proposals = []
            if len(slopes):
                try:
                    original_transition = _support_transition(surface, settings,
                                                              initial_bed=not curved_support and not preserve_contact,
                                                              printed_footprint=preserve_contact)
                except PlanningError as exc:
                    if exc.code != 'OPEN_CONTOUR':
                        raise
                    original_transition = None
                if original_transition is not None:
                    # Keep every cell touching the fixed plane unshifted so the
                    # first layer planes keep their original clearance.  End the
                    # ramp two layers below the first unsupported original layer
                    # so overhanging cells stay in the shear-null region.
                    incident = np.any(np.isin(self.cells, fixed), axis=1)
                    contact_top = float(self.original[np.unique(self.cells[incident]), 2].max())
                    ramp_end = float(original_transition[0]) - 2.0 * settings.layer_height
                    proposals = shear_candidates(surface, settings, bed_z, ramp_start=contact_top,
                                                 ramp_end=ramp_end)
            if proposals:
                audit.emit("field_shear_search", "Trying bounded affine height-shear chart candidates",
                           level="WARNING", data={"bed_z_mm": bed_z,
                               "first_unsupported_original_mm": float(original_transition[0]),
                               "proposals": len(proposals),
                               "best_uncovered_overhang_area_mm2": proposals[0]["uncovered_overhang_area_mm2"],
                               "ramp_start_mm": proposals[0]["ramp_start_mm"],
                               "ramp_end_mm": proposals[0]["ramp_end_mm"]})
            for index, proposal in enumerate(proposals):
                if accepted: break
                audit.checkpoint()
                candidate = apply_shear(self.original, fixed, fixed_positions, proposal)
                accepted, new_edges, ratios, surface_mesh = inspect(
                    candidate, "affine_height_shear", 1., {"proposal": index, **proposal})
                if accepted:
                    warped, fraction, selected_method = candidate, 1., "affine_height_shear"
                    from .shear_chart import chart_parameters
                    self.shear_chart = chart_parameters(proposal, self.original)
                    break
        audit.set_state("field_attempts", attempts)
        if not accepted:
            if any(not r.get('normal_coherent',True) for r in attempts):
                code='FIELD_NORMAL_CHART'
                reason='Some noninverting field candidates fail the shared forward-normal check; their layer ordering was not evaluated. No candidate passed all chart checks within the search.'
            elif any(r.get("section_error") for r in attempts) and not any(
                    r["supported_order"] is not None for r in attempts):
                code = "OPEN_CONTOUR"
                reason = "No candidate with evaluated section order produced closed contours within the chart search."
            elif nonfolding:
                code = "FIELD_REQUIRES_SUPPORT"
                evaluated = [record for record in attempts if record["supported_order"] is not None]
                first = evaluated[0]
                height = first["first_unsupported_height"]
                reason = (f"All {len(evaluated)} valid rotation-field shapes failed the layer overlap check."
                          f" In the first shape ({first['strength']:.1%} rotation strength), the section"
                          f" above {height:.3f} mm in deformed coordinates extends beyond the previous section's"
                          f" {settings.max_overhang:g}° overhang allowance.")
            elif any(record['finite'] and record['minimum_volume_ratio']>.05
                     and record.get('maximum_volume_ratio', 0.)>MAXIMUM_VOLUME_STRETCH
                     for record in attempts):
                code = 'FIELD_CHART_SEARCH'
                reason = ('Noninverting field candidates were found, but every candidate expands at least one'
                          f' tetrahedron beyond the {MAXIMUM_VOLUME_STRETCH:g}x bounded volume ratio. Smaller'
                          ' attached pieces or a different attachment coordinate chart are needed.')
            elif any(record['finite'] and record['minimum_volume_ratio']>.05 for record in attempts):
                code = 'FIELD_SUBSTRATE_ORDER'
                reason = ('Noninverting field candidates were found, but they begin below the attachment\'s'
                          ' initial build coordinate beyond the chord tolerance. A different partition or'
                          ' attachment coordinate chart is needed; this is not a tetrahedral fold finding.')
            else:
                code = "FIELD_FOLD"
                reason = (f"None of the {len(attempts)} tested rotation-field shapes preserved each tetrahedron's"
                          " orientation and more than 5% of its original volume.")
            raise PlanningError(code, reason+" Geometry preparation stopped before checking machine reachability.",
                                phase="geometry_preparation", kinematics_evaluated=False,
                                machine_printability="undetermined", supports_proven_necessary=False, candidates=attempts)
        if fraction < 1:
            audit.emit("deformation", "Field deformation accepted at reduced strength", level="WARNING", data={"strength": fraction, "method": selected_method})
        self.warped = warped
        try:
            self.cell_inverses = np.linalg.inv(new_edges)
        except np.linalg.LinAlgError as exc:
            raise PlanningError("FIELD_SINGULAR_CELL", "The deformed tetrahedral domain cannot be inverted") from exc
        if not np.isfinite(self.cell_inverses).all():
            raise PlanningError("FIELD_SINGULAR_CELL", "The deformed tetrahedral inverse exceeds the numerical range")
        from .field_spacing import cell_bounds_index
        bounds_min = warped[self.cells].min(axis=1)
        bounds_max = warped[self.cells].max(axis=1)
        self.cell_index = cell_bounds_index(bounds_min, bounds_max)
        self._cell_window = _CellWindow(self.cell_index, bounds_min, bounds_max,
                                        max(settings.layer_height, 4*settings.chord_tolerance))
        self.grid = pv.UnstructuredGrid(grid.cells, grid.celltypes, warped)
        self.mesh = surface_mesh
        self.jacobians = old_edges @ self.cell_inverses
        self.scales = np.linalg.det(self.jacobians)
        self.layer_spacing = None
        if settings.instruction_shortcut_version >= 5:
            from .field_spacing import LayerSpacing
            bed_rooted=support_points is None or not len(support_points)
            self.layer_spacing = LayerSpacing(self.original, warped, self.cells, self.jacobians,
                                             support_plane=zmin if bed_rooted else None,
                                             support_adjustment=settings.chord_tolerance,
                                             gap_allowance=settings.chord_tolerance, domain=layer_domain,
                                             overhang_gap=settings.layer_height*max(1.0,np.tan(np.deg2rad(settings.max_overhang))),
                                             shear_chart=self.shear_chart)
        if not np.isfinite(self.jacobians).all() or not np.isfinite(self.scales).all() or np.any(self.scales <= 0):
            raise PlanningError("FIELD_JACOBIAN", "The inverse field has a nonfinite or nonpositive volume scale")
        try:
            build_gradients = np.linalg.solve(self.jacobians.transpose(0, 2, 1),
                                             np.broadcast_to(np.array([0., 0., 1.])[None, :, None], (len(self.cells), 3, 1)))[..., 0]
            self.normals = unit(build_gradients)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise PlanningError("FIELD_CELL_NORMAL", "A tetrahedral cell does not define a resolved build normal") from exc
        # ADAPTED from main.ipynb cell 17, lines 19-58 and 219-220:
        # the notebook averages cell rotations at shared vertices and then
        # interpolates orientation barycentrically. Use volume-weighted build
        # normals here, so crossing a tetrahedral face does not jump orientation.
        self.vertex_normals = np.zeros_like(self.original)
        vertex_weights = np.zeros(len(self.original))
        cell_weights = np.abs(old_det)
        for corner in range(4):
            np.add.at(self.vertex_normals, self.cells[:, corner], self.normals*cell_weights[:, None])
            np.add.at(vertex_weights, self.cells[:, corner], cell_weights)
        used = vertex_weights > 0
        averages = self.vertex_normals[used]/vertex_weights[used, None]
        unresolved = ~np.isfinite(averages).all(axis=1) | (np.linalg.norm(averages, axis=1) < 1e-12)
        if np.any(unresolved):
            raise PlanningError("FIELD_VERTEX_NORMAL", "Neighbouring field directions cancel at a shared vertex", vertices=np.flatnonzero(used)[unresolved])
        self.vertex_normals[used] = unit(averages)
        if settings.instruction_shortcut_version>=5:
            reused = (accepted_forward_normals is not None
                      and accepted_forward_normals[0].tobytes() == self.normals.tobytes())
            if reused:
                # This exact candidate already evaluated the same constrained
                # vertex normals. Carry the checked result into inverse mapping.
                _, self.vertex_normals, normal_statistics = accepted_forward_normals
            else:
                from .field_normals import coherent_vertex_normals
                try:
                    self.vertex_normals, normal_statistics = coherent_vertex_normals(
                        self.original, self.cells, self.normals, np.abs(old_det), quality=cell_quality)
                except TypeError as exc:
                    if 'quality' not in str(exc):raise
                    self.vertex_normals, normal_statistics = coherent_vertex_normals(
                        self.original, self.cells, self.normals, np.abs(old_det))
            if normal_statistics['unresolved_vertices']:
                raise PlanningError('FIELD_NORMAL_CHART','The field has no shared forward normal at an attachment vertex',**normal_statistics)
            audit.emit('field_normal_cones','Constrained continuous build normals to incident forward hemispheres',
                       data={**normal_statistics, 'reused_accepted_normals': reused})
        audit.emit("deformation", "Deformed volume ready for conventional slicing", data={"minimum_volume_ratio": float(ratios.min()), "maximum_volume_ratio": float(ratios.max()), "strength": fraction, "method": selected_method}, math={"objective": ("sum_c volume_c * ||F_c - R_c||_F^2; exact fixed contact vertices" if selected_method in ("volume_weighted_gradient", "gradient_local_untangling") else ("affine height shear z + w(z)*(p*x+q*y-c); exact fixed contact vertices" if selected_method == "affine_height_shear" else "centered-cell compatibility; exact fixed contact vertices")), "original_vertices": self.original, "deformed_vertices": warped, "cells": self.cells, "J_inverse_map": self.jacobians}, visual={"deformed_mesh": {"vertices": self.mesh.vertices, "faces": self.mesh.faces}})
        audit.set_state("field", {"original": self.original, "warped": self.warped, "cells": self.cells, "cell_inverses": self.cell_inverses, "jacobians": self.jacobians, "scales": self.scales, "normals": self.normals, "vertex_normals": self.vertex_normals, "shear_chart": self.shear_chart, "strength": fraction, "surface_vertices": self.mesh.vertices, "surface_faces": self.mesh.faces})
        # main.ipynb cell 2, lines 126-143 records in-air support paths.
        # Every accepted candidate above has passed the layer-ordering scan;
        # actual deposition support and machine checks remain in Planner.
        audit.emit('field_support_check', 'Accepted candidate passed deformed layer ordering',
                   data={"supported": True, "strength": fraction, "method": selected_method,
                         "first_unsupported_height": None})

    def map_point(self, point, include_height=False):
        # ADAPTED from main.ipynb cell 17, lines 168-222. Signed barycentrics
        # (main.ipynb cell 15, lines 9-33) reject exterior coordinates; unlike
        # the notebook, there is no closest-cell extrapolation or point drop.
        # Exact signed containment also detects nonadjacent overlapping cells.
        # The affine solve adapts main.ipynb cell 15, lines 9-33, vectorized over
        # AABB candidates; unsigned volume weights could conceal this error.
        p = np.asarray(point, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise PlanningError("INVALID_FIELD_POINT", "Inverse mapping requires a finite three-dimensional point", point=p)
        cache = getattr(self,'_point_cache',None)
        key = p.tobytes()
        if cache is not None and key in cache:
            cache.move_to_end(key)
            position, normal, scale, height = cache[key]
            result = (position.copy(), normal.copy(), scale)
            return (*result,height) if include_height else result
        chart = getattr(self, 'shear_chart', None)
        if chart is not None:
            from .shear_chart import analytic_map_point
            original, normal, scale, gradient, inverse_jacobian = analytic_map_point(p, chart)
            height = 1.
            if self.layer_spacing is not None:
                height = float(1 / np.dot(gradient, normal))
                if height <= 0 or not np.isfinite(height):
                    raise PlanningError('FIELD_LAYER_HEIGHT', 'The inverse field has no positive normal layer spacing', point=point)
            if self.audit.settings.log_math or self.audit.settings.record_state:
                self.audit.emit("inverse_map", "Mapped deposition point", level="DEBUG",
                                math={"cell": None, "deformed_point": p, "barycentric": None,
                                      "original_point": original, "normal": normal,
                                      "cell_gradient_normal": normal, "jacobian": inverse_jacobian,
                                      "volume_multiplier": scale, "shear_chart": chart})
            if cache is not None:
                cache[key] = (original.copy(), normal.copy(), scale, height)
                if len(cache)>4096: cache.popitem(last=False)
            result = (original, normal, scale)
            return (*result, height) if include_height else result
        query_lower, query_upper = p-1e-7, p+1e-7
        window = getattr(self, '_cell_window', None)
        candidates = window.candidates(p, query_lower, query_upper) if window is not None else None
        while True:
            from_window = candidates is not None and len(candidates) > 0
            if not from_window:
                candidates = np.fromiter(self.cell_index.intersection(tuple(query_lower)+tuple(query_upper)), dtype=int)
                if not len(candidates):
                    raise PlanningError("FIELD_OUTSIDE", "A deposition point lies outside the deformed tetrahedral domain", point=point)
            tail = np.einsum("nij,nj->ni", self.cell_inverses[candidates], p-self.warped[self.cells[candidates, 0]])
            weights = np.column_stack((1-tail.sum(axis=1), tail))
            lowest, highest = weights.min(axis=1), weights.max(axis=1)
            valid = np.flatnonzero((lowest >= -1e-7) & (highest <= 1+1e-7))
            strict = (lowest > 1e-7) & (highest < 1-1e-7)
            ambiguous = np.count_nonzero(strict) > 1
            if not ambiguous and len(valid):
                best = int(np.argmax(lowest[valid]))
                selected = valid[best]
                if not from_window or len(valid) == 1 or np.count_nonzero(lowest[valid] == lowest[selected]) == 1:
                    break
            # An R-tree query over a larger box can enumerate the same IDs in
            # a different order. Retain the original tie and error diagnostics.
            if from_window:
                candidates = None
                continue
            if ambiguous:
                raise PlanningError("FIELD_AMBIGUOUS", "Deformation overlaps nonadjacent tetrahedra at a deposition point", point=point, cells=candidates[strict])
            raise PlanningError("FIELD_OUTSIDE", "A deposition point lies outside the deformed tetrahedral domain", point=point, candidates=candidates, barycentric=weights)
        cell, bary = int(candidates[selected]), weights[selected]
        indices = self.cells[cell]
        original = bary @ self.original[indices]
        blend = bary @ self.vertex_normals[indices]
        if not np.isfinite(blend).all() or np.linalg.norm(blend) < 1e-12:
            raise PlanningError("FIELD_POINT_NORMAL", "The mapped point has no resolved interpolated normal", point=point, cell=cell, barycentric=bary, blend=blend)
        normal = unit(blend)
        height = 1.
        if self.layer_spacing is not None:
            gradients = getattr(self.layer_spacing, 'gradient', None)
            gradient = gradients[cell] if gradients is not None else np.linalg.solve(self.jacobians[cell].T, [0., 0., 1.])
            height = float(1/np.dot(gradient,normal))
            if height <= 0 or not np.isfinite(height):
                raise PlanningError('FIELD_LAYER_HEIGHT','The inverse field has no positive normal layer spacing',cell=cell)
        if self.audit.settings.log_math or self.audit.settings.record_state:
            self.audit.emit("inverse_map", "Mapped deposition point", level="DEBUG", math={"cell": cell, "deformed_point": point, "barycentric": bary, "original_point": original, "normal": normal, "cell_gradient_normal": self.normals[cell], "jacobian": self.jacobians[cell], "volume_multiplier": self.scales[cell]})
        if cache is not None:
            cache[key] = (original.copy(),normal.copy(),self.scales[cell],height)
            if len(cache)>4096: cache.popitem(last=False)
        result = (original, normal, self.scales[cell])
        return (*result,height) if include_height else result

    @timed('field.map_path')
    def map_path(self, points, settings, audit, thickness=None):
        # ADAPTED from main.ipynb cell 17, lines 110-137 and 259-288:
        # subdivide inverse-mapped segments. Here geometric chord error, rather
        # than only rotary delta, controls additional subdivisions.
        output, source = [], []
        h = settings.layer_height if thickness is None else thickness
        height_tolerance = min(.03, settings.layer_height*.05)
        underside_tolerance=height_tolerance*.25
        from .deposition_resolution import minimum_segment
        localization = min(1e-5, minimum_segment(settings)*.01, settings.chord_tolerance*.01)

        def resolve(point):
            mapped = self.map_point(point,include_height=True)
            if self.layer_spacing is not None:
                return (*mapped[:3], self.layer_spacing.height(mapped[0],mapped[1],point,h)/h)
            return mapped

        def split(a, b, ma, mb, depth):
            middle = (a+b)*0.5
            mm = resolve(middle)
            error = np.linalg.norm(mm[0]-(ma[0]+mb[0])*0.5)
            height_error = (max(abs(ma[3]-mb[3]),2*abs(mm[3]-(ma[3]+mb[3])*.5))*h
                            if self.layer_spacing is not None else 0.)
            underside_error=0.
            if self.layer_spacing is not None:
                blend=ma[1]+mb[1]
                interpolated_normal=unit(blend) if np.linalg.norm(blend)>1e-12 else ma[1]
                interpolated_underside=(ma[0]+mb[0])*.5-interpolated_normal*(ma[3]+mb[3])*.5*h
                exact_underside=mm[0]-mm[1]*mm[3]*h
                underside_error=float(np.linalg.norm(interpolated_underside-exact_underside))
            if error > settings.chord_tolerance or height_error>height_tolerance or underside_error>underside_tolerance:
                # A valid continuous normal chart can vary sharply inside a
                # thin tetrahedron. Depth24 left a 0.4um interval unresolved
                # in an actual saved domain. Refine without relaxing any
                # chord/height/underside test, bounded by work and float range.
                # Resolve a sharp, bracketed height jump at a physical
                # geometry scale instead of blindly bisecting to float noise.
                # Quarter samples must demonstrate two ordered one-sided
                # heights, not a smooth steep ramp or a hidden normal fold.
                if (self.layer_spacing is not None and abs(ma[3]-mb[3])*h>height_tolerance
                        and np.linalg.norm(b-a)<=localization
                        and np.linalg.norm(ma[0]-mb[0])<=localization
                        and error<=settings.chord_tolerance
                        and np.linalg.norm(ma[1]-mb[1])*max(ma[3],mb[3])*h<=underside_tolerance*.5):
                    probes=(ma,resolve(a+(b-a)*.25),mm,resolve(a+(b-a)*.75),mb)
                    sides=[]; stable=True
                    for j,probe in enumerate(probes):
                        errors=np.abs(np.array([ma[3],mb[3]])-probe[3])*h
                        side=int(np.argmin(errors));sides.append(side)
                        u=j*.25
                        expected=(1-u)*ma[0]+u*mb[0]
                        if (errors[side]>underside_tolerance*.25
                                or abs(probe[2]-(ma,mb)[side][2])>abs((ma,mb)[side][2])*.02
                                or np.linalg.norm(probe[0]-expected)>localization
                                or np.linalg.norm(probe[1]-ma[1])*max(ma[3],mb[3])*h>underside_tolerance*.5):
                            stable=False;break
                    if stable and sides==sorted(sides):
                        # Keep the two physical heights at a shared point.
                        # The bounded geometry interval is still represented
                        # by adjacent finite edges; no printable jump edge.
                        output.extend(((*mm[:2],ma[2],ma[3]),(*mm[:2],mb[2],mb[3]),mb))
                        source.extend((middle,middle,b))
                        audit.emit('layer_height_boundary','Retained bracketed one-sided bead heights at physical resolution',
                                   level='DEBUG',data={'height_jump_mm':abs(ma[3]-mb[3])*h,
                                                      'localization_mm':np.linalg.norm(ma[0]-mb[0]),
                                                      'localization_limit_mm':localization})
                        return
                if depth >= 40 or np.array_equal(middle,a) or np.array_equal(middle,b):
                    normal_change=np.linalg.norm(ma[1]-mb[1])*max(ma[3],mb[3])*h
                    if (height_error>underside_tolerance and normal_change<=underside_tolerance*.5
                            and error<=settings.chord_tolerance and np.linalg.norm(ma[0]-mb[0])<=1e-4):
                        # Piecewise-affine spacing can have a genuine jump at
                        # a boundary overhang. Retain both one-sided heights
                        # at one identical mapped/source point; the duplicate
                        # has zero length and zero extrusion. Each adjacent
                        # finite move therefore uses its own side's height.
                        output.extend(((*mm[:3],ma[3]),(*mm[:3],mb[3]),mb))
                        source.extend((middle,middle,b))
                        audit.emit('layer_height_boundary','Retained one-sided bead heights at a field boundary',
                                   level='DEBUG',data={'height_jump_mm':abs(ma[3]-mb[3])*h,
                                                      'localization_mm':np.linalg.norm(ma[0]-mb[0])})
                        return
                    raise PlanningError("MAPPING_TOLERANCE", "Inverse field mapping did not meet chord, bead-height or underside tolerance", error=error, height_error=height_error,underside_error=underside_error,
                                        source_start=a,source_end=b,mapped_start=ma[0],mapped_end=mb[0],
                                        normal_start=ma[1],normal_end=mb[1],heights_mm=np.array([ma[3],mm[3],mb[3]])*h,
                                        normal_change_mm=normal_change,localization_mm=np.linalg.norm(ma[0]-mb[0]),depth=depth,
                                        phase='geometry_preparation',machine_printability='undetermined')
                split(a, middle, ma, mm, depth+1)
                split(middle, b, mm, mb, depth+1)
            else:
                output.append(mb); source.append(b)
        if not len(points):
            return MappedPath(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty((0, 3)))
        previous = resolve(points[0])
        output.append(previous); source.append(points[0])
        for a, b in zip(points[:-1], points[1:]):
            audit.checkpoint()
            if np.array_equal(a, b):
                output.append(previous); source.append(b)
                continue
            current = resolve(b)
            split(a, b, previous, current, 0)
            previous = current
        spacing = None
        if self.layer_spacing is not None:
            lengths=np.linalg.norm(np.diff(np.asarray([record[0] for record in output]),axis=0),axis=1)
            if np.any((lengths>0)&(lengths<PATH_POSITION_EPSILON)):
                output,source=_compact_inverse_roundoff(output,source,resolve,h,audit)
        if self.layer_spacing is not None:
            spacing = np.asarray([p[3] for p in output])
        return MappedPath(np.asarray([p[0] for p in output]), np.asarray([p[1] for p in output]), np.asarray([p[2] for p in output]), np.asarray(source), spacing)
