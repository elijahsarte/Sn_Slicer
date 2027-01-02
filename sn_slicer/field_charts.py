"""Rigid source-frame proposals with certified existing parent-contact charts.

Original search/coordinate mathematics, not a notebook extraction. Proposals
change neither machine axes nor source geometry; acceptance stays in field.py.
"""
from time import monotonic

import numpy as np
from .audit import PlanningError
from .math3d import frame,transform_points,unit
from .field import RotationField,MappedPath,IdentityField
from shapely.errors import GEOSException


RECOVERABLE=frozenset({'FIELD_DOMAIN_CONDITIONING','FIELD_FOLD','FIELD_NORMAL_CHART',
    'FIELD_SUBSTRATE_ORDER','FIELD_SUBSTRATE_CHART','FIELD_SUBSTRATE_UNRESOLVED',
    'FIELD_CELL_NORMAL','FIELD_REQUIRES_SUPPORT',
    'FIELD_DOMAIN_RECOVERY','FIELD_DOMAIN_INTERSECTION','FIELD_DOMAIN_VOLUME','OPEN_CONTOUR'})


class RigidChartField:
    def __init__(self,field,to_source):
        self.field=field;self.to_source=to_source;self.mesh=field.mesh;self.active=field.active

    def map_path(self,*args,**kwargs):
        mapped=self.field.map_path(*args,**kwargs)
        return MappedPath(transform_points(self.to_source,mapped.points),
            mapped.normals@self.to_source[:3,:3].T,mapped.volume_scales,
            mapped.source_points,mapped.thickness_scales)


def chart_frames(chunk):
    """Rank rigid source axes by source extent below the real attachment."""
    mesh=chunk.mesh;support=np.asarray(chunk.support_points)
    _,axes=np.linalg.eigh(np.cov(mesh.vertices.T))
    proposals=[*np.eye(3),*-np.eye(3),*axes.T,*-axes.T]
    toward=mesh.center_mass-support.mean(axis=0)
    if np.linalg.norm(toward)>1e-8:proposals.append(unit(toward))
    unique=[]
    for n in proposals:
        n=unit(n)
        if not any(np.linalg.norm(n-old)<1e-8 for old in unique):unique.append(n)
    score=lambda n:max(0.,float(np.min(support@n)-np.min(mesh.vertices@n)))
    return [(frame(support.mean(axis=0),n),score(n)) for n in sorted(unique,key=score)]


def attachment_frames(chunk, settings, audit, previous):
    """Propose local build directions from positive-area shared faces."""
    from scipy.spatial import cKDTree
    from .proximity import surface_contacts

    mesh = chunk.mesh
    support = np.asarray(chunk.support_points)
    tolerance = min(1e-6, settings.chord_tolerance*1e-3)
    attached = cKDTree(support).query(mesh.vertices)[0] <= tolerance
    faces = np.flatnonzero(attached[mesh.faces].all(axis=1) & (mesh.area_faces > 0.))
    if len(faces):
        contacts = surface_contacts(chunk.substrate, mesh.triangles_center[faces], tolerance,
                                    audit.checkpoint, inclusive=True)
        faces = faces[contacts]
    if not len(faces):
        return []
    directions = -mesh.face_normals[faces]
    clustered = []
    minimum_separation = np.cos(np.deg2rad(12.))
    for index in np.argsort(-mesh.area_faces[faces], kind="stable"):
        direction = directions[index]
        if any(direction @ prior >= minimum_separation for prior in clustered):
            continue
        clustered.append(direction)
        if len(clustered) == 16:
            break
    origin = support.mean(axis=0)

    def proposal(direction):
        under = max(0., float(np.min(support@direction)-np.min(mesh.vertices@direction)))
        return frame(origin, direction), under

    initial = [proposal(direction) for direction in clustered
               if all(direction @ old[:3, 2] < minimum_separation for old, _ in previous)]
    initial = sorted((item for item in initial if item[1] <= settings.chord_tolerance), key=lambda item:item[1])[:2]
    # The earlier angular filter could discard a real attachment normal just
    # because a PCA axis was nearby. Both the starting section and parent
    # witness can change substantially across that small tilt.
    weights = mesh.area_faces[faces]
    mean_normal = np.average(directions, axis=0, weights=weights)
    contact_center = np.average(mesh.triangles_center[faces], axis=0, weights=weights)
    toward = mesh.center_mass-contact_center
    refined = list(clustered)
    if np.linalg.norm(mean_normal) > 1e-8:
        refined.append(unit(mean_normal))
        if np.linalg.norm(toward) > 1e-8:
            blend = unit(mean_normal)+unit(toward)
            if np.linalg.norm(blend) > 1e-8:
                refined.append(unit(blend))
    known = [matrix[:3, 2] for matrix, _ in [*previous, *initial]]
    extra = []
    for matrix, under in sorted(map(proposal, refined), key=lambda item:item[1]):
        direction = matrix[:3, 2]
        if any(direction @ old >= 1.-1e-8 for old in known):
            continue
        # Extent below the attachment is a ranking signal. The deforming
        # chart is intended to correct it, so the depth alone cannot rule it out.
        extra.append((matrix, under))
        known.append(direction)
        if len(extra) == 2:
            break
    return initial+extra


def planar_layer_order(mesh, substrate, settings, audit):
    """Conservative geometry proposal using the real parent, without TetGen.

    Sample the very same top/midpoint planes used by conventional_paths. A
    prior section or real parent section must cover each new section within
    the ordinary overhang allowance. This is only geometry preflight; actual
    bead contact, collision, reach, and interpolation remain mandatory.
    """
    from .geometry import section
    from shapely.ops import unary_union
    low, high = mesh.bounds[:,2]
    h=float(settings.layer_height)
    tol=min(.03,h*.05)
    prior=None;prior_z=None
    # The parent is a separate solid: positive interior overlap is not a
    # valid witness for this fallback (apart from numerical boundary noise).
    area_tol=max(1e-9,settings.line_width**2*1e-5)
    from .homogeneity import layer_planes
    count,cap = layer_planes(low,high,h,1e-6)
    for layer in range(count):
        audit.checkpoint()
        bottom=low+layer*h
        thickness=min(h,high-bottom)
        if thickness<=0:continue
        z=min(low+(layer+1)*h,cap)
        mid=bottom+thickness/2
        current=section(mesh,z)
        middle=section(mesh,mid)
        if middle.intersection(section(substrate,mid)).area>area_tol:return False
        if current.is_empty:continue
        # Account for curved parent contact at the true bead underside. A
        # tiny axial window avoids losing an exact shared boundary to section
        # degeneracy; it does not authorize support from a future layer.
        witnesses=[section(substrate,bottom+d) for d in (-tol,-tol*.5,0.,tol*.5,tol)]
        if prior is not None and prior_z is not None and z-prior_z<=h+tol:
            witnesses.append(prior)
        allowed=unary_union(witnesses).buffer(thickness*np.tan(np.deg2rad(settings.max_overhang))+1e-6)
        if current.difference(allowed).area>area_tol:return False
        prior,prior_z=current,z
    return prior is not None


def planar_chart(chunk, settings, audit, proposals, *, start_number=0):
    """Try undeformed charts on the entire source solid, never drop material."""
    for number,(matrix,under) in enumerate(proposals, start=start_number):
        audit.checkpoint()
        inverse=np.linalg.inv(matrix)
        mesh=chunk.mesh.copy();mesh.apply_transform(inverse)
        parent=chunk.substrate.copy();parent.apply_transform(inverse)
        # A flat parent contact face must stay parallel to the build planes.
        # Tilting it can still satisfy the solid layer-order proposal while the
        # actual first layer leaves the printed parent face, so reject it with
        # the same rule used by rigid_field before any area overlay.
        original_support=np.asarray(chunk.support_points)
        if len(original_support)>1:
            support=transform_points(inverse,original_support)
            if (float(np.ptp(original_support[:,2]))<=settings.chord_tolerance
                    and float(np.ptp(support[:,2]))>settings.chord_tolerance):
                audit.emit('field_planar_rejected','Rejected a planar chart that tilts a flat parent attachment plane',
                           data={'proposal':number,'reason':'flat_attachment_tilted',
                                 'attachment_z_span_mm':float(np.ptp(original_support[:,2])),
                                 'transformed_z_span_mm':float(np.ptp(support[:,2]))})
                continue
        # Native B-rep section provenance refers to the imported original
        # frame, even if this rigid rotation happens to preserve its bounds.
        mesh.metadata.pop('native_section',None)
        parent.metadata.pop('native_section',None)
        try:
            if not planar_layer_order(mesh,parent,settings,audit):continue
        except GEOSException as exc:
            # An overlay failure invalidates this proposal, not every other
            # rigid orientation of the unchanged source and parent.
            audit.emit('field_planar_rejected','Rejected a planar chart with an unresolved area overlay',
                       data={'proposal':number,'reason':str(exc)})
            continue
        except PlanningError as exc:
            if exc.code!='OPEN_CONTOUR':raise
            audit.emit('field_planar_rejected','Rejected a planar chart with an open section',level='DEBUG',data={'proposal':number})
            continue
        audit.emit('field_planar_recovery','Selected an undeformed rigid chart after parent/layer-order preflight',
                   data={'chunk':chunk.id,'proposal':number,'chart_to_chunk':matrix,
                         'source_extent_below_attachment_mm':under,'boundary_changed':False,
                         'kinematics_evaluated':False,'actual_material_checks_required':True})
        return RigidChartField(IdentityField(mesh),matrix)
    return None


class _ChartAudit:
    """Limit chart selection only. Preserve cancellation and enclosing deadlines."""
    def __init__(self, audit, seconds):
        self.owner = audit
        self.seconds = seconds
        self.started = monotonic()
        self.active_frame = 'original'
        self.completed_attempts = []

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def checkpoint(self):
        self.owner.checkpoint()
        elapsed = monotonic() - self.started
        if self.seconds and elapsed >= self.seconds:
            raise PlanningError('FIELD_SEARCH_TIME_LIMIT',
                                'Initial geometry chart search reached its time allowance',
                                phase='geometry_preparation', elapsed_s=elapsed, limit_s=self.seconds,
                                bounded_search=True, machine_printability='undetermined',
                                kinematics_evaluated=False, active_frame=self.active_frame,
                                rigid_chart_attempts=list(self.completed_attempts))


def prepare_field_chart(chunk, settings, audit):
    limit = getattr(settings, 'field_search_time_limit', 0)
    if not limit:
        return _search_field_chart(chunk, settings, audit)
    scoped = _ChartAudit(audit, limit)
    try:
        result = _search_field_chart(chunk, settings, scoped)
        scoped.checkpoint()
        return result
    finally:
        # A chart may retain its audit for subsequent path mapping.
        scoped.seconds = 0
        scoped.completed_attempts = []


def _chart_rejection(frame, exc):
    record = {'frame': frame, 'code': exc.code}
    for key in ('mesh_variants', 'meshing_attempts'):
        if key in exc.details:
            record[key] = exc.details[key]
    return record


def _search_field_chart(chunk,settings,audit):
    from .meshing import MeshingAllowance
    remaining=MeshingAllowance(settings.field_meshing_time_limit)
    domains={}
    native_timeout = None
    deferred = []
    search_frames = (chunk.substrate is not None and len(chunk.support_points) >= 3
                     and settings.instruction_shortcut_version >= 5)
    defer_large_repairs = search_frames and settings.instruction_shortcut_version >= 6
    try:
        return RotationField(chunk.mesh,settings,audit,chunk.support_points,substrate=chunk.substrate,
                             _meshing_remaining=remaining,_domain_cache=domains,
                             _defer_large_repairs=defer_large_repairs)
    except PlanningError as original:
        if original.code == 'FIELD_MESHER_TIME_LIMIT' and domains:
            native_timeout = original
        may_reuse = bool(domains) and original.code == 'FIELD_CELL_LIMIT'
        if not search_frames or (original.code not in RECOVERABLE and native_timeout is None and not may_reuse):
            raise
        if original.details.get('deferred_large_repairs'):
            deferred.append(('original', None, 0.))
        failures=[_chart_rejection('original', original)]
        final=original
    if isinstance(audit, _ChartAudit):
        audit.completed_attempts = failures
        audit.active_frame = None
    proposals=chart_frames(chunk)
    # Prefer a checked undeformed chart over another expensive deformation
    # search when conventional fallback is explicitly permitted. A rigid
    # chart changes only the source slicing coordinates, not the machine.
    if settings.allow_planar_fallback and settings.instruction_shortcut_version>=6:
        planar=planar_chart(chunk,settings,audit,proposals)
        if planar is not None:return planar
    ordinary_frame_count = len(proposals)
    if settings.instruction_shortcut_version >= 6:
        proposals.extend(attachment_frames(chunk, settings, audit, proposals))
    def rigid_field(number, matrix, under, defer):
        if isinstance(audit, _ChartAudit):
            audit.active_frame = number
        audit.checkpoint();inverse=np.linalg.inv(matrix)
        support=transform_points(inverse,chunk.support_points)
        original_support = np.asarray(chunk.support_points)
        if (len(original_support) > 1
                and float(np.ptp(original_support[:, 2])) <= settings.chord_tolerance
                and float(np.ptp(support[:, 2])) > settings.chord_tolerance):
            raise PlanningError('FIELD_SUBSTRATE_CHART',
                'A rigid slicing chart would tilt the flat parent attachment plane away from the layer planes. The chart would start inside the parent or expose an unsupported low layer; use a chart that keeps the attachment plane horizontal or partition the piece.',
                phase='geometry_preparation', machine_printability='undetermined',
                kinematics_evaluated=False, rigid_chart_proposal=number,
                attachment_z_span_mm=float(np.ptp(original_support[:, 2])),
                transformed_z_span_mm=float(np.ptp(support[:, 2])))
        mesh=chunk.mesh.copy();mesh.apply_transform(inverse)
        bed=chunk.substrate.copy();bed.apply_transform(inverse)
        audit.emit('field_chart_proposal','Testing a rigid slicing chart with the real curved attachment retained',
                   data={'chunk':chunk.id,'proposal':number,'chart_to_chunk':matrix,
                         'source_extent_below_attachment_mm':under,'boundary_changed':False,
                         'machine_axes_changed':False,'native_meshing_seconds_remaining':remaining[0],
                         'defer_large_repairs':defer})
        field=RotationField(mesh,settings,audit,support,substrate=bed,
                            _contact_mode='preserve',_meshing_remaining=remaining,
                            _domain_cache=domains,_chart_to_source=matrix,_defer_large_repairs=defer)
        audit.emit('field_chart_selected','Selected a fully checked source-frame attachment chart',
                   data={'chunk':chunk.id,'proposal':number,'chart_to_chunk':matrix,
                         'previous_geometry_failures':failures})
        return RigidChartField(field,matrix)

    def failure(number, exc, *, retry=False):
        nonlocal final, native_timeout
        record = _chart_rejection(number, exc)
        if retry:
            record['deferred_repair_retry'] = True
        if exc.code == 'FIELD_MESHER_TIME_LIMIT' and domains:
            native_timeout = exc
        elif exc.code not in RECOVERABLE and not (exc.code == 'FIELD_CELL_LIMIT' and domains):
            # A scoped deadline already records completed frames separately
            # from the active frame. Keep that distinction intact.
            exc.details.setdefault('rigid_chart_attempts', [*failures, record])
            raise exc
        final = exc
        failures.append(record)
        if isinstance(audit, _ChartAudit):
            audit.active_frame = None

    # A real attachment normal may leave less source below the attachment
    # than a principal axis. Compare both sets before spending the bounded
    # deformation search. Preserve proposal IDs and stable order on ties.
    ranked = sorted(enumerate(proposals), key=lambda item: item[1][1])
    for number, (matrix, under) in ranked:
        if number >= ordinary_frame_count and settings.allow_planar_fallback:
            planar = planar_chart(chunk, settings, audit, [(matrix, under)], start_number=number)
            if planar is not None:
                return planar
        try:
            return rigid_field(number, matrix, under, defer_large_repairs)
        except PlanningError as exc:
            failure(number, exc)
            if exc.details.get('deferred_large_repairs'):
                deferred.append((number, matrix, under))
    if deferred:
        audit.emit('field_deferred_repairs', 'Revisiting chart proposals with deferred large determinant repairs',
                   data={'chunk': chunk.id, 'frames': [number for number, _, _ in deferred]})
    for number, matrix, under in deferred:
        audit.checkpoint()
        try:
            if matrix is None:
                if isinstance(audit, _ChartAudit):
                    audit.active_frame = number
                return RotationField(chunk.mesh, settings, audit, chunk.support_points, substrate=chunk.substrate,
                                     _meshing_remaining=remaining, _domain_cache=domains)
            return rigid_field(number, matrix, under, False)
        except PlanningError as exc:
            failure(number, exc, retry=True)
    if native_timeout is not None:
        native_timeout.details['rigid_chart_attempts'] = failures
        raise native_timeout
    final.details['rigid_chart_attempts']=failures
    if len({r['code'] for r in failures})>1:
        raise PlanningError('FIELD_CHART_SEARCH',
            'No slicing chart passed all geometry checks in the bounded search. Different proposals failed domain preparation, normal coherence or layer ordering; see the recorded attempt codes. Machine printability remains undetermined.',
            phase='geometry_preparation',machine_printability='undetermined',kinematics_evaluated=False,
            bounded_search=True,rigid_chart_attempts=failures,last_geometry_code=final.code) from final
    raise final
