"""Conserve filament across isolated sub-resolution prepared path intervals.

Original execution bookkeeping, not a notebook extraction. This does not
certify any machine motion; the receiving moves retain all ordinary checks.
"""
import numpy as np
from .audit import PlanningError
from .math3d import PATH_POSITION_EPSILON


def _forward_chord_deviation(points, limit):
    """Check directed progress and the vertex distances of a tiny polyline."""
    offsets = points-points[0]
    chord = float(np.linalg.norm(offsets[-1]))
    if chord == 0.:
        return None
    direction = offsets[-1]/chord
    progress = offsets@direction
    numerical = min(limit*1e-3, 8*np.finfo(float).eps*max(1., float(np.abs(points).max())))
    if np.any(np.maximum.accumulate(progress)-progress > numerical):
        return None
    return float(np.linalg.norm(offsets-progress[:, None]*direction, axis=1).max())


def resolvable_height_sides(lengths, source_lengths, points, source_points, heights, normals, settings):
    """Retain a real checked chord when a chain of tiny edges can form one."""
    bound = min(PATH_POSITION_EPSILON, settings.chord_tolerance*.25, settings.position_tolerance*.25)
    limit = bound*.25
    underside_tolerance = min(.03, settings.layer_height*.05)*.25
    tiny = np.flatnonzero(lengths < PATH_POSITION_EPSILON)
    keep = np.ones(len(points), dtype=bool)
    replacements = []
    for run in np.split(tiny, np.flatnonzero(np.diff(tiny)>1)+1):
        markers = run[(lengths[run] == 0.) & (source_lengths[run] == 0.)
                      & (heights[run] != heights[run+1])]
        if len(markers) != 1 or np.any((lengths[run] == 0.) != (source_lengths[run] == 0.)):
            continue
        marker = int(markers[0])
        for edges in (run[run < marker], run[run > marker]):
            if len(edges) < 2:
                continue
            start, end = int(edges[0]), int(edges[-1]+1)
            chord = float(np.linalg.norm(points[end]-points[start]))
            if (chord < PATH_POSITION_EPSILON or lengths[edges].sum() > 2*bound
                    or source_lengths[edges].sum() > 2*bound):
                continue
            site = slice(start, end+1)
            mapped_error = _forward_chord_deviation(points[site], limit)
            source_error = _forward_chord_deviation(source_points[site], limit)
            if mapped_error is None or source_error is None or max(mapped_error, source_error) > limit:
                continue
            underside = points[site]-normals[site]*heights[site, None]
            underside_error = float(np.linalg.norm(underside-underside[0], axis=1).max())
            if (not np.isfinite(underside_error) or underside_error > underside_tolerance
                    or np.ptp(heights[site]) > underside_tolerance):
                continue
            keep[start+1:end] = False
            replacements.append({'source_start':start, 'source_end':end, 'height_marker':marker,
                                 'mapped_chord_mm':chord, 'mapped_deviation_mm':mapped_error,
                                 'source_deviation_mm':source_error, 'underside_deviation_mm':underside_error})
    return np.flatnonzero(keep), replacements


def _one_sided_transfers(ids, neighbors, lengths, source_lengths, amounts, boundary_density,
                         bound, settings, field_profile, field_normals):
    """Certify and assign each side of one explicit height transition."""
    if field_profile is None or len(neighbors) != 2:
        return None
    points, source_points, heights = field_profile
    markers = ids[(lengths[ids] == 0) & (source_lengths[ids] == 0)
                  & (heights[ids] != heights[ids+1])]
    if len(markers) != 1 or np.any((lengths[ids] == 0) != (source_lengths[ids] == 0)):
        return None
    marker = int(markers[0])
    if amounts[marker] != 0:
        return None

    # Below the motion resolution, allow at most two minimum-length steps
    # on either side of an explicit boundary. Check the actual prepared
    # polylines, local height and filament independently for both sides.
    cap = min(2*bound, settings.chord_tolerance*.25, settings.position_tolerance*.25)
    underside_tolerance = min(.03, settings.layer_height*.05)*.25
    result = []
    for edges, target, adjacent in ((ids[ids < marker], neighbors[0], neighbors[0]+1),
                                     (ids[ids > marker], neighbors[1], neighbors[1])):
        if not len(edges):
            continue
        first, end = int(edges[0]), int(edges[-1]+1)
        physical_arc = float(lengths[edges].sum())
        source_arc = float(source_lengths[edges].sum())
        flow = float(amounts[edges].sum())
        if (max(physical_arc, source_arc) > cap or not np.isfinite(boundary_density)
                or flow > cap*boundary_density
                or np.max(np.abs(heights[first:end+1]-heights[adjacent])) > underside_tolerance):
            return None
        physical_chord = np.linalg.norm(points[end]-points[first])
        source_chord = np.linalg.norm(source_points[end]-source_points[first])
        certificate = {}
        if field_normals is not None:
            underside = points[first:end+1]-field_normals[first:end+1]*heights[first:end+1, None]
            anchor = points[adjacent]-field_normals[adjacent]*heights[adjacent]
            drift = float(np.linalg.norm(underside-anchor, axis=1).max())
            if not np.isfinite(drift) or drift > underside_tolerance:
                return None
            certificate['underside_deviation_mm'] = drift
        if physical_arc-physical_chord > cap*1e-3 or source_arc-source_chord > cap*1e-3:
            if field_normals is None:
                return None
            # A tiny monotone bend can have appreciably more arc than its
            # chord. Bound actual lateral deviation in both coordinates.
            limit = bound*.25
            physical_deviation = _forward_chord_deviation(points[first:end+1], limit)
            source_deviation = _forward_chord_deviation(source_points[first:end+1], limit)
            if physical_deviation is None or source_deviation is None or max(physical_deviation, source_deviation) > limit:
                return None
            certificate.update(physical_chord_deviation_mm=physical_deviation,
                               source_chord_deviation_mm=source_deviation, chord_deviation_limit_mm=limit)
        result.append((target, dict(first=first,last=end-1,filament_mm=flow,
                                    source_length_mm=source_arc,mapped_length_mm=physical_arc,
                                    source_chart_error_bound_mm=cap,physical_error_bound_mm=cap,
                                    boundary_filament_per_mm=boundary_density,one_sided_height_marker=marker,
                                    **certificate)))
    return result


VOLUME_SCALE_JUMP_RATIO=2.0


def integrate_volume_amounts(base_amounts,scales,audit,*,ratio=VOLUME_SCALE_JUMP_RATIO):
    """Integrate discontinuous tetrahedron volume scales with exact path total.

    A prepared edge with a scale jump larger than ``ratio`` is conservatively
    assigned the smaller endpoint scale. The filament difference from the
    trapezoidal rule is redistributed in proportion to the uncorrected base
    source extrusion, so the path's exact original trapezoidal total is kept.
    """
    base_amounts=np.asarray(base_amounts,float);scales=np.asarray(scales,float)
    trapezoid=base_amounts*(scales[:-1]*0.5+scales[1:]*0.5)
    info={'threshold_ratio':float(ratio),'corrected_edges':0,'deficit_mm':0.,
          'redistribution_factor':1.,'jump_mask':np.zeros(len(trapezoid),bool),
          'reallocation':np.zeros(len(trapezoid)),'adjusted':False}
    if len(trapezoid)==0 or len(scales)<2:
        return trapezoid,info
    hi=np.maximum(scales[:-1],scales[1:]);lo=np.minimum(scales[:-1],scales[1:])
    jump=hi>ratio*lo
    if not jump.any():
        return trapezoid,info
    reduced=trapezoid.copy()
    reduced[jump]=base_amounts[jump]*lo[jump]
    total=float(trapezoid.sum());before=float(reduced.sum());deficit=total-before
    weights=base_amounts*(~jump)
    if weights.sum()<=0:
        weights=base_amounts.copy()
    weight_total=float(weights.sum())
    if weight_total<=0 or not np.isfinite(deficit) or deficit<0:
        return trapezoid,info
    reallocation=deficit*weights/weight_total
    amounts=reduced+reallocation
    residual=total-float(amounts.sum())
    if residual:
        amounts[int(np.argmax(weights))]+=residual
    info.update(adjusted=True,corrected_edges=int(jump.sum()),deficit_mm=deficit,
                redistribution_factor=1.+deficit/max(before,np.finfo(float).eps),
                jump_mask=jump,reallocation=reallocation)
    audit.emit('volume_scale_jump_conservation',
               'Assigned discontinuous volume-scale edges the lower endpoint scale and conserved the exact path filament total',
               level='DEBUG',data={**{k:v for k,v in info.items() if k not in ('jump_mask','reallocation')},
                                   'corrected_edge_indices':np.flatnonzero(jump).tolist(),
                                   'filament_dropped':0.},
               math={'rule':'E_reduced = E_base*min(J_start,J_end) on edges with J_high > ratio*J_low; deficit = sum(E_trapezoid)-sum(E_reduced); E_final = E_reduced + deficit*E_base_uncorrected/sum(E_base_uncorrected); exact path sum is restored'})
    return amounts,info


def conserve_roundoff(lengths,source_lengths,amounts,filament_per_mm,settings,role,audit,
                      *, mapped_field=False, field_profile=None, field_normals=None):
    usable=lengths>=PATH_POSITION_EPSILON
    if usable.all():return usable,amounts,{}
    details=dict(role=role,skipped_segments=int((~usable).sum()),
                 source_length_mm=float(source_lengths[~usable].sum()),
                 mapped_length_mm=float(lengths[~usable].sum()),
                 filament_mm=float(amounts[~usable].sum()),position_epsilon_mm=PATH_POSITION_EPSILON)
    bound=min(PATH_POSITION_EPSILON,settings.chord_tolerance*.25,settings.position_tolerance*.25)
    def reject(**extra):
        raise PlanningError('MAPPED_PATH_COLLAPSE','Mapping collapsed a path with meaningful length or extrusion',**details,**extra)
    if not usable.any():
        if max(details['source_length_mm'],details['mapped_length_mm'])>bound or details['filament_mm']>bound*filament_per_mm:
            reject()
        audit.emit('degenerate_path','Ignored a roundoff-sized entire path',level='DEBUG',data=details)
        return usable,amounts,{}
    bad=np.flatnonzero(~usable);runs=np.split(bad,np.flatnonzero(np.diff(bad)>1)+1)
    result=amounts.copy();transfers={}
    usable_ids=np.flatnonzero(usable)
    for ids in runs:
        source=float(source_lengths[ids].sum());mapped=float(lengths[ids].sum());filament=float(amounts[ids].sum())
        before=usable_ids[usable_ids<ids[0]];after=usable_ids[usable_ids>ids[-1]]
        neighbors=[*(before[-1:] if len(before) else []),*(after[:1] if len(after) else [])]
        # Jacobian correction can legitimately change physical filament/mm.
        # Bound omitted flow by its two retained boundary densities, rather
        # than assuming every field has the nominal unwarped cross section.
        density=max(filament_per_mm,*(float(amounts[j]/lengths[j]) for j in neighbors))
        # Each connected omitted interval has a Hausdorff bound <= its arc
        # length. A long collapsed source span cannot hide among tiny steps.
        source_bound = bound
        stretch = None
        if (mapped_field and source > bound and len(neighbors) == 2
                and np.all(source_lengths[neighbors] > 0)):
            # Source distance is measured in the deformed slicing chart.
            # Allow its bound to scale only as much as demonstrated by BOTH
            # neighboring retained edges and every individual omitted edge.
            # A zero-length height marker must also have zero source length.
            stretch = float(np.min(lengths[neighbors]/source_lengths[neighbors]))
            if (0 < stretch < 1. and np.all(lengths[ids] >= stretch*source_lengths[ids])):
                source_bound = min(bound/stretch, settings.chord_tolerance*.25,
                                   settings.position_tolerance*.25)
        if (not np.isfinite(density) or source>source_bound or mapped>bound
                or filament>bound*density):
            split = _one_sided_transfers(ids,neighbors,lengths,source_lengths,amounts,density,
                                         bound,settings,field_profile,field_normals)
            if split is not None:
                for target, record in split:
                    result[target] += record['filament_mm']
                    transfers.setdefault(target,[]).append(record)
                result[ids] = 0.
                continue
            reject(run_start=int(ids[0]),run_end=int(ids[-1]),run_source_length_mm=source,
                   run_mapped_length_mm=mapped,run_filament_mm=filament,run_error_bound_mm=bound,
                   source_chart_error_bound_mm=source_bound, retained_minimum_stretch=stretch,
                   boundary_filament_per_mm=density)
        target=int(ids[-1]+1) if ids[-1]+1<len(usable) else int(ids[0]-1)
        assert usable[target]
        result[target]+=filament;result[ids]=0.
        transfers.setdefault(target,[]).append(dict(first=int(ids[0]),last=int(ids[-1]),filament_mm=filament,
                                                    source_length_mm=source,mapped_length_mm=mapped,
                                                    source_chart_error_bound_mm=source_bound,
                                                    physical_error_bound_mm=bound,
                                                    retained_minimum_stretch=stretch,
                                                    boundary_filament_per_mm=density))
    audit.emit('path_roundoff_transfer','Conserved isolated sub-resolution interval filament in adjacent checked moves',level='DEBUG',
               data={**details,'transfers':transfers,'filament_dropped':0.},
               math={'rule':'arcs and filament-equivalent length obey their recorded bounds; any height-boundary certificate transfers flow to checked receiving moves on the same side'})
    return usable,result,transfers
