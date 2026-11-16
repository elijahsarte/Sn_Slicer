"""Conserve filament across isolated sub-resolution prepared path intervals.

Original execution bookkeeping, not a notebook extraction. This does not
certify any machine motion; the receiving moves retain all ordinary checks.
"""
import numpy as np
from .audit import PlanningError
from .math3d import PATH_POSITION_EPSILON


def conserve_roundoff(lengths,source_lengths,amounts,filament_per_mm,settings,role,audit):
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
        if not np.isfinite(density) or max(source,mapped)>bound or filament>bound*density:
            reject(run_start=int(ids[0]),run_end=int(ids[-1]),run_source_length_mm=source,
                   run_mapped_length_mm=mapped,run_filament_mm=filament,run_error_bound_mm=bound,
                   boundary_filament_per_mm=density)
        target=int(ids[-1]+1) if ids[-1]+1<len(usable) else int(ids[0]-1)
        assert usable[target]
        result[target]+=filament;result[ids]=0.
        transfers.setdefault(target,[]).append(dict(first=int(ids[0]),last=int(ids[-1]),filament_mm=filament,
                                                    source_length_mm=source,mapped_length_mm=mapped,
                                                    boundary_filament_per_mm=density))
    audit.emit('path_roundoff_transfer','Conserved isolated sub-resolution interval filament in adjacent checked moves',level='DEBUG',
               data={**details,'transfers':transfers,'filament_dropped':0.,'per_connected_interval_error_mm':bound},
               math={'rule':'each connected source/mapped arc and filament-equivalent length <= bound; all transferred flow is physically checked on its receiving move'})
    return usable,result,transfers
