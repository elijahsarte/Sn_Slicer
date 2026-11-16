"""Rigid source-frame proposals with certified existing parent-contact charts.

Original search/coordinate mathematics, not a notebook extraction. Proposals
change neither machine axes nor source geometry; acceptance stays in field.py.
"""
import numpy as np
from .audit import PlanningError
from .math3d import frame,transform_points,unit
from .field import RotationField,MappedPath


RECOVERABLE=frozenset({'FIELD_DOMAIN_CONDITIONING','FIELD_FOLD','FIELD_NORMAL_CHART',
    'FIELD_SUBSTRATE_ORDER','FIELD_SUBSTRATE_CHART','FIELD_CELL_NORMAL','FIELD_REQUIRES_SUPPORT',
    'FIELD_DOMAIN_RECOVERY','FIELD_DOMAIN_INTERSECTION','FIELD_DOMAIN_VOLUME'})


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


def prepare_field_chart(chunk,settings,audit):
    remaining=[settings.field_meshing_time_limit]
    try:
        return RotationField(chunk.mesh,settings,audit,chunk.support_points,substrate=chunk.substrate,
                             _meshing_remaining=remaining)
    except PlanningError as original:
        if (original.code not in RECOVERABLE or chunk.substrate is None
                or len(chunk.support_points)<3 or settings.instruction_shortcut_version<5):raise
        failures=[{'frame':'original','code':original.code}]
        final=original
    for number,(matrix,under) in enumerate(chart_frames(chunk)):
        audit.checkpoint();inverse=np.linalg.inv(matrix)
        mesh=chunk.mesh.copy();mesh.apply_transform(inverse)
        bed=chunk.substrate.copy();bed.apply_transform(inverse)
        support=transform_points(inverse,chunk.support_points)
        audit.emit('field_chart_proposal','Testing a rigid slicing chart with the real curved attachment retained',
                   data={'chunk':chunk.id,'proposal':number,'chart_to_chunk':matrix,
                         'source_extent_below_attachment_mm':under,'boundary_changed':False,
                         'machine_axes_changed':False,'native_meshing_seconds_remaining':remaining[0]})
        try:
            field=RotationField(mesh,settings,audit,support,substrate=bed,
                                _contact_mode='preserve',_meshing_remaining=remaining)
            audit.emit('field_chart_selected','Selected a fully checked source-frame attachment chart',
                       data={'chunk':chunk.id,'proposal':number,'chart_to_chunk':matrix,
                             'previous_geometry_failures':failures})
            return RigidChartField(field,matrix)
        except PlanningError as exc:
            if exc.code not in RECOVERABLE:raise
            final=exc;failures.append({'frame':number,'code':exc.code})
    final.details['rigid_chart_attempts']=failures
    if len({r['code'] for r in failures})>1:
        raise PlanningError('FIELD_CHART_SEARCH',
            'No slicing chart passed all geometry checks in the bounded search. Different proposals failed domain preparation, normal coherence or layer ordering; see the recorded attempt codes. Machine printability remains undetermined.',
            phase='geometry_preparation',machine_printability='undetermined',kinematics_evaluated=False,
            bounded_search=True,rigid_chart_attempts=failures,last_geometry_code=final.code) from final
    raise final
