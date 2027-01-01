"""Scalar bead heights with a bounded error from a prepared field profile.

Original execution mathematics; no notebook extraction. Every resulting move
uses ordinary IK, source-path-frozen support, collision and flow validation.
"""
import numpy as np
from .audit import PlanningError
from .math3d import unit


def height_profile_intervals(heights, volume_scales, extrusion, nominal_thickness):
    """Use identical spacing and integrated flow for private and live strokes."""
    tolerance=min(.03,nominal_thickness*.05)*.25
    count=max(1,int(np.ceil(abs(heights[1]-heights[0])/tolerance)))
    if count>4096:
        raise PlanningError('FIELD_HEIGHT_PROFILE_LIMIT','Prepared layer spacing requires too many scalar-height intervals; machine printability remains undetermined',
                            phase='geometry_preparation',intervals=count,height_error_limit_mm=tolerance)
    if count==1:
        # Most mapped edges already satisfy the scalar height bound. Their
        # two integration limits are exactly 0/1; avoid allocating a grid,
        # quadratic evaluation and a reduction for a single amount.
        u=(0.,1.);h=heights;amounts=(float(extrusion),)
    else:
        u=np.linspace(0.,1.,count+1);h=(1-u)*heights[0]+u*heights[1]
        v0,v1=volume_scales
        cumulative=(2*v0*u+(v1-v0)*u*u)/(v0+v1)
        cumulative[0]=0.;cumulative[-1]=1.
        amounts=np.diff(cumulative)*extrusion
        amounts[-1]=extrusion-float(amounts[:-1].sum())
    return u, h, amounts


def print_height_profile(p,start,end,start_normal,end_normal,tangent,rotary,extrusion,
                         heights,volume_scales,nominal_thickness,*,_before_piece=None):
    tolerance=min(.03,nominal_thickness*.05)*.25
    u,h,amounts=height_profile_intervals(heights,volume_scales,extrusion,nominal_thickness)
    count=len(amounts)
    if (getattr(p,'_field_active',False)
            and not getattr(p,'_in_edge_recovery',False)):
        from .deposition_recovery import try_height_profile
        if try_height_profile(p,start,end,start_normal,end_normal,tangent,rotary,extrusion,
                              heights,volume_scales,nominal_thickness,count,print_height_profile):
            return
    old_calculation=p._source_calculation;old_profile=getattr(p,'_height_profile',None)
    if count>1:
        p.audit.emit('height_profile','Resolved varying layer spacing into checked scalar bead heights',
                     data={'pieces':count,'heights_mm':heights,'maximum_profile_error_mm':float(abs(heights[1]-heights[0])/count),
                           'error_limit_mm':tolerance,'source_filament_mm':extrusion,'allocated_filament_mm':float(amounts.sum())})
    try:
        for i,amount in enumerate(amounts):
            p.audit.checkpoint()
            if count==1:
                normal0=unit(start_normal);normal1=unit(end_normal)
            else:
                normal0=unit((1-u[i])*start_normal+u[i]*end_normal)
                normal1=unit((1-u[i+1])*start_normal+u[i+1]*end_normal)
            p._target_start_normal=normal0
            p._layer_thickness=float(max(h[i],h[i+1]))
            p._height_profile={'piece':i,'pieces':count,'fraction_start':float(u[i]),'fraction_end':float(u[i+1]),
                               'source_start':start,'source_end':end,'height_start_mm':float(h[i]),'height_end_mm':float(h[i+1]),
                               'scalar_height_mm':p._layer_thickness,'source_edge_filament_mm':extrusion}
            if old_calculation is not None:
                p._source_calculation={**old_calculation,'height_profile':p._height_profile,'piece_filament_mm':float(amount)}
            if _before_piece is not None:
                _before_piece(start if i==0 else (1-u[i])*start+u[i]*end,
                              end if i+1==count else (1-u[i+1])*start+u[i+1]*end,normal0,normal1,tangent,rotary)
            piece_endpoint=getattr(p,'_height_piece_endpoint',None)
            p._height_piece_endpoint=None
            with p.audit.scope(height_piece=i,height_pieces=count):
                p.print_segment(end if i+1==count else (1-u[i+1])*start+u[i+1]*end,
                                end_normal if i+1==count else normal1,tangent,rotary,float(amount),
                                checked_endpoint=piece_endpoint)
    finally:
        p._source_calculation=old_calculation;p._height_profile=old_profile
