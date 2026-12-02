"""Re-express an already reachable relative bed/tool frame in an upright world posture.

This is a proposal, not a collision certificate. The declared kinematic graph
must realize the same relative rigid frame and TCP; all ordinary travel and
material checks remain necessary, including fixed machine components.
"""
import numpy as np
from dataclasses import replace
from .math3d import angle, transform_points, unit
from .quality import ideal_geometry, pose_quality


def upright_equivalents(kin, point, reference, normal, tangent, current, settings, audit, *, rotary=False):
    if angle(reference.up,[0.,0.,1.])<=1e-5:
        return
    bed=reference.frames[kin.machine.bed]
    relative=bed[:3,:3].T@reference.frames[kin.machine.tool][:3,:3]
    up=bed[:3,:3].T@reference.up
    heading=relative@kin.tool_tangent
    nominal=np.asarray(point,dtype=float)
    if np.linalg.norm(transform_points(np.linalg.inv(bed),reference.tip)-nominal)>settings.position_tolerance+1e-10:return
    # Use the actual relative orientation, not the obstructed nominal normal.
    # Do not mistake the original adjusted direction for a new source normal.
    for c in kin.generic_ik.upright_arrival_candidates(nominal,up,heading,current,settings,audit,rotary=True):
        b=c.pose.frames[kin.machine.bed]
        h=c.pose.frames[kin.machine.tool]
        if not np.allclose(b[:3,:3].T@h[:3,:3],relative,rtol=0.,atol=5e-8):
            continue
        target=transform_points(b,nominal)
        score=pose_quality(kin,c.pose,target,current)
        if not ideal_geometry(c) or score[:3]!=(0.,0.,0.):continue
        n=unit(normal)
        ne=angle(c.pose.up,b[:3,:3]@n)
        t=np.asarray(tangent)-n*np.dot(n,tangent)
        te=angle(h[:3,:3]@kin.tool_tangent,b[:3,:3]@unit(t)) if rotary and np.linalg.norm(t)>1e-10 else 0.
        if rotary and te>settings.orientation_tolerance:continue
        yield replace(c,score=score,orientation_error=ne,tangent_error=te,rotary=rotary,
                      degraded=ne>settings.orientation_tolerance,orientation_preference=None)
