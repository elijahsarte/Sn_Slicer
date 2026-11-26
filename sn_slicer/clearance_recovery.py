"""Bounded local posture proposals after verified endpoint collisions.

Each seed is projected back onto the original part-space TCP. A proposal is
not a deposition certificate: the planner still checks the full joint trace,
source length, support, volume and swept collision before committing anything.
"""
import numpy as np
from .kinematics import Candidate
from .math3d import angle, transform_points
from .quality import candidate_quality, pose_quality
from .performance import timed
from .audit import PlanningError


@timed('deposition.local_clearance')
def local_clearance_candidates(kin, world, settings, audit, current, point, normal, tangent,
                               *, strict_heading=False, start=None, limit=24):
    current=np.asarray(current,dtype=float);point=np.asarray(point,dtype=float)
    normal=np.asarray(normal);tangent=np.asarray(tangent)
    pose=kin.forward(current);bed=pose.frames[kin.machine.bed]
    actual=bed[:3,:3].T@(pose.tip-bed[:3,3]);start=actual if start is None else np.asarray(start)
    span=kin.maximum-kin.minimum
    # Prior accepted posture first; then bounded perturbations of independent
    # non-affine joints, including collision-only axes not used by the TCP.
    # Pure translations are included if they are not active in the TCP chain.
    active=set(kin.generic_ik.active_indices(False))
    varying=[i for i in range(len(current)) if span[i]>1e-9 and
             (i not in kin.generic_ik.affine_translation_axes or i not in active)]
    # A low-discrepancy joint/TCP search explores *coupled* coordinates.
    # Axis-only probes miss narrow windows where moving two joints together
    # clears a component while a small allowed TCP shift clears material.
    def seeds():
        yield current, None
        for fraction in (.005,.02,.05,.10):
            for i in varying:
                for sign in (-1.,1.):
                    q=current.copy();q[i]=np.clip(q[i]+sign*fraction*span[i],kin.minimum[i],kin.maximum[i]);yield q,None
        from scipy.stats import qmc
        rows=qmc.Sobol(len(varying)+4,scramble=True,seed=0).random_base2(10)
        for row in rows:
            fraction=(.005,.015,.03,.06)[min(3,int(row[0]*4))]
            q=current.copy()
            q[varying]+= (2*row[1:1+len(varying)]-1)*fraction*span[varying]
            q=np.clip(q,kin.minimum,kin.maximum)
            delta=2*row[-3:]-1
            delta*=settings.position_tolerance*.99/max(1.,np.linalg.norm(delta))
            yield q,point+delta
        for fraction in (.10,.25):
            yield current+fraction*(kin.home-current),None
    result=[];seen=set();tested=set()
    offset=actual-start
    goals=[point]
    if 1e-8<np.linalg.norm(offset)<=settings.position_tolerance:
        goals.insert(0,point+offset)
    try:
        for seed,shifted in seeds():
            audit.checkpoint()
            key=(seed.tobytes(),None if shifted is None else shifted.tobytes())
            if key in tested:continue
            tested.add(key)
            p=kin.forward(seed);r=p.frames[kin.machine.bed][:3,:3]
            for goal in (goals if shifted is None else (shifted,)):
                c=kin.generic_ik.affine_continuation(goal,r.T@p.up,tangent,seed,settings)
                p2=c.pose if c is not None and c.position_error<=1e-7 else kin.generic_ik.project_tcp(goal,seed,audit)
                if p2 is None or p2.q.tobytes() in seen:continue
                seen.add(p2.q.tobytes());b=p2.frames[kin.machine.bed];target=transform_points(b,point)
                err=float(np.linalg.norm(p2.tip-target))
                if err>settings.position_tolerance+1e-9:continue
                end=b[:3,:3].T@(p2.tip-b[:3,3])
                if np.linalg.norm(end-actual)>1.05*np.linalg.norm(point-start)+1e-10:continue
                heading=angle(p2.frames[kin.machine.tool][:3,:3]@kin.tool_tangent,b[:3,:3]@tangent)
                if strict_heading and heading>settings.orientation_tolerance:continue
                if not world.check_pose(p2,point).clear:continue
                orientation=angle(p2.up,b[:3,:3]@normal)
                result.append(Candidate(p2,pose_quality(kin,p2,target,current),err,orientation,
                                        heading if strict_heading else 0.,strict_heading,True,
                                        orientation>settings.orientation_tolerance))
                if len(result)>=limit:break
            if len(result)>=limit:break
    except PlanningError as exc:
        if exc.code!='SEGMENT_TIME_LIMIT':raise
        # Keep already checked proposals when this optional search expires.
        # The caller restores/checks its own enclosing deadline.
    return sorted(result,key=candidate_quality)
