"""Exact pose candidates for a proven XYZ carriage / bed / spherical wrist.

New analytic geometry, not extracted from main.ipynb. Custom chains and pivots
remain on the general solver. Motion interpolation and collisions remain with
the planner; this only constructs exact endpoint alternatives.
"""

from .performance import timed
import itertools
import math
import warnings
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .math3d import angle,unit


def detect_wrist(machine):
    from .config import default_machine
    if len(machine.axes)!=9 or machine.bed!='bed' or machine.tool!='nozzle' or tuple(machine.tool_up)!=(0,0,1):return None
    components={c.name:c for c in machine.components}
    expected={'bed':'world','carriage_x':'world','carriage_y':'carriage_x','carriage_z':'carriage_y','arm':'carriage_z','nozzle':'arm'}
    if any(name not in components or components[name].parent!=parent or any(components[name].origin) for name,parent in expected.items()):return None
    for actual,reference in zip(machine.axes[:6],default_machine().axes):
        if actual.component!=reference.component or actual.unit!=reference.unit or [t.model_dump() for t in actual.transforms]!=[t.model_dump() for t in reference.transforms]:return None
    directions={('1','0','0'):'X',('0','1','0'):'Y',('0','0','1'):'Z'}
    sequence=''
    for axis in machine.axes[6:]:
        if axis.component!='arm' or axis.unit!='deg' or len(axis.transforms)!=1:return None
        operation=axis.transforms[0]
        if operation.kind!='rotate' or operation.amount!='q' or any(operation.origin) or operation.vector not in directions:return None
        sequence+=directions[operation.vector]
    return sequence if len(set(sequence))==3 else None


@lru_cache(maxsize=2048)
def _euler_base(matrix_bytes,sequence):
    matrix=np.frombuffer(matrix_bytes,dtype=np.float64).reshape(3,3)
    # For a proper rotation and a nonsingular Tait-Bryan sequence,
    # relabel axes into XYZ. Odd permutations reverse angle signs.
    if sequence in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX'):
        i,j,k=map('XYZ'.index,sequence);parity=1 if sequence in ('XYZ','YZX','ZXY') else -1
        sine=float(matrix[i,k]);cosine=math.hypot(float(matrix[i,i]),float(matrix[i,j]))
        if cosine>1e-6 and np.max(np.abs(matrix.T@matrix-np.eye(3)))<1e-12 and np.linalg.det(matrix)>0:
            return (parity*math.degrees(math.atan2(-matrix[j,k],matrix[k,k])),
                    parity*math.degrees(math.atan2(sine,cosine)),
                    parity*math.degrees(math.atan2(-matrix[i,j],matrix[i,i])))
    # Retain SciPy's projection and gimbal-lock convention for all other cases.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        base=Rotation.from_matrix(matrix.copy()).as_euler(sequence,degrees=True)
    return tuple(base)


@timed('kinematics.euler_states')
def euler_states(matrix,sequence,minimum,maximum,reference):
    """Exact bounded memoization of point-independent Euler arithmetic only."""
    matrix_bytes=np.asarray(matrix,dtype=np.float64).tobytes()
    base=_euler_base(matrix_bytes,sequence)
    # Only the gimbal family's free third angle depends on the reference.
    third=float(reference[2]) if abs(abs(base[1])-90)<1e-7 else None
    return iter(_euler_values(matrix_bytes,sequence,tuple(minimum),tuple(maximum),third))


@lru_cache(maxsize=2048)
def _euler_values(matrix_bytes,sequence,minimum,maximum,reference_third):
    matrix=np.frombuffer(matrix_bytes,dtype=np.float64).reshape(3,3)
    base=np.asarray(_euler_base(matrix_bytes,sequence))
    branches=[base,np.array([base[0]+180,180-base[1],base[2]+180])]
    if abs(abs(base[1])-90)<1e-7:
        parity=1 if sequence in ('XYZ','YZX','ZXY') else -1
        for third in (reference_third,minimum[2],maximum[2]):
            branches.append(np.array([base[0]-parity*np.sign(base[1])*third,base[1],third]))
    seen=set();result=[]
    for branch in branches:
        windings=[range(math.ceil((lo-v)/360-1e-9),math.floor((hi-v)/360+1e-9)+1) for v,lo,hi in zip(branch,minimum,maximum)]
        regular = abs(abs(base[1])-90)>=1e-7
        interior = (sequence in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX')
                    and all(len(w) for w in windings)
                    and all(abs(v+360*k)<=36000 and lo<=v+360*k<=hi
                            for v,w,lo,hi in zip(branch,windings,minimum,maximum)
                            for k in (w.start,w.stop-1)))
        # Interior nonsingular branches are disjoint, even after rounding to
        # nine digits: the alternate branch shifts the outer angles by 180.
        # Verify one representative for large winding families; a 360-degree
        # shift is mathematically identical, and moderate arguments leave
        # substantial numerical headroom below the acceptance threshold.
        count=math.prod(len(w) for w in windings)
        periodic = (interior and count>=16
                    and np.max(np.abs(Rotation.from_euler(sequence,branch,degrees=True).as_matrix()-matrix))<=1e-9)
        products=itertools.product(*windings)
        for start in range(0,count,1024):
            if count>=64 and interior:
                index=np.arange(start,min(start+1024,count));n1,n2=len(windings[1]),len(windings[2])
                shifts=np.column_stack((index//(n1*n2)+windings[0].start,(index//n2)%n1+windings[1].start,index%n2+windings[2].start))
            else:
                shifts=np.asarray(list(itertools.islice(products,1024)))
            values=branch+360*shifts
            if not interior:values=np.clip(values,minimum,maximum)
            if periodic:
                if regular:
                    values.flags.writeable=False;result.extend(values)
                else:
                    for value,key in zip(values,np.round(values,9).tolist()):
                        key=tuple(key)
                        if key not in seen:
                            seen.add(key);value.flags.writeable=False;result.append(value)
                continue
            if sequence in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX') and np.max(np.abs(values),initial=0.)<=36000.:
                i,j,k=map('XYZ'.index,sequence);parity=1 if sequence in ('XYZ','YZX','ZXY') else -1
                a,b,c=np.deg2rad(values*parity).T
                ca,cb,cc=np.cos([a,b,c]);sa,sb,sc=np.sin([a,b,c])
                matrices=np.empty((len(values),3,3))
                matrices[:,i,i]=cb*cc;matrices[:,i,j]=-cb*sc;matrices[:,i,k]=sb
                matrices[:,j,i]=ca*sc+sa*sb*cc;matrices[:,j,j]=ca*cc-sa*sb*sc;matrices[:,j,k]=-sa*cb
                matrices[:,k,i]=sa*sc-ca*sb*cc;matrices[:,k,j]=sa*cc+ca*sb*sc;matrices[:,k,k]=ca*cb
            else:matrices=Rotation.from_euler(sequence,values,degrees=True).as_matrix()
            err=np.max(np.abs(matrices-matrix),axis=(1,2))
            valid=err<=1e-8
            # At the acceptance boundary use the original exact check.
            borderline=np.abs(err-1e-8)<1e-11
            if np.any(borderline):valid[borderline]=np.all(np.abs(Rotation.from_euler(sequence,values[borderline],degrees=True).as_matrix()-matrix)<=1e-8,axis=(1,2))
            # Regular branches have disjoint windings except at the gimbal
            # singularity. Keep exact verification and stable deduplication.
            accepted=values[valid]
            if regular and interior:
                accepted.flags.writeable=False;result.extend(accepted)
                continue
            for value,key in zip(accepted,np.round(accepted,9).tolist()):
                key=tuple(key)
                if key not in seen:
                    seen.add(key);value.flags.writeable=False;result.append(value)
    return tuple(result)


def align_up(matrix,normal):
    before=matrix[:,2];cross=np.cross(before,normal);sine=np.linalg.norm(cross)
    if sine<1e-12:
        return matrix if np.dot(before,normal)>0 else Rotation.from_rotvec(matrix[:,0]*np.pi).as_matrix()@matrix
    return Rotation.from_rotvec(cross/sine*np.arctan2(sine,np.dot(before,normal))).as_matrix()@matrix


def local_states(states,current,broad):
    """Apply the separable continuation bound before forming joint products."""
    return [state for state in states
            if broad or not np.any(abs(state-current)>180+1e-6)]


def _rz(deg):
    r = math.radians(float(deg))
    c, s = math.cos(r), math.sin(r)
    return np.array(((c, -s, 0.), (s, c, 0.), (0., 0., 1.)), dtype=float)


def _tait_bryan_matrices(sequence, values):
    i, j, k = map('XYZ'.index, sequence)
    parity = 1 if sequence in ('XYZ', 'YZX', 'ZXY') else -1
    a, b, c = np.deg2rad(values * parity).T
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    matrices = np.empty((len(values), 3, 3))
    matrices[:, i, i] = cb * cc
    matrices[:, i, j] = -cb * sc
    matrices[:, i, k] = sb
    matrices[:, j, i] = ca * sc + sa * sb * cc
    matrices[:, j, j] = ca * cc - sa * sb * sc
    matrices[:, j, k] = -sa * cb
    matrices[:, k, i] = sa * sc - ca * sb * cc
    matrices[:, k, j] = sa * cc + ca * sb * sc
    matrices[:, k, k] = ca * cb
    return matrices


@timed('kinematics.orientation_branches')
def _orientation_branches(kin,normal,tangent,current,settings,audit,rotary,broad,world):
    """Point-independent legal rotations; retain branches outside the XYZ reach."""
    cur = np.asarray(current, dtype=float)
    home = np.asarray(kin.home, dtype=float)
    bed_fn = getattr(kin, '_cached_bed_frame', None)
    head_fn = getattr(kin, '_cached_head_rotation', None)
    def _bed_mat(arr):
        return bed_fn(arr.tobytes())[:3, :3] if bed_fn is not None else Rotation.from_euler('XYZ', arr, degrees=True).as_matrix()
    def _head_mat(arr):
        return head_fn(arr.tobytes()) if head_fn is not None else Rotation.from_euler(kin.wrist_sequence, arr, degrees=True).as_matrix()
    bed0 = _bed_mat(cur[3:6])
    head0 = _head_mat(cur[6:9])
    goal=np.column_stack((np.cross(tangent,normal),tangent,normal))
    pairs=[]
    beds=[bed0, _bed_mat(home[3:6])]
    heads=[head0, _head_mat(home[6:9]), np.eye(3)]
    if broad:
        for seed in kin.seed_states(current,settings.ik_seeds):
            s = np.asarray(seed, dtype=float)
            beds.append(_bed_mat(s[3:6]))
            heads.append(_head_mat(s[6:9]))
    # A quality-equivalent pure-yaw allocation can use both motors at once.
    if rotary and not world and np.allclose(normal,[0,0,1],atol=1e-10) and np.allclose(head0[:,2],[0,0,1],atol=1e-10) and np.allclose(bed0[:,2],[0,0,1],atol=1e-10):
        head_index=6+kin.wrist_sequence.index('Z')
        vb,vh=kin.machine.axes[5].speed,kin.machine.axes[head_index].speed
        if vb is not None and vh is not None:
            yaw_b=np.rad2deg(np.arctan2(bed0[1,0],bed0[0,0]));yaw_h=np.rad2deg(np.arctan2(head0[1,0],head0[0,0]))
            target=np.rad2deg(np.arctan2(goal[1,0],goal[0,0]))
            delta=(target-(yaw_h-yaw_b)+180)%360-180
            beds.insert(0,_rz(yaw_b-delta*vb/(vb+vh)))
    for bed in beds:
        desired=goal if world else bed@goal
        head=desired if rotary else align_up(head0,normal if world else bed@normal)
        pairs.append((bed,head))
    if not world:
        for head in heads:
            if rotary:bed=head@goal.T
            else:
                # Align the current transformed build normal with held head-up.
                old=bed0@normal;cross=np.cross(old,head[:,2]);sine=np.linalg.norm(cross)
                helper=np.array([1.,0.,0.]) if abs(old[0])<.8 else np.array([0.,1.,0.])
                correction=(Rotation.from_rotvec(cross/sine*np.arctan2(sine,np.dot(old,head[:,2]))).as_matrix()
                            if sine>1e-12 else np.eye(3) if np.dot(old,head[:,2])>0 else Rotation.from_rotvec(unit(np.cross(old,helper))*np.pi).as_matrix())
                bed=correction@bed0
            pairs.append((bed,head))
    branches=[];seen=set();matrix_seen=set()
    for bed,head in pairs:
        matrix_key=tuple(np.round(np.r_[bed.ravel(),head.ravel()],10))
        if matrix_key in matrix_seen:continue
        matrix_seen.add(matrix_key);audit.checkpoint()
        bed_states=local_states((current[3:6],) if world else euler_states(bed,'XYZ',kin.minimum[3:6],kin.maximum[3:6],current[3:6]),current[3:6],broad)
        head_states=local_states(euler_states(head,kin.wrist_sequence,kin.minimum[6:9],kin.maximum[6:9],current[6:9]),current[6:9],broad)
        products=itertools.product(bed_states,head_states)
        while True:
            batch=list(itertools.islice(products,1024))
            if not batch:break
            rounded=np.round(np.asarray(batch).reshape(-1,6),8)
            for (b,h),row in zip(batch,rounded):
                key=tuple(row)
                if key in seen:continue
                seen.add(key);branches.append((bed,head,b,h))
    # Compile the ACTUAL FK matrices of every legal representation once.
    # Keep desired matrices separately so endpoint equations are unchanged.
    rotations=np.asarray([(b,h) for _,_,b,h in branches]).reshape(-1,6)
    desired_bed=np.array([b for b,_,_,_ in branches]).reshape(-1,3,3)
    desired_head=np.array([h for _,h,_,_ in branches]).reshape(-1,3,3)
    # detect_wrist proves this rigid topology. Use precisely forward()'s bed
    # formula and the same SciPy head convention, batched over all branches;
    # no component-frame construction or forward-cache churn is necessary.
    actual_bed=np.empty((len(rotations),3,3));actual_head=np.empty_like(actual_bed)
    if len(rotations):
        if world:actual_bed[:]=np.eye(3)
        else:
            a,b,c=np.deg2rad(rotations[:,:3]).T
            ca,cb,cc=np.cos([a,b,c]);sa,sb,sc=np.sin([a,b,c])
            actual_bed[:,0,:]=np.column_stack((cb*cc,-cb*sc,sb))
            actual_bed[:,1,:]=np.column_stack((ca*sc+sa*sb*cc,ca*cc-sa*sb*sc,-sa*cb))
            actual_bed[:,2,:]=np.column_stack((sa*sc-ca*sb*cc,sa*cc+ca*sb*sc,ca*cb))
        if kin.wrist_sequence in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX'):
            actual_head[:]=_tait_bryan_matrices(kin.wrist_sequence,rotations[:,3:])
        else:
            actual_head[:]=Rotation.from_euler(kin.wrist_sequence,rotations[:,3:],degrees=True).as_matrix()
    def angular(a,b):return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',unit(a),unit(b)),-1,1)))
    normal_error=angular(actual_head[:,:,2],actual_bed@normal) if len(branches) else np.empty(0)
    tangent_error=(angular(actual_head@kin.tool_tangent,actual_bed@tangent)
                   if rotary and len(branches) else np.zeros(len(branches)))
    tilts=[i for i,axis in enumerate(kin.wrist_sequence) if axis!='Z']
    pure_yaw=((world|np.all(rotations[:,:2]==0,axis=1))&np.all(rotations[:,3+np.array(tilts)]==0,axis=1))
    return (rotations,desired_bed,desired_head,actual_bed,actual_head,
            normal_error,tangent_error,pure_yaw),len(matrix_seen)


@timed('kinematics.wrist_inverse')
def solve_wrist(kin,point,normal,tangent,current,settings,audit,rotary,broad,world):
    from .kinematics import Candidate,DeferredPose
    from .quality import batch_pose_quality
    current=np.asarray(current)
    key=(np.asarray(normal).tobytes(),np.asarray(tangent).tobytes() if rotary else b'',
         current[3:].tobytes(),rotary,broad,world,settings.ik_seeds,
         tuple(axis.speed for axis in kin.machine.axes))
    cached=kin._wrist_cache.get(key)
    cache_hit=cached is not None
    if cached is None:
        cached=_orientation_branches(kin,normal,tangent,current,settings,audit,rotary,broad,world)
        kin._wrist_cache[key]=cached
        if len(kin._wrist_cache)>512:kin._wrist_cache.popitem(last=False)
    else:kin._wrist_cache.move_to_end(key)
    (rotations,beds,heads,actual_beds,actual_heads,normal_errors,tangent_errors,pure_yaw),rotation_pairs=cached
    candidates=[]
    if len(rotations):
        audit.checkpoint()
        tcp=kin._tcp
        targets=np.broadcast_to(point,(len(rotations),3)) if world else beds@point
        xyz=targets-heads@tcp
        xyz[pure_yaw,2]=point[2]-tcp[2]
        joints=np.column_stack((xyz,rotations))
        legal=(np.all(joints>=kin.minimum-1e-7,axis=1)&np.all(joints<=kin.maximum+1e-7,axis=1))
        joints=np.clip(joints,kin.minimum,kin.maximum)
        expected=np.broadcast_to(point,(len(rotations),3)) if world else actual_beds@point
        tips=joints[:,:3]+actual_heads@tcp
        ups=actual_heads[:,:,2]
        errors=np.linalg.norm(tips-expected,axis=1)
        valid=legal&(errors<=settings.position_tolerance)&(normal_errors<=settings.orientation_tolerance)&(tangent_errors<=settings.orientation_tolerance)
        scores=batch_pose_quality(kin,joints,tips,ups,expected,current)
        for index in np.flatnonzero(valid):
            pose=DeferredPose(kin,joints[index],tips[index],ups[index])
            candidates.append(Candidate(pose,tuple(scores[index]),float(errors[index]),
                                        float(normal_errors[index]),float(tangent_errors[index]),rotary,
                                        endpoint_key=(beds[index].tobytes(),heads[index].tobytes(),joints[index,:3].tobytes())))
    candidates.sort(key=lambda c:c.score)
    audit.emit('ik_analytic_wrist','Evaluated exact bed/wrist pose alternatives',level='DEBUG',
               data={'candidates':len(candidates),'rotation_pairs':rotation_pairs,'rotary':rotary,'broad':broad,'orientation_cache_hit':cache_hit,'batched_exact_quality':True},
               math={'equations':['R_tool = R_bed * [cross(t,n), t, n] for rotary poses',
                                  'XYZ = R_bed*p - R_tool*TCP; enumerate legal Euler branches and windings'],
                     'quality_order':['negative_height_mm','body_angle_radians','tip_distance_mm','time_or_transform_count','transformation_count'],
                     'fidelity_is_feasibility_constraint':True})
    return candidates


@timed('kinematics.upright_wrist')
def upright_wrist(kin,point,normal,tangent,current,settings,audit,rotary,yaw):
    """A direct upright family; world yaw is independent of normal fidelity.

    Original mathematics: Rb*n=ez and Rh*ez=ez. For tangent following,
    Rb=Rz(yaw)*[cross(t,n),t,n]^T and Rh=Rz(yaw). Otherwise
    Rb=Rz(yaw)*A, A*n=ez; head yaw remains independently free.
    All endpoints still need actual collision, routing and material checks.
    """
    from .kinematics import Candidate,DeferredPose
    from .quality import batch_pose_quality
    if not kin.wrist_sequence:return []
    n=unit(normal);t=np.asarray(tangent)-n*np.dot(n,tangent)
    if np.linalg.norm(t)<1e-10:return []
    t=unit(t);rz=_rz(yaw)
    if rotary:
        bed=rz@np.column_stack((np.cross(t,n),t,n)).T
        heads=[rz]
    else:
        cross=np.cross(n,[0.,0.,1.]);sine=np.linalg.norm(cross)
        align=(Rotation.from_rotvec(cross/sine*np.arctan2(sine,n[2])).as_matrix() if sine>1e-12
               else np.eye(3) if n[2]>0 else Rotation.from_rotvec([np.pi,0.,0.]).as_matrix())
        bed=rz@align
        old=kin.forward(current).frames[kin.machine.tool][:3,:3]
        head_yaw=np.rad2deg(np.arctan2(old[1,0],old[0,0]))
        heads=[_rz(head_yaw),rz,np.eye(3)]
    joints=[];keys=[];seen=set()
    beds=list(euler_states(bed,'XYZ',kin.minimum[3:6],kin.maximum[3:6],current[3:6]))
    for head in heads:
        xyz=bed@point-head@kin._tcp
        if not np.all((xyz>=kin.minimum[:3]-1e-7)&(xyz<=kin.maximum[:3]+1e-7)):
            audit.checkpoint()
            continue
        hs=list(euler_states(head,kin.wrist_sequence,kin.minimum[6:9],kin.maximum[6:9],current[6:9]))
        bed_key,head_key=bed.tobytes(),head.tobytes()
        xyz=np.clip(xyz,kin.minimum[:3],kin.maximum[:3]);endpoint=(bed_key,head_key,xyz.tobytes())
        count=len(beds)*len(hs)
        if not count:continue
        bs=np.asarray(beds);hs=np.asarray(hs)
        for start in range(0,count,1024):
            i=np.arange(start,min(start+1024,count));q=np.empty((len(i),9))
            q[:,:3]=xyz;q[:,3:6]=bs[i//len(hs)];q[:,6:]=hs[i%len(hs)]
            if rotary:
                # Only one head family; both Euler lists are already unique
                # under the same rounded key and bounded by joint limits.
                for value in q:
                    audit.checkpoint();joints.append(value);keys.append(endpoint)
            else:
                for value,key in zip(q,np.round(q,9)):
                    audit.checkpoint();key=tuple(key)
                    if key in seen:continue
                    seen.add(key);joints.append(value);keys.append(endpoint)
    if not joints:return []
    q=np.asarray(joints);beds=_tait_bryan_matrices('XYZ',q[:,3:6])
    heads=(_tait_bryan_matrices(kin.wrist_sequence,q[:,6:9])
           if kin.wrist_sequence in ('XYZ','XZY','YXZ','YZX','ZXY','ZYX')
           else Rotation.from_euler(kin.wrist_sequence,q[:,6:9],degrees=True).as_matrix())
    tips=q[:,:3]+heads@kin._tcp;targets=beds@point;ups=heads[:,:,2]
    errors=np.linalg.norm(tips-targets,axis=1)
    scores=batch_pose_quality(kin,q,tips,ups,targets,current)
    # Evaluate exactly the same angular predicate for every candidate in a
    # vectorized batch. Normalize both operands, as in math3d.angle.
    def angular(a,b):
        return np.rad2deg(np.arccos(np.clip(np.sum(unit(a)*unit(b),axis=1),-1.,1.)))
    normal_errors=angular(ups,beds@n)
    tangent_errors=angular(heads@kin.tool_tangent,beds@t) if rotary else np.zeros(len(q))
    valid=(errors<=settings.position_tolerance)&(normal_errors<=settings.orientation_tolerance)&(tangent_errors<=settings.orientation_tolerance)
    result=[]
    for i in np.flatnonzero(valid):
        result.append(Candidate(DeferredPose(kin,q[i],tips[i],ups[i]),tuple(scores[i]),float(errors[i]),float(normal_errors[i]),float(tangent_errors[i]),rotary,True,endpoint_key=keys[i]))
    return sorted(result,key=lambda c:c.score)
