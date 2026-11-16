"""Exact pose candidates for a proven XYZ carriage / bed / spherical wrist.

New analytic geometry, not extracted from main.ipynb. Custom chains and pivots
remain on the general solver. Motion interpolation and collisions remain with
the planner; this only constructs exact endpoint alternatives.
"""
import itertools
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
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        base=Rotation.from_matrix(matrix).as_euler(sequence,degrees=True)
    return tuple(base)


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
        windings=[range(int(np.ceil((lo-v)/360-1e-9)),int(np.floor((hi-v)/360+1e-9))+1) for v,lo,hi in zip(branch,minimum,maximum)]
        values=[];keys=[];pending=set()
        for winding in itertools.product(*windings):
            value=np.clip(branch+360*np.array(winding),minimum,maximum)
            key=tuple(np.round(value,9))
            if key in seen or key in pending:continue
            values.append(value);keys.append(key);pending.add(key)
        if not values:continue
        # Evaluate the same exact Euler representations together, preserving
        # branch/winding order and the original absolute matrix tolerance.
        matrices=Rotation.from_euler(sequence,np.asarray(values),degrees=True).as_matrix()
        valid=np.all(np.abs(matrices-matrix)<=1e-8,axis=(1,2))
        for value,key,accepted in zip(values,keys,valid):
            if accepted:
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


def _orientation_branches(kin,normal,tangent,current,settings,audit,rotary,broad,world):
    """Point-independent legal rotations; retain branches outside the XYZ reach."""
    bed0=Rotation.from_euler('XYZ',current[3:6],degrees=True).as_matrix()
    head0=Rotation.from_euler(kin.wrist_sequence,current[6:9],degrees=True).as_matrix()
    goal=np.column_stack((np.cross(tangent,normal),tangent,normal))
    pairs=[]
    beds=[bed0,Rotation.from_euler('XYZ',kin.home[3:6],degrees=True).as_matrix()]
    heads=[head0,Rotation.from_euler(kin.wrist_sequence,kin.home[6:9],degrees=True).as_matrix(),np.eye(3)]
    if broad:
        for seed in kin.seed_states(current,settings.ik_seeds):
            beds.append(Rotation.from_euler('XYZ',seed[3:6],degrees=True).as_matrix())
            heads.append(Rotation.from_euler(kin.wrist_sequence,seed[6:9],degrees=True).as_matrix())
    # A quality-equivalent pure-yaw allocation can use both motors at once.
    if rotary and not world and np.allclose(normal,[0,0,1],atol=1e-10) and np.allclose(head0[:,2],[0,0,1],atol=1e-10) and np.allclose(bed0[:,2],[0,0,1],atol=1e-10):
        head_index=6+kin.wrist_sequence.index('Z')
        vb,vh=kin.machine.axes[5].speed,kin.machine.axes[head_index].speed
        if vb is not None and vh is not None:
            yaw_b=np.rad2deg(np.arctan2(bed0[1,0],bed0[0,0]));yaw_h=np.rad2deg(np.arctan2(head0[1,0],head0[0,0]))
            target=np.rad2deg(np.arctan2(goal[1,0],goal[0,0]))
            delta=(target-(yaw_h-yaw_b)+180)%360-180
            beds.insert(0,Rotation.from_euler('Z',yaw_b-delta*vb/(vb+vh),degrees=True).as_matrix())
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
        for b,h in itertools.product(bed_states,head_states):
            key=tuple(np.round(np.r_[b,h],8))
            if key in seen:continue
            seen.add(key);branches.append((bed,head,b,h))
    # Compile the ACTUAL FK matrices of every legal representation once.
    # Keep desired matrices separately so endpoint equations are unchanged.
    rotations=np.array([np.r_[b,h] for _,_,b,h in branches]).reshape(-1,6)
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
        actual_head[:]=Rotation.from_euler(kin.wrist_sequence,rotations[:,3:],degrees=True).as_matrix()
    def angular(a,b):return np.rad2deg(np.arccos(np.clip(np.einsum('ij,ij->i',unit(a),unit(b)),-1,1)))
    normal_error=angular(actual_head[:,:,2],actual_bed@normal) if len(branches) else np.empty(0)
    tangent_error=(angular(actual_head@kin.tool_tangent,actual_bed@tangent)
                   if rotary and len(branches) else np.zeros(len(branches)))
    tilts=[i for i,axis in enumerate(kin.wrist_sequence) if axis!='Z']
    pure_yaw=((world|np.all(rotations[:,:2]==0,axis=1))&np.all(rotations[:,3+np.array(tilts)]==0,axis=1))
    return (rotations,desired_bed,desired_head,actual_bed,actual_head,
            normal_error,tangent_error,pure_yaw),len(matrix_seen)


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
        if len(kin._wrist_cache)>64:kin._wrist_cache.popitem(last=False)
    else:kin._wrist_cache.move_to_end(key)
    (rotations,beds,heads,actual_beds,actual_heads,normal_errors,tangent_errors,pure_yaw),rotation_pairs=cached
    candidates=[]
    if len(rotations):
        audit.checkpoint()
        targets=np.broadcast_to(point,(len(rotations),3)) if world else beds@point
        xyz=targets-heads@np.asarray(kin.machine.tcp)
        xyz[pure_yaw,2]=point[2]-kin.machine.tcp[2]
        joints=np.column_stack((xyz,rotations))
        legal=(np.all(joints>=kin.minimum-1e-7,axis=1)&np.all(joints<=kin.maximum+1e-7,axis=1))
        joints=np.clip(joints,kin.minimum,kin.maximum)
        expected=np.broadcast_to(point,(len(rotations),3)) if world else actual_beds@point
        tips=joints[:,:3]+actual_heads@np.asarray(kin.machine.tcp)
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
    t=unit(t);rz=Rotation.from_euler('Z',yaw,degrees=True).as_matrix()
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
        heads=[Rotation.from_euler('Z',head_yaw,degrees=True).as_matrix(),rz,np.eye(3)]
    joints=[];keys=[];seen=set()
    beds=list(euler_states(bed,'XYZ',kin.minimum[3:6],kin.maximum[3:6],current[3:6]))
    for head in heads:
        for b,h in itertools.product(beds,euler_states(head,kin.wrist_sequence,kin.minimum[6:9],kin.maximum[6:9],current[6:9])):
            audit.checkpoint();xyz=bed@point-head@np.asarray(kin.machine.tcp)
            q=np.r_[xyz,b,h];key=tuple(np.round(q,9))
            if key in seen or np.any(q<kin.minimum-1e-7) or np.any(q>kin.maximum+1e-7):continue
            seen.add(key);joints.append(np.clip(q,kin.minimum,kin.maximum))
            keys.append((bed.tobytes(),head.tobytes(),joints[-1][:3].tobytes()))
    if not joints:return []
    q=np.asarray(joints);beds=Rotation.from_euler('XYZ',q[:,3:6],degrees=True).as_matrix()
    heads=Rotation.from_euler(kin.wrist_sequence,q[:,6:9],degrees=True).as_matrix()
    tips=q[:,:3]+heads@np.asarray(kin.machine.tcp);targets=beds@point;ups=heads[:,:,2]
    errors=np.linalg.norm(tips-targets,axis=1)
    scores=batch_pose_quality(kin,q,tips,ups,targets,current)
    result=[]
    for i in range(len(q)):
        normal_error=angle(ups[i],beds[i]@n)
        tangent_error=angle(heads[i]@kin.tool_tangent,beds[i]@t) if rotary else 0.
        if errors[i]>settings.position_tolerance or max(normal_error,tangent_error)>settings.orientation_tolerance:continue
        result.append(Candidate(DeferredPose(kin,q[i],tips[i],ups[i]),tuple(scores[i]),float(errors[i]),normal_error,tangent_error,rotary,True,endpoint_key=keys[i]))
    return sorted(result,key=lambda c:c.score)
