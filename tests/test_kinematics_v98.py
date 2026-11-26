"""Independent witnesses for v98 vectorized and differential rigid kernels."""
import itertools
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sn_slicer.config import default_machine, Transform
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import rotation, unit
from sn_slicer.wrist import euler_states
from test_generic_ik import _arbitrary_machine

@pytest.mark.parametrize('sequence', [''.join(p) for p in itertools.permutations('XYZ')])
@pytest.mark.parametrize('angles', [(30.,-24.,55.), (15.,90.,-32.),(-150.,-90.,82.), (180.,0.,180.), (2.,89.99999,3.)])
def test_windings_reconstruct_and_match_independent_enumeration(sequence,angles):
    import warnings, math
    matrix=Rotation.from_euler(sequence,angles,degrees=True).as_matrix()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        base=Rotation.from_matrix(matrix).as_euler(sequence,degrees=True)
    limits=(-360.,)*3,(360.,)*3
    branches=[base,np.array([base[0]+180,180-base[1],base[2]+180])]
    if abs(abs(base[1])-90)<1e-7:
        parity=1 if sequence in ('XYZ','YZX','ZXY') else -1
        for third in (14.,-360.,360.):branches.append(np.array([base[0]-parity*np.sign(base[1])*third,base[1],third]))
    expected=[];seen=set()
    for branch in branches:
        ranges=[range(math.ceil((lo-v)/360-1e-9),math.floor((hi-v)/360+1e-9)+1) for lo,hi,v in zip(*limits,branch)]
        for shifts in itertools.product(*ranges):
            value=np.clip(branch+360*np.asarray(shifts),*limits);key=tuple(np.round(value,9))
            if key not in seen and np.all(abs(Rotation.from_euler(sequence,value,degrees=True).as_matrix()-matrix)<=1e-8):
                expected.append(value);seen.add(key)
    actual=list(euler_states(matrix,sequence,*limits,(0.,0.,14.)))
    np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)

@pytest.mark.parametrize('factory',[default_machine,_arbitrary_machine])
@pytest.mark.parametrize('size',[0,1,15,16,257])
def test_batch_matches_scalar_rigid_chain(factory,size):
    kin=Kinematics(factory());rng=np.random.default_rng(198)
    q=rng.uniform(kin.minimum,kin.maximum,(size,len(kin.home)))
    points,normals=kin.part_poses(q)
    assert points.shape==normals.shape==(size,3)
    for i,v in enumerate(q):
        pose=kin.forward(v);bed=pose.frames[kin.machine.bed]
        np.testing.assert_allclose(points[i],bed[:3,:3].T@(pose.tip-bed[:3,3]),atol=2e-11,rtol=0)
        np.testing.assert_allclose(normals[i],bed[:3,:3].T@pose.up,atol=2e-12,rtol=0)

def test_nonlinear_derivative_at_bound_and_interior():
    kin=Kinematics(_arbitrary_machine());g=kin.generic_ik
    assert 0 in g._nonlinear_derivatives and 3 in g._nonlinear_derivatives
    for i in (0,3):
        for q in (kin.minimum[i],0.,kin.maximum[i]):
            m,d=g._axis_with_derivative(i,q,kin.minimum[i],kin.maximum[i]);h=1e-4
            numerical=(g._axis_matrix(i,q+h)-g._axis_matrix(i,q-h))/(2*h)
            np.testing.assert_allclose(d,numerical,atol=1e-9,rtol=1e-8)
            np.testing.assert_array_equal(m,g._axis_matrix(i,q))

@pytest.mark.parametrize('direction',[(1,2,3),(-.1,2,-3),(1e-20,2e-20,3e-20)])
@pytest.mark.parametrize('degrees',[-720.,-180.,1e-8,37.,180.,360.,1e8])
def test_scalar_quaternion_against_scipy(direction,degrees):
    pivot=np.array([2.,-3.,4.]);actual=rotation(direction,degrees,pivot)
    r=Rotation.from_rotvec(unit(direction)*np.deg2rad(degrees)).as_matrix()
    np.testing.assert_allclose(actual[:3,:3],r,atol=5e-10,rtol=0)
    np.testing.assert_allclose(actual[:3,3],pivot-r@pivot,atol=3e-9,rtol=0)

def test_unsupported_direction_retains_scalar_path():
    m=_arbitrary_machine();m.axes[2].transforms=[Transform(vector=('1','q/100','0'),amount='q')]
    k=Kinematics(m);assert 2 not in k.generic_ik._batch_axes and 2 not in k.generic_ik._nonlinear_derivatives
    q=np.tile(k.home,(32,1));q[:,2]=np.linspace(-20,20,len(q))
    p,n=k.part_poses(q)
    for i,v in enumerate(q):
        pose=k.forward(v);bed=pose.frames[m.bed]
        np.testing.assert_allclose(p[i],bed[:3,:3].T@(pose.tip-bed[:3,3]),atol=1e-11)
