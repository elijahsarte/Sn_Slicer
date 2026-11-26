"""General, topology-independent equivalence checks for cached rigid transforms."""
import itertools
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sn_slicer.config import Machine, Component, Axis, Transform, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import translation, rotation, expression, transform_points, unit, angle
from sn_slicer.wrist import euler_states


def arbitrary_machine():
    return Machine(components=[Component(name='mount',origin=(1,2,3)),Component(name='fixture',parent='mount',origin=(0,2,0)),Component(name='link',origin=(5,0,1)),Component(name='tool',parent='link',origin=(0,0,2)),Component(name='sensor',parent='tool')],axes=[Axis(name='J0',component='mount',minimum=-90,maximum=90,transforms=[Transform(vector=('1','2','3'),amount='q/2',origin=(1,2,3)),Transform(kind='translate',vector=('q/9','0','sin(radians(q))'))]),Axis(name='J1',component='link',minimum=-90,maximum=90,transforms=[Transform(vector=('0','1','q/100'),amount='q')]),Axis(name='J2',component='mount',minimum=-90,maximum=90,transforms=[Transform(kind='translate',vector=('0','q/3','0'))]),Axis(name='J3',component='tool',minimum=-90,maximum=90,transforms=[Transform(kind='translate',vector=('q','q/2','0')),Transform(vector=('1','0','0'),amount='q/4')])],bed='fixture',tool='tool',tcp=(.5,-.2,1.0),tool_up=(0,1,3))


def scalar_reference(kin,q):
    m=kin.machine
    local={c.name:translation(c.origin) for c in m.components}
    for i,(a,v) in enumerate(zip(m.axes,q)):
        for transform in a.transforms:
            vector=[expression(x)(v) for x in transform.vector]
            piece=translation(vector) if transform.kind=='translate' else rotation(vector,expression(transform.amount)(v),transform.origin)
            local[a.component]=local[a.component]@piece
    frames={'world':np.eye(4)}
    def resolve(name):
        if name not in frames:frames[name]=resolve(kin.components[name].parent)@local[name]
        return frames[name]
    for c in m.components:resolve(c.name)
    tool=frames[m.tool]
    return frames,transform_points(tool,m.tcp),unit(tool[:3,:3]@m.tool_up)


@pytest.mark.parametrize('factory',[default_machine,arbitrary_machine])
@pytest.mark.parametrize('seed',range(6))
def test_fk_reference_with_cache_eviction(factory,seed):
    kin=Kinematics(factory());rng=np.random.default_rng(seed)
    kin.analytic_cartesian=False;kin.wrist_sequence=None;kin._forward_cache.clear()
    for q in rng.uniform(kin.minimum,kin.maximum,(28,len(kin.home))):
        reference,tip,up=scalar_reference(kin,q);pose=kin.forward(q)
        for name in reference:
            np.testing.assert_allclose(pose.frames[name],reference[name],atol=2e-12,rtol=2e-13)
            assert not pose.frames[name].flags.writeable
        np.testing.assert_allclose(pose.tip,tip,atol=2e-12,rtol=2e-13)
        np.testing.assert_allclose(pose.up,up,atol=2e-12,rtol=2e-13)
        assert kin.forward(q) is pose


@pytest.mark.parametrize('source,expected',[('0',0.),('pi',np.pi),('sin(pi/2)',1.),('2**3',8.),('q',3.),('q/2+1',2.5)])
def test_expression_result(source,expected):
    assert expression(source)(3.)==pytest.approx(expected)


@pytest.mark.parametrize('source',['1/0','2**17','1e10','sqrt(-1)','q*1e10'])
def test_expression_invalid_domain(source):
    with pytest.raises((ValueError,ZeroDivisionError,OverflowError)):expression(source)(2.)


@pytest.mark.parametrize('seq',[''.join(s) for s in itertools.permutations('XYZ')])
def test_all_euler_representations_are_legal(seq):
    for angles in ([30,90,40],[-28,-90,57],[70,-15,123]):
        matrix=Rotation.from_euler(seq,angles,degrees=True).as_matrix()
        states=list(euler_states(matrix,seq,[-720]*3,[720]*3,angles))
        assert states and any(np.allclose(s,angles,atol=1e-7) for s in states)
        for s in states:
            np.testing.assert_allclose(Rotation.from_euler(seq,s.copy(),degrees=True).as_matrix(),matrix,atol=1e-8)
            assert not s.flags.writeable
