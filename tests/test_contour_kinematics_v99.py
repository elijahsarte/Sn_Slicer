"""Independent scalar witnesses for the structural hot-path changes."""
import itertools, math, warnings
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sn_slicer.math3d import resample
from sn_slicer.conventional import PathSegment, _ordered_paths
from sn_slicer.contours import _runs
from sn_slicer.wrist import euler_states
from sn_slicer.kinematics import Kinematics
from test_generic_ik import _arbitrary_machine


def scalar_resample(points, spacing):
    result=[points[0]]
    for a,b in zip(points[:-1],points[1:]):
        count=max(1,int(np.ceil(np.linalg.norm(b-a)/spacing)))
        result.extend(a+(b-a)*t for t in np.linspace(0,1,count+1)[1:])
    return np.array(result)

@pytest.mark.parametrize('spacing',[.01,.25,1.,10.])
@pytest.mark.parametrize('seed',[0,1,2,3])
def test_resampling_exact(seed,spacing):
    rng=np.random.default_rng(seed);p=rng.normal(size=(200,3)).cumsum(axis=0)
    p[10]=p[9];p[20]=p[19]+[spacing,0,0]
    np.testing.assert_array_equal(resample(p,spacing),scalar_resample(p,spacing))

@pytest.mark.parametrize('spacing',[.5,1.,np.nextafter(1.,0),np.nextafter(1.,2)])
def test_integer_boundary_and_long_edge(spacing):
    p=np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,0.],[2.,1.,1.],[70000.,1.,1.]])
    np.testing.assert_array_equal(resample(p,spacing),scalar_resample(p,spacing))

@pytest.mark.parametrize('seed',[0,1,2,3,4])
@pytest.mark.parametrize('advancing',[False,True])
@pytest.mark.parametrize('initial',[False,True])
def test_original_order(seed,advancing,initial):
    rng=np.random.default_rng(seed)
    p=[PathSegment(rng.integers(-5,6,(2,3)).astype(float),0,('wall','solid','infill')[i%3],0.) for i in range(110)]
    deferred={id(x):float(i%3) for i,x in enumerate(p) if i%9==0}
    closing={id(x):float(i%5) for i,x in enumerate(p) if i%4==0}
    prev=np.zeros(3) if initial else None; start=prev; paths=p.copy();expected=[]
    while paths:
        i=min(range(len(paths)),key=lambda i:(2 if id(paths[i]) in deferred else int(paths[i].role!='wall'),closing.get(id(paths[i]),paths[i].points[0,1]) if advancing and paths[i].role=='solid' else -deferred.get(id(paths[i]),0.),0 if prev is None else np.linalg.norm(paths[i].points[0]-prev),i))
        x=paths.pop(i);expected.append(id(x));prev=x.points[-1]
    assert [id(x) for x in _ordered_paths(p,start,deferred,closing,advancing,1)]==expected

@pytest.mark.parametrize('closed',[False,True])
def test_run_partitions(closed):
    for size in range(1,9):
        for bits in itertools.product((False,True),repeat=size):
            m=np.array(bits);groups=np.split(np.arange(len(m)),np.flatnonzero(np.diff(m.astype(int)))+1)
            if closed and len(groups)>1 and m[0]==m[-1]:groups=[np.r_[groups[-1],groups[0]],*groups[1:-1]]
            assert [g.tolist() for g in _runs(m,closed)]==[g.tolist() for g in groups]

@pytest.mark.parametrize('seq',['XYZ','XZY','YXZ','YZX','ZXY','ZYX'])
@pytest.mark.parametrize('limits',[(-1440.,1440.),(-180.000000001,179.999999999)])
def test_euler_periodic_and_clipped(seq,limits):
    target=Rotation.from_euler(seq,[27.,-52.,81.],degrees=True).as_matrix()
    base=Rotation.from_matrix(target).as_euler(seq,degrees=True)
    lo,hi=(limits[0],)*3,(limits[1],)*3
    expected=[];seen=set()
    for branch in (base,np.array([base[0]+180,180-base[1],base[2]+180])):
        ranges=[range(math.ceil((l-v)/360-1e-9),math.floor((h-v)/360+1e-9)+1) for l,h,v in zip(lo,hi,branch)]
        for shift in itertools.product(*ranges):
            v=np.clip(branch+360*np.asarray(shift),lo,hi);key=tuple(np.round(v,9))
            if key not in seen and np.max(np.abs(Rotation.from_euler(seq,v,degrees=True).as_matrix()-target))<=1e-8:
                seen.add(key);expected.append(v)
    np.testing.assert_allclose(list(euler_states(target,seq,lo,hi,[0.,0.,0.])),expected,atol=1e-10,rtol=0)

@pytest.mark.parametrize('world',[False,True])
@pytest.mark.parametrize('rotary',[False,True])
def test_endpoint_jacobian(world,rotary):
    k=Kinematics(_arbitrary_machine());g=k.generic_ik;q=k.home.astype(float);p=np.array([4.,-2.,3.]);n=np.array([0.,0.,1.]);t=np.array([0.,1.,0.]);r,j,_=g.calculate(q,p,n,t,q,world=world,rotary=rotary)
    for i in range(len(q)):
        h=1e-5;plus=q.copy();minus=q.copy();plus[i]+=h;minus[i]-=h
        rp=g.calculate(plus,p,n,t,q,world=world,rotary=rotary,derivatives=False)[0];rm=g.calculate(minus,p,n,t,q,world=world,rotary=rotary,derivatives=False)[0]
        np.testing.assert_allclose(j[:,i],(rp-rm)/(2*h),atol=1e-7,rtol=1e-6)


def test_generator_timing_excludes_consumer(monkeypatch,tmp_path):
    from sn_slicer import performance as perf
    clock=[0];monkeypatch.setattr(perf,'_clock',lambda:clock[0]);p=perf.Performance(tmp_path,write_files=False)
    @perf.timed('contours.generator')
    def gen():
        clock[0]+=10
        sent=yield 1
        assert sent==7
        clock[0]+=20
        yield 2
        clock[0]+=30
        return 42
    token=perf._active.set(p)
    try:
        g=gen();assert next(g)==1;assert not p.stack
        clock[0]+=1000;assert g.send(7)==2;assert not p.stack
        clock[0]+=1000
        with pytest.raises(StopIteration) as stopped:next(g)
        assert stopped.value.value==42
        assert p.operations['contours.generator']==[3,60,60,30]
    finally:perf._active.reset(token)


def test_generator_throw_and_close(tmp_path):
    from sn_slicer import performance as perf
    p=perf.Performance(tmp_path,write_files=False);closed=[]
    @perf.timed('contours.generator')
    def gen():
        try:
            try:yield 1
            except ValueError:yield 2
        finally:closed.append(True)
    token=perf._active.set(p)
    try:
        g=gen();assert next(g)==1;assert g.throw(ValueError())==2;g.close();assert closed==[True];assert not p.stack
    finally:perf._active.reset(token)
