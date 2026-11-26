"""Unprofiled reproducible medians, with numerical witnesses for each workload.
Run with the desired checkout as the working directory and PYTHONPATH=.
This script can also be copied out and run against an older checkout.
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sn_slicer.config import Axis, Transform, Component, Machine, Settings, default_machine
from sn_slicer.kinematics import Kinematics
from sn_slicer.math3d import rotation,translation,angle,expression,unit
from sn_slicer.wrist import upright_wrist,euler_states,_euler_values,_euler_base

class QuietAudit:
    def checkpoint(self): pass
    def emit(self,*args,**kwargs): pass

def arbitrary():
    machine=default_machine()
    machine.components.append(Component(name='payload',parent='nozzle',origin=(2,3,4)))
    machine.axes[0].transforms=[Transform(kind='translate',vector=('q','q/10','sin(radians(q))')),Transform(vector=('0','1','1'),amount='q/9',origin=(1,2,3))]
    machine.axes[3].transforms=[Transform(vector=('1','0.2','0'),amount='q/2'),Transform(kind='translate',vector=('0','q/20','0'))]
    return machine

def wrist_machine():
    machine=default_machine();next(c for c in machine.components if c.name=='nozzle').parent='arm'
    for letter in 'XYZ':
        vector=['0']*3;vector['XYZ'.index(letter)]='1'
        machine.axes.append(Axis(name='Head'+letter,component='arm',speed=15,transforms=[Transform(vector=tuple(vector))]))
    return machine

def main():
    rng=np.random.default_rng(31295);kin=Kinematics(default_machine());generic=Kinematics(arbitrary());wrist=Kinematics(wrist_machine());audit=QuietAudit();settings=Settings(record_state=False,record_replay=False)
    q=rng.uniform(kin.minimum*.8,kin.maximum*.8,(1800,6));g=rng.uniform(generic.minimum*.8,generic.maximum*.8,(1800,6))
    g[:,3:]=np.round(g[:,3:]/15)*15
    vectors=rng.normal(size=(12000,3));vectors2=rng.normal(size=(12000,3));angles=rng.uniform(-180,180,12000)
    jac_q=g[:200];normal=unit([.1,.2,1.]);tangent=unit(np.cross(normal,[1.,0.,0.]));point=np.array([2.,3.,42.]);current=wrist.home.copy();current[2]=42
    def forwards(k,states):
        k._forward_cache.clear();k._cached_operations.cache_clear()
        if hasattr(k,'_cached_axis_product'):k._cached_axis_product.cache_clear()
        return np.array([np.r_[p.tip,p.up,p.frames[k.machine.bed].ravel()] for v in states for p in [k.forward(v)]])
    def jacobians():
        return np.array([generic.generic_ik.calculate(v,point,normal,tangent,generic.home,rotary=True)[1] for v in jac_q])
    def wrists():
        _euler_base.cache_clear();_euler_values.cache_clear();wrist._forward_cache.clear()
        results=[]
        for yaw in np.linspace(-70,70,40):
            cs=upright_wrist(wrist,point,normal,tangent,current,settings,audit,True,float(yaw))
            results.extend(c.pose.q for c in cs)
        return np.asarray(results)
    def eulers():
        _euler_base.cache_clear();_euler_values.cache_clear()
        rows=[]
        for a in angles[:200]:
            m=Rotation.from_euler('XYZ',[a,30.,50.],degrees=True).as_matrix()
            rows.extend(euler_states(m,'XYZ',[-360]*3,[360]*3,[0]*3))
        return np.array(rows)
    workloads={
        'Cartesian FK / 1800 uncached poses':lambda:forwards(kin,q),
        'Custom coupled FK / 1800 uncached poses':lambda:forwards(generic,g),
        'Custom analytic Jacobians / 200 poses':jacobians,
        'Upright wrist / 40 targets':wrists,
        'Euler branches / 200 matrices':eulers,
        'Vector angles / 12000 pairs':lambda:np.array([angle(a,b) for a,b in zip(vectors,vectors2)]),
        'Axis rotations / 12000 transforms':lambda:np.array([rotation((0,0,1),a) for a in angles]),
        'Translations / 12000 matrices':lambda:np.array([translation(a) for a in vectors]),
        'Expression evaluation / 60000 calls':lambda:np.array([f(x) for x in angles for f in (expression('0'),expression('1'),expression('q'),expression('sin(pi/2)'),expression('q/10'))])}
    output={};witness={}
    for name,fn in workloads.items():
        expected=fn();samples=[]
        for _ in range(5):
            start=time.perf_counter();actual=fn();samples.append(time.perf_counter()-start)
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-10)
        output[name]={'median_s':statistics.median(samples),'samples_s':samples,'shape':list(expected.shape)};witness[name]=expected
    path=Path(sys.argv[1]);path.write_text(json.dumps(output,indent=2));np.savez_compressed(path.with_suffix('.npz'),**witness)
    print(json.dumps(output,indent=2))
if __name__=='__main__':main()
