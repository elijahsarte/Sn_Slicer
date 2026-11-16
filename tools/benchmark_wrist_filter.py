"""Measure equivalent early/late winding rejection, not whole-slicer speed."""
from pathlib import Path
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import sn_slicer.wrist as wrist
from sn_slicer.audit import Audit
from sn_slicer.config import Axis,Settings,Transform,default_machine
from sn_slicer.kinematics import Kinematics


def main():
    output=ROOT/'artifacts/quality_98/wrist-filter-benchmark.json'
    if output.exists():raise FileExistsError('Preserve the earlier measurement')
    machine=default_machine();next(c for c in machine.components if c.name=='nozzle').parent='arm'
    for letter in 'XYZ':
        vector=['0']*3;vector['XYZ'.index(letter)]='1'
        machine.axes.append(Axis(name='Head'+letter,component='arm',speed=120,
                                 transforms=[Transform(vector=tuple(vector))]))
    for axis in machine.axes[3:]:axis.minimum=-720;axis.maximum=720
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,log_level='WARNING')
    original=wrist.local_states;rows=[];reference=None
    try:
        for label in ('late_rejection','early_rejection'):
            states=[]
            def filter_states(values,current,broad):
                values=list(values);retained=original(values,current,broad) if label=='early_rejection' else values
                states.append([len(values),len(retained)]);return retained
            wrist.local_states=filter_states
            kin=Kinematics(machine);current=kin.home.copy();current[2]=40
            audit=Audit(settings,output.parent/'wrist-filter-workload')
            try:
                cpu=time.process_time();wall=time.perf_counter()
                candidates=kin.solve([2.,-3.,40.],[0.,0.,1.],[0.,1.,0.],current,settings,audit,rotary=True)
                elapsed=time.perf_counter()-wall;cpu=time.process_time()-cpu
            finally:audit.close()
            values=[([*c.pose.q],c.score,c.position_error,c.orientation_error,c.tangent_error) for c in candidates]
            if reference is None:reference=values
            else:assert values==reference
            products=sum(states[i][1]*states[i+1][1] for i in range(0,len(states),2))
            rows.append({'method':label,'cpu_seconds':cpu,'wall_seconds':elapsed,
                         'state_counts':states,'joint_products':products,'accepted_candidates':len(candidates)})
    finally:wrist.local_states=original
    report={'workload':'one exact endpoint, six rotary controls with ±720 degree limits',
            'identical_ordered_candidates_and_scores':True,'runs':rows,
            'cpu_speedup':rows[0]['cpu_seconds']/rows[1]['cpu_seconds']}
    output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
