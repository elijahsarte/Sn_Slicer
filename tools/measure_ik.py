"""Compare exact and iterative solvers on the same saved Benchy targets."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sn_slicer.audit import Audit
from sn_slicer.config import Settings, default_machine
from sn_slicer.kinematics import Kinematics


def main():
    cases=[]; previous=None
    for line in Path(sys.argv[1]).open(encoding="utf8"):
        event=json.loads(line)
        if event["stage"]!="instruction": continue
        instruction=event["data"]["instruction"]
        if instruction["kind"]=="extrude" and previous:
            delta=np.array(instruction["point"])-previous["point"]
            if np.linalg.norm(delta)>1e-7:
                cases.append((instruction["point"],instruction["normal"],delta/np.linalg.norm(delta),previous["joints"],instruction["mode"]=="rotary"))
        previous=instruction
        if len(cases)==24: break
    settings=Settings(record_state=False,record_replay=False,visual_enabled=False,log_steps=False)
    audit=Audit(settings,Path("artifacts")/"performance-checks"); results={}
    try:
        for name in ("general", "exact"):
            machine=default_machine()
            if name=="general":machine.axes[0].transforms[0].vector=("q+0","0","0")
            kin=Kinematics(machine); begin=time.perf_counter(); errors=[]
            for p,n,t,q,rotary in cases:
                candidates=kin.solve(p,n,t,np.array(q),settings,audit,rotary=rotary)
                if not candidates: raise RuntimeError(name+" could not solve a benchmark target")
                errors.append(candidates[0].position_error)
            results[name]={"seconds":time.perf_counter()-begin,"maximum_position_error_mm":max(errors)}
        results["targets"]=len(cases);results["speed_ratio"]=results["general"]["seconds"]/results["exact"]["seconds"]
        Path("artifacts/kinematics-performance.json").write_text(json.dumps(results,indent=2),encoding="utf8")
        print(json.dumps(results,indent=2))
    finally:audit.close()


if __name__=="__main__":main()
