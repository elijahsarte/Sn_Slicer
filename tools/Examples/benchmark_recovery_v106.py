"""Local matched recovery-control benchmarks. Old archive is required for baseline.
Native chart completion is intentionally not inferred from synthetic dispatch.
"""
import argparse,cProfile,json,runpy,statistics,sys,time,types,zipfile
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from sn_slicer.audit import PlanningError
from sn_slicer.path_arrival import plan_with_arrival_recovery
from sn_slicer.field_layouts import bounded_attachment_trials
from sn_slicer.config import Settings

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('baseline',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args()
    old=types.ModuleType('sn_slicer._baseline_arrival_v105');old.__package__='sn_slicer'
    with zipfile.ZipFile(a.baseline) as z:exec(compile(z.read('sn_slicer/path_arrival.py'),'baseline/path_arrival.py','exec'),old.__dict__)
    t=runpy.run_path(str(ROOT/'tests/Examples/test_stress04_arrival_v106.py'));f=t['F'];path,mapped=t['inputs']();settings=Settings.model_validate(f['settings']);audit=SimpleNamespace(checkpoint=lambda:None,emit=lambda *a,**k:None)
    def dispatch(fn,fail):
        calls=0
        def attempt(*args,**kwargs):
            nonlocal calls
            calls+=1
            if fail and calls==1:raise PlanningError(f['failure']['code'],f['failure']['error'],**f['failure']['details'])
            return True
        planner=SimpleNamespace(plan=SimpleNamespace(instructions=[]),settings=settings,audit=audit,_plan_path_impl=attempt)
        try:result=fn(planner,None,path,mapped,1.,36)
        except PlanningError as exc:result=exc.code
        return {'outcome':result,'planner_invocations':calls}
    def measure(fn,n,reps=5):
        result=fn();times=[]
        for _ in range(reps):
            start=time.perf_counter()
            for i in range(n):fn()
            times.append((time.perf_counter()-start)/n)
        return {'median_s':statistics.median(times),'samples_s':times,'iterations_per_sample':n,'result':result}
    report={}
    for label,fail in [('ordinary_success',False),('recorded_arrival_dispatch',True)]:
        report[label]={key:measure(lambda fn=fn:dispatch(fn,fail),1000) for key,fn in [('before',old.plan_with_arrival_recovery),('after',plan_with_arrival_recovery)]}
    def trials(limit):
        cases=iter(['recorded timeout','recorded chart failure','hypothetical success']);calls=0
        for _,v in limit(cases):
            calls+=1
            if v=='hypothetical success':return {'trials':calls,'outcome':v}
        return {'trials':calls,'outcome':'exhausted'}
    from itertools import islice
    report['chart_dispatch_only']={'before':measure(lambda:trials(lambda x:enumerate(islice(x,2),1)),10000),'after':measure(lambda:trials(bounded_attachment_trials),10000)}
    for endpoint in [False,True]:
        fn=lambda:t['test_recorded_prefix_allows_held_arrival_with_actual_material'](endpoint)
        result=measure(fn,1,5);prof=cProfile.Profile();prof.runcall(fn)
        result['profile']=[{'function':f'{x.code.co_filename}:{x.code.co_name}' if hasattr(x.code,'co_name') else str(x.code),'calls':x.callcount,'exclusive_s':x.inlinetime,'inclusive_s':x.totaltime} for x in sorted(prof.getstats(),key=lambda x:x.inlinetime,reverse=True) if hasattr(x.code,'co_filename') and 'sn_slicer' in x.code.co_filename]
        result['result']='verified clear';report['held_material_other' if endpoint else 'held_material_original']=result
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps({k:{b:{'median_s':r['median_s'],'result':r['result']} for b,r in v.items()} if 'before' in v else {'median_s':v['median_s'],'result':v['result']} for k,v in report.items()},indent=2))
if __name__=='__main__':main()
