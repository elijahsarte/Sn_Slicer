"""Matched recorded-edge benchmark across two source trees, isolated interpreters."""
import argparse, json, os, re, statistics, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path);p.add_argument('--repeats',type=int,default=3);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    witness=(a.candidate/'tests/Examples/test_failure_recovery_v108.py').resolve();out={}
    for repeat in range(a.repeats):
        for label,src in ([('baseline',a.baseline),('candidate',a.candidate)] if repeat%2==0 else [('candidate',a.candidate),('baseline',a.baseline)]):
            target=(a.output/f'{label}-{repeat+1}').resolve();target.mkdir(exist_ok=True);env={**os.environ,'PYTHONPATH':str(src.resolve()),'SN_V108_PROFILE':'1'}
            if label=='baseline':env['SN_V108_COMPARE_BASELINE']='1'
            else:env.pop('SN_V108_COMPARE_BASELINE',None)
            run=subprocess.run([sys.executable,str(witness),'edge',str(target)],cwd=target,env=env,capture_output=True,text=True,timeout=180)
            (target/'console.txt').write_text(run.stdout+run.stderr);assert run.returncode==0,run.stdout+run.stderr
            match=re.search(r'COMPLETED_EDGE (\d+) seconds ([\deE.+-]+) extrusion ([\deE.+-]+)',run.stdout);assert match
            profile=json.loads((target/'edge_performance.json').read_text());row={'commands':int(match[1]),'seconds':float(match[2]),'extrusion_mm':float(match[3]),'groups':profile['groups'],'operations':profile['operations'],'worker':profile['parallel_numeric_completed']};out.setdefault(label,[]).append(row);print(label,repeat+1,run.stdout.strip(),flush=True)
    summary={k:{'median_s':statistics.median(x['seconds'] for x in rows),'commands': [x['commands'] for x in rows],'min_s':min(x['seconds'] for x in rows),'max_s':max(x['seconds'] for x in rows)} for k,rows in out.items()};summary['speedup']=summary['baseline']['median_s']/summary['candidate']['median_s'];(a.output/'summary.json').write_text(json.dumps({'summary':summary,'samples':out},indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
