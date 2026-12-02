"""Matched recorded branch replays against two separate source checkouts."""
import sys,os,subprocess,json,tempfile,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];test=ROOT/'tests/Examples/test_branch_coherence_v127.py'

def main():
    roots={'before':Path(sys.argv[1]).resolve(),'after':Path(sys.argv[2]).resolve()};out=Path(sys.argv[3]);results=[]
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(3):
            for contour in [1,177]:
                for build in (['before','after'] if rep%2==0 else ['after','before']):
                    env={**os.environ,'PYTHONPATH':str(roots[build]),'OPENBLAS_NUM_THREADS':'1'}
                    run=subprocess.run([sys.executable,str(test),str(contour),str(Path(tmp)/f'{rep}_{contour}_{build}'),'independent'],cwd=roots[build],env=env,capture_output=True,text=True,check=True)
                    data=json.loads(next(l[7:] for l in run.stdout.splitlines() if l.startswith('RESULT ')));results.append({'build':build,'rep':rep,**data})
    out.write_text(json.dumps(results,indent=2));
    for c in [1,177]:
        for build in roots:
            rows=[r for r in results if r['contour']==c and r['build']==build];print(c,build,statistics.median(r['seconds'] for r in rows),rows[0]['search_counts'],rows[0]['actual'],rows[0]['switches'])
if __name__=='__main__':main()
