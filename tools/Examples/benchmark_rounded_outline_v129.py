"""Alternating actual contour replays against a v128 source checkout or cache ablation."""
import argparse,json,os,subprocess,sys,tempfile,shutil,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
TEST=ROOT/'tests/Examples/test_rounded_outline_v129.py'

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path,help='v128 source root; omit with --ablate-cache')
    ap.add_argument('--ablate-cache',action='store_true')
    ap.add_argument('--trials',type=int,default=3)
    args=ap.parse_args()
    if args.trials<1 or (args.ablate_cache==bool(args.baseline)):ap.error('Specify exactly one comparison and a positive trial count')
    with tempfile.TemporaryDirectory(prefix='sn-rounded-v129-') as td:
        base=Path(td)/'variant'
        if args.ablate_cache:
            shutil.copytree(ROOT/'sn_slicer',base/'sn_slicer',ignore=shutil.ignore_patterns('__pycache__'))
            p=base/'sn_slicer/planner.py';s=p.read_text(encoding='utf-8');old='self.world._check_swept_pose(candidate.pose,point)';assert s.count(old)==1;p.write_text(s.replace(old,'self.world.check_pose(candidate.pose,point)'),encoding='utf-8')
        else:base=args.baseline.resolve()
        results={'before':[],'after':[]}
        for i in range(args.trials):
            for label in (('before','after') if i%2==0 else ('after','before')):
                source=base if label=='before' else ROOT
                cmd=[sys.executable,str(TEST),str(Path(td)/f'{label}-{i}'),'independent']
                if label=='before' and not args.ablate_cache:cmd.append('baseline')
                env={**os.environ,'PYTHONPATH':str(source),'OPENBLAS_NUM_THREADS':'1','QT_QPA_PLATFORM':'offscreen'}
                out=subprocess.run(cmd,env=env,cwd=ROOT,text=True,capture_output=True,check=True)
                result=json.loads(next(x[7:] for x in out.stdout.splitlines() if x.startswith('RESULT ')))
                results[label].append(result['seconds']);print(json.dumps({'variant':label,'trial':i+1,**result}),flush=True)
        print(json.dumps({label:statistics.median(times) for label,times in results.items()}))
if __name__=='__main__':main()
