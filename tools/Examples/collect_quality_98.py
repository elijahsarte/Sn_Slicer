"""Collect immutable per-attempt evidence without converting failures to scores."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/Examples'))
from benchmark_examples import model_list


def select_measurement(rows):
    """Newest completed command file, then its finest current-model comparison.

    Re-simulating an older job must not make that job newer than a regenerated
    one. Command-file timestamps select the job; scores never participate.
    """
    if not rows:
        return None
    version=max(r['simulation'].get('material_model_version',2) for r in rows)
    current=[r for r in rows if r['simulation'].get('material_model_version',2)==version]
    def command_time(row):
        source=Path(row['program']) if row.get('program') else None
        return source.stat().st_mtime_ns if source and source.is_file() else 0
    newest=max(current,key=lambda r:(command_time(r),r.get('program','')))
    same_job=[r for r in current if r.get('program')==newest.get('program')]
    return min(same_job,key=lambda r:(r['simulation'].get('spacing_mm',1e6),-r['file_mtime']))


def main():
    output=ROOT/'outputs/quality_98_20261106';output.mkdir(parents=True,exist_ok=True)
    attempts=[];base=ROOT/'artifacts/quality_98'
    for batch in sorted(base.iterdir()):
        if not batch.is_dir():continue
        for path in sorted(batch.glob('*/result.json')):
            report=json.loads(path.read_text(encoding='utf-8'))
            if report.get('case') not in {name for name,_ in model_list()}:continue
            report={**report,'attempt_id':batch.name+'/'+path.parent.name,'result_file':str(path.resolve()),
                    'file_mtime':path.stat().st_mtime}
            attempts.append(report)
    attempts.sort(key=lambda r:r['file_mtime'])
    models=[]
    for case,source in model_list():
        rows=[r for r in attempts if r['case']==case]
        complete=[r for r in rows if r.get('complete') and r.get('simulation_status')=='complete'
                  and isinstance(r.get('simulation',{}).get('similarity'),(int,float))]
        measured=select_measurement(complete)
        partial=[r for r in rows if not r.get('complete') and r.get('extrusions',0)>0
                 and isinstance(r.get('simulation',{}).get('similarity'),(int,float))]
        best_partial=max(partial,key=lambda r:r['simulation']['similarity']) if partial else None
        latest=rows[-1] if rows else None
        models.append({'case':case,'source':str(source),'group':'Stress 15' if case.startswith('stress-') else 'Hybrid' if case.startswith('hybrid-') else 'Basic',
                       'attempt_count':len(rows),'measured':measured['attempt_id'] if measured else None,
                       'latest':latest['attempt_id'] if latest else None,
                       'partial':best_partial['attempt_id'] if best_partial else None})
    passing=sum(bool(m['measured']) and next(r for r in attempts if r['attempt_id']==m['measured'])['simulation']['similarity']>=.98 for m in models)
    data={'threshold':.98,'models':models,'attempts':attempts,'passing_models':passing,
          'model_count':len(models),'attempt_count':len(attempts)}
    (output/'quality_data.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'models':len(models),'attempts':len(attempts),'passing':passing,
                      'complete_models':sum(bool(m['measured']) for m in models),'failures':dict(Counter(r.get('failure',{}).get('code') for r in attempts))},indent=2))


if __name__=='__main__':main()
