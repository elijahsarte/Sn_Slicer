"""Finer-grid checks of complete new jobs, preserving earlier measurements."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',default='gap-improved')
    parser.add_argument('--output',default='grid-checks')
    parser.add_argument('--only',nargs='+')
    parser.add_argument('--pitches',nargs='+',type=float)
    args=parser.parse_args()
    import math
    from benchmark_examples import model_list
    if args.only and any(case not in {name for name,_ in model_list()} for case in args.only):
        parser.error('--only must name an example model')
    if args.pitches and any(not math.isfinite(p) or not .025<=p<=5 for p in args.pitches):
        parser.error('--pitches must be finite values from 0.025 to 5 mm')
    from sn_slicer.algorithm import ALGORITHM_REVISION
    from sn_slicer.audit import json_value
    from sn_slicer.export import load_program
    from sn_slicer.geometry import load_document
    from sn_slicer.simulation import simulate_program
    base=ROOT/'artifacts/quality_98'
    source=(base/args.batch).resolve();output=(base/args.output).resolve()
    if (not source.is_relative_to(base.resolve()) or not output.is_relative_to(base.resolve())
            or any(p.casefold()=='old' for p in (*source.parts,*output.parts))):
        raise ValueError('Comparison inputs and outputs must stay in quality_98, excluding Old')
    output.mkdir(exist_ok=True)
    cases=[(c,args.pitches or (.06,)) for c in args.only] if args.only else [('cylinder',(.08,)),('hybrid-fluted_hub',(.08,.06))]
    for case,pitches in cases:
        original=json.loads((source/case/'result.json').read_text(encoding='utf-8'))
        program=load_program(original['program']);document=load_document(original['model'])
        assert program.complete and program.source_sha256==document.digest
        for pitch in pitches:
            folder=output/(case+f'--p{pitch:.2f}');folder.mkdir(exist_ok=True)
            if (folder/'result.json').exists():raise FileExistsError('Do not overwrite a recorded measurement')
            started=time.perf_counter()
            report={'case':case,'model':original['model'],'program':original['program'],
                    'algorithm_revision':program.stats.get('algorithm_revision'),'simulation_revision':ALGORITHM_REVISION,
                    'attempt_kind':'finer-grid independent resimulation of complete new job','run_status':'complete',
                    'complete':True,'source_sha256':document.digest,'machine':program.machine,'settings':program.settings,
                    'instructions':len(program.instructions),'extrusions':sum(i.kind=='extrude' for i in program.instructions),
                    'requested_pitch_mm':pitch,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'threshold':.98}
            import sn_slicer
            report['simulation_source_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                              for p in Path(sn_slicer.__file__).parent.glob('*.py')}
            try:
                def checkpoint():
                    if time.perf_counter()-started>900:raise TimeoutError('Finer-grid comparison exceeded 900 seconds')
                result=simulate_program(program,document.mesh,pitch,checkpoint=checkpoint)
                report.update(simulation=result.metrics,simulation_status='complete',meets_98_percent=result.metrics['similarity']>=.98)
                destination=folder/'reconstructed.stl.gz'
                with gzip.open(destination,'wb',compresslevel=3) as out:out.write(result.mesh.export(file_type='stl'))
                report.update(reconstruction=str(destination),reconstruction_triangles=len(result.mesh.faces))
            except Exception as exc:
                report.update(simulation_status='simulation failed',simulation_failure={'code':getattr(exc,'code',type(exc).__name__),'message':str(exc)},meets_98_percent=False)
            report['simulation_seconds']=time.perf_counter()-started;report['total_seconds']=report['simulation_seconds']
            (folder/'result.json').write_text(json.dumps(json_value(report),indent=2,allow_nan=False),encoding='utf-8')
            print(case,pitch,report.get('simulation',{}).get('similarity'),report.get('simulation_failure'),flush=True)


if __name__=='__main__':main()
