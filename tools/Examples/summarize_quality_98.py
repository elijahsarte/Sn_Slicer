"""Compile measured outcomes, preserve failed records, and collect generated models."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def link(path,label):return f'[{label}](<{str(Path(path).resolve()).replace(chr(92),"/")}>)'


def command_diagnostics(measurement):
    from sn_slicer.export import load_program
    program=load_program(measurement['program'])
    previous=[axis['home'] for axis in program.machine['axes']]
    rotations=[i for i,axis in enumerate(program.machine['axes'])
               if any(operation['kind']=='rotate' for operation in axis['transforms'])]
    counts=Counter();flow=Counter();rotary_counts=Counter()
    for instruction in program.instructions:
        if instruction.kind=='extrude':
            counts[instruction.mode]+=1;flow[instruction.mode]+=instruction.extrusion
            for i in rotations:
                if abs(instruction.joints[i]-previous[i])>1e-6:
                    rotary_counts[program.machine['axes'][i]['name']]+=1
        previous=instruction.joints
    metrics=measurement['simulation']
    return {'case':measurement['case'],'measurement':measurement['result_file'],
            'missing_reference_fraction':1-metrics['coverage'],
            'outside_printed_fraction':metrics['excess'],
            'commanded_material_mm3':metrics['commanded_material_mm3'],
            'simulated_material_mm3':metrics['simulated_material_mm3'],
            'extrusion_instruction_modes':dict(counts),'filament_mm_by_mode':dict(flow),
            'changing_rotary_controls_during_extrusion':dict(rotary_counts)}


def main():
    # Two attempts stopped while the drive was full, including their result
    # writer. Preserve the original console/progress and mark the missing
    # measurement explicitly instead of inventing a completion or score.
    recovery=ROOT/'artifacts/quality_98/recording-recovery'
    for case in ('hook','mushroom'):
        folder=ROOT/'artifacts/quality_98/final'/case;progress=folder/'progress.json'
        destination=recovery/case/'result.json'
        if not destination.exists() and not (folder/'result.json').exists() and progress.exists():
            last=json.loads(progress.read_text(encoding='utf-8'))
            destination.parent.mkdir(parents=True,exist_ok=True)
            report={'case':case,'model':str(ROOT/'examples'/(case+'.stl')),'run_status':'recording_failed','complete':False,
                    'meets_98_percent':False,'simulation_status':'not run; no saved instruction prefix',
                    'failure':{'code':'BENCHMARK_STORAGE_LIMIT','message':last['message']},
                    'original_console':str(folder/'console.txt'),'last_saved_progress':last,
                    'original_recorded_mtime':progress.stat().st_mtime,'metadata_only_recovery':True}
            destination.write_text(json.dumps(report,indent=2),encoding='utf-8')
            os.utime(destination,(progress.stat().st_mtime,progress.stat().st_mtime))
    subprocess.run([sys.executable,str(ROOT/'tools/Examples/collect_quality_98.py')],check=True)
    out=ROOT/'outputs/quality_98_20261106';data=json.loads((out/'quality_data.json').read_text(encoding='utf-8'))
    attempts={r['attempt_id']:r for r in data['attempts']};selected=[];diagnostics=[]
    model_output=ROOT/'sliced_models/quality_98';model_output.mkdir(parents=True,exist_ok=True)
    manifest=model_output/'manifest.json'
    previous=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else []
    lines=['# Slicing and reconstruction measurements','',
        f'**{data["passing_models"]} of {data["model_count"]} examples currently meet 98% with a complete job and complete independent simulation. The requirement is not met for the entire suite.**','',
        f'The workbook retains {data["attempt_count"]} attempts, including bounded prefixes, preparation errors, storage failures and separate resimulations. Every one of the 25 example STLs was attempted; a failed preparation is not a completed print or proof of machine impossibility.','',
        link(out/'Slicing_Quality_Results.xlsx','Excel workbook')+' · '+link(ROOT/'docs/CORE_ALGORITHM_CHANGES.md','Detailed core mathematics and changes'),'',
        '## Per-model outcomes','',
        '| Model | Complete-job IoU | Grid | Threshold | Best partial overlap | Latest result |',
        '| --- | ---: | ---: | --- | ---: | --- |']
    for m in data['models']:
        complete=attempts.get(m['measured']);latest=attempts.get(m['latest'],{});partial=attempts.get(m['partial'])
        score=complete['simulation']['similarity'] if complete else None
        status='PASS' if score is not None and score>=.98 else 'BELOW 98%' if score is not None else 'NO COMPLETE JOB'
        failure=latest.get('failure') or latest.get('simulation_failure') or {}
        reason=failure.get('code') or latest.get('run_status','not recorded')
        measured=f'{100*score:.4f}%' if complete else '—'
        grid=f'{complete["simulation"]["spacing_mm"]:.2f} mm' if complete else '—'
        prefix=f'{100*partial["simulation"]["similarity"]:.2f}%' if partial else '—'
        lines.append(f'| {link(m["source"],m["case"])} | {measured} | {grid} | {status} | {prefix} | {link(latest["result_file"],reason) if latest else reason} |')
        if complete:
            diagnostics.append(command_diagnostics(complete))
            program=Path(complete['program']);identifier=hashlib.sha256(program.read_bytes()).hexdigest()[:10]
            target=model_output/('meets_98' if score>=.98 else 'below_98');target.mkdir(exist_ok=True)
            saved=target/(m['case']+'--'+identifier+'.snjob');shutil.copy2(program,saved)
            mesh=target/(m['case']+'--'+identifier+'-reconstructed.stl')
            with gzip.open(complete['reconstruction'],'rb') as source,mesh.open('wb') as destination:shutil.copyfileobj(source,destination)
            selected.append({'case':m['case'],'similarity':score,'bead_model':complete['simulation'].get('material_model_version',2),
                             'grid_mm':complete['simulation']['spacing_mm'],'program':str(saved),'reconstruction':str(mesh),'measurement':complete['result_file']})
    manifest.write_text(json.dumps(selected,indent=2),encoding='utf-8')
    (ROOT/'artifacts/quality_98/model-diagnostics.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
    # These are regenerable copies, not original runs. Remove only files
    # explicitly owned by the previous manifest, after new outputs exist.
    retained={Path(row[key]).resolve() for row in selected for key in ('program','reconstruction')}
    for row in previous:
        for key in ('program','reconstruction'):
            path=Path(row[key]).resolve()
            if (path not in retained and path.is_relative_to(model_output.resolve())
                    and path.parent.name in ('meets_98','below_98') and path.is_file()):
                path.unlink()
    lines+=['','## Complete-output diagnosis','',
            '| Model | Original volume missing | Printed volume outside original | Rotary controls changing during extrusion |',
            '| --- | ---: | ---: | --- |']
    for row in diagnostics:
        controls=', '.join(row['changing_rotary_controls_during_extrusion']) or 'none'
        lines.append(f'| {row["case"]} | {100*row["missing_reference_fraction"]:.3f}% | {100*row["outside_printed_fraction"]:.3f}% | {controls} |')
    lines+=['', 'Missing volume is a fraction of the original; outside volume is a fraction of the reconstructed material. The saved command analysis also records instruction modes and filament by mode in `model-diagnostics.json`. These are observations of the saved jobs, not claims of globally optimal routing. Regenerated examples can change both process settings and algorithm revision; only the controlled thin-rib comparison below isolates the gap-pass change.','',
        '## What failed and what changed','',
        'The stress suite stops mainly in geometry preparation: TetGen errors, cell limits, collapsed flattened contact charts, and unsupported field candidates. A contact tetrahedron whose four fixed vertices are moved to z=0 necessarily has zero determinant. Adding arm axes cannot repair that chosen chart. A different partition or multiple/curved charts are required; the logs do not establish global machine impossibility.','',
        'Native meshing now runs in a cancellable subprocess, with an explicit time limit and interior-refinement budget. Specific process/resource failures remain distinct from geometry, IK, collision and material-support failures. No support or collision check was disabled to obtain a result.','',
        'The thin-rib controlled test improves from 78.2030% to 98.2945% with identical machine/process settings and the same reconstruction model. Adaptive gap paths use a library medial axis as a proposal and exact GEOS clearance for each complete segment/cap. They target intended solid regions, preserving sparse infill voids.','',
        'Other changes include midpoint sections in identity domains, bounded exact contact queries, proven rigid FK, exact spherical-wrist alternatives, timed yaw sharing, tolerance-bounded circular rotary paths, and affine support-box unions. The full equations, restrictions and source attribution are in the core change log.','',
        'The collision-index microbenchmark processes the same 65,536 insertions and 4,096 queries. Query counts match, while CPU time falls from 22.796875 s to 1.593750 s (14.30×) and cumulative tree-build points from 16,809,984 to 360,448. This measures the index workload, not total slicer speed. Property tests also compare exact returned point/radius multisets.','',
        'The wrist endpoint microbenchmark retains the same 81 ordered candidates and scores, but forms 81 rather than 35,721 bed/head winding products. CPU time falls from 2.8125 to 0.2500 seconds (11.25×) for that workload. Local continuation bounds are filtered before the product; broad search and later collision/support checks remain unchanged. The earlier faster-arm whole-model attempt still reached a segment budget and is retained as a failed attempt.','',
        'Historical secondary Hausdorff measurements could suffer stride aliasing: a sampled 1.14 mm fluted-hub witness was only 0.03 mm from the full reconstructed triangle surface. Revision .17 replaces that sampling with exact SciPy nearest-neighbor queries over all raster boundary points, within an explicit allocation budget. The full-grid IoU calculation, reconstructed material and 98% rule are unchanged. Historical raw metrics remain available with their original method/point counts.','',
        'The full-set check of the earlier 0.20 mm-layer / 0.30 mm-line hub keeps exactly the same 97.938432% IoU, but finds a different 1.103087 mm worst surface pair: a small internal pore is far from the original exterior. This is a real defect in the geometric reconstruction. Narrower 0.25 mm lines also remained below 98%; no general improvement from line narrowing is claimed. '+link(ROOT/'artifacts/quality_98/surface-section-diagnosis.png','Reconstructed cross-section and pore witness')+' · '+link(ROOT/'artifacts/quality_98/surface-witness-direction-check.json','Both witness-direction checks')+'.','',
        '## How the measurements were made','',
        'Complete native jobs and incomplete prefixes were saved and reloaded before simulation. Reconstruction executes only joint coordinates, durations and extrusion, not planned target points, target normals, the source mesh or gap-width annotations. The original supplies only the comparison mask and common-grid bounds.','',
        'IoU is one minus SciPy Jaccard dissimilarity. Grid origin/shape and intersection/union counts are retained. Full-density infill is used. No fitted alignment, replacement of deposited geometry by reference geometry, custom similarity weighting or partial-job pass is used. [SciPy metric definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html).','',
        'The geometric bead model is an assumption, not a thermal/flow simulation. Version 2 inferred smaller height at nominal width; version 3 holds nominal standoff, observes smaller parallel-plane steps when available and infers width from material per executed length. Historical measurements are preserved and the workbook records model/revision. Both baseline and adaptive controlled tests use version 3.','',
        'The main result uses the newest completed command file with a current material-model comparison, then the finest comparison grid for that job. Re-simulating an older file does not make its slicing result newer. Scores never select the job or grid. Short time limits and transient full-disk failures are test interruptions, not measured final quality. Machine/profile, process settings, hash and revision differences are explicit in the raw records.','',
        'One refinement worker started during the package rename using active revision .15 instead of the intended frozen .14. Its actual package path, revision and 53 source hashes were recorded correctly. Every recorded source file has been recovered byte-for-byte in `artifacts/quality_98/migration-source-15/sn_slicer`; `source-proof.json` verifies the hashes. Reproduce that particular run with this engine. Later harness versions freeze source before dispatch and verify the loaded package path before slicing, rejecting mismatches. Original records and scores were not rewritten.','',
        '## Saved outputs and recovery','',
        link(model_output,'Generated printer programs and reconstructed STL models')+' contains separate `meets_98` and `below_98` folders and a measurement manifest. A watertight generated surface alone does not imply a threshold pass.','',
        'New application runs save `.snjob`, `.snlog` and `.snreplay`; older `.ffjob`, `.fflog` and `.ffreplay` resources remain readable. The longer frozen-engine benchmark runs retain their original `resume.ffreplay` names, with model, machine/settings, instructions and verified path checkpoints. Import that file using Resume from saved file. Geometry changes can require regeneration and prefix verification.','',
        'The benchmark intentionally uses compact command/checkpoint diagnostics rather than full-state logs. The application’s configurable full-state logging remains available. Original runs were preserved.','']
    (ROOT/'artifacts/quality_98/REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Report and generated-model manifest saved',len(selected),'complete model selections')


if __name__=='__main__':main()
