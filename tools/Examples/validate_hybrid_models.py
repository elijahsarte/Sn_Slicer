"""Generate composite stress models and run the public slicer/simulator APIs.

Outputs retain each attempt's settings, full-state log, failure, printer program
when complete, reconstructed material, comparison image and library metrics.
"""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon, box as planar_box

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sn_slicer.audit import Audit, json_value
from sn_slicer.config import Settings, default_machine, load_machine
from sn_slicer.export import load_program
from sn_slicer.geometry import allowed_path, load_document, mesh_from_polygon
from sn_slicer.planner import Planner
from sn_slicer.simulation import simulate_program
from sn_slicer.solid_boolean import boolean
from sn_slicer.support import verify_program_support


def box(size, center):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(center)
    return mesh


def cylinder(radius, bottom, top, x=0., y=0.):
    mesh = trimesh.creation.cylinder(radius, top-bottom, sections=64)
    mesh.apply_translation((x, y, (bottom+top)/2))
    return mesh


def loft(heights, profile, sections=128):
    theta = np.linspace(0, 2*np.pi, sections, endpoint=False)
    rings = [np.column_stack((profile(theta, z), np.full(sections, z))) for z in heights]
    vertices = np.vstack([*rings, rings[0].mean(axis=0), rings[-1].mean(axis=0)])
    faces = []
    for layer in range(len(rings)-1):
        for i in range(sections):
            j = (i+1)%sections
            a, b = layer*sections+i, layer*sections+j
            faces.extend(((a, b, b+sections), (a, b+sections, a+sections)))
    bottom, top = len(vertices)-2, len(vertices)-1
    last = (len(rings)-1)*sections
    for i in range(sections):
        j = (i+1)%sections
        faces.extend(((bottom, j, i), (top, last+i, last+j)))
    return trimesh.Trimesh(vertices, faces, process=True)


def fluted_hub():
    def profile(theta, z):
        t = (z-.8)/4.7
        angle = theta+t*np.pi/3
        radius = 3.1-.3*t+.22*np.cos(6*theta)
        return np.column_stack((radius*np.cos(angle), radius*np.sin(angle)))
    parts = [box([12, 10, 1.2], [0, 0, .6]), loft(np.linspace(.8, 5.5, 25), profile),
             box([3.5, 3.2, 2.4], [0, 0, 6.3])]
    parts.extend(box([1.6, 1.2, 4], [x, 0, 2.8]) for x in (-3.1, 3.1))
    parts.extend(box([1.1, 1.5, 3], [0, y, 2.3]) for y in (-3.05, 3.05))
    solid = boolean(parts, 'union')
    holes = [cylinder(.8, -.1, 8)]
    holes.extend(cylinder(.65, -.1, 1.4, x, y) for x in (-4.7, 4.7) for y in (-3.7, 3.7))
    return boolean([solid, boolean(holes, 'union')], 'difference')


def dome_chimney():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=4.5)
    sphere.apply_translation((0, 0, 1))
    dome = boolean([sphere, box([12, 12, 6], [0, 0, 4])], 'intersection')
    tower = box([2.8, 2.8, 4.5], [0, 0, 5.25])
    tower.apply_transform(trimesh.transformations.rotation_matrix(np.pi/6, [0, 0, 1]))
    solid = boolean([box([12, 12, 1.2], [0, 0, .6]), dome, tower], 'union')
    cuts = [cylinder(.85, -.1, 8), box([1.4, 2., 10], [4., 0, 4.9])]
    cuts.extend(cylinder(.65, -.1, 1.4, x, y) for x in (-4.9, 4.9) for y in (-4.9, 4.9))
    return boolean([solid, boolean(cuts, 'union')], 'difference')


def twisted_duct():
    def profile(theta, z, inner=False):
        t = np.clip((z-1)/6, 0, 1)
        exponent = 2.2+1.8*np.cos(np.pi*t)**2
        radius = (1.5 if inner else 3.35)-.15*t
        xy = radius*np.column_stack((np.sign(np.cos(theta))*np.abs(np.cos(theta))**(2/exponent),
                                    np.sign(np.sin(theta))*np.abs(np.sin(theta))**(2/exponent)))
        angle = .4*np.sin(np.pi*t)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        return xy @ rotation.T+[np.sin(np.pi*t), .35*np.sin(2*np.pi*t)]
    outer = loft(np.linspace(.8, 7, 33), profile)
    inner = loft(np.r_[-.2, np.linspace(.8, 7, 33), 8.8], lambda theta, z: profile(theta, z, True))
    solid = boolean([box([11, 11, 1.2], [0, 0, .6]), outer,
                     box([4.2, 4.2, 2.0], [0, 0, 7.5])], 'union')
    return boolean([solid, inner], 'difference')


def hooked_keyway():
    angles = np.linspace(np.pi, -.4*np.pi, 97)
    outer = np.column_stack((2.8+3.3*np.cos(angles), 5.5+3.3*np.sin(angles)))
    inner = np.column_stack((2.8+1.8*np.cos(angles[::-1]), 5.5+1.8*np.sin(angles[::-1])))
    hook = mesh_from_polygon(Polygon(np.vstack((outer, inner))), -1.2, 1.2)
    hook.vertices = hook.vertices[:, [2, 0, 1]]
    solid = boolean([box([7, 6, 1.2], [0, 0, .6]), box([2.4, 1.5, 5], [0, -.25, 3.2]),
                     hook, box([3.8, 2., 1.], [0, 4., 3.2])], 'union')
    return boolean([solid, box([.8, 1.1, 1.4], [0, 4.6, 3.2])], 'difference')


def bored_saddle():
    outline = planar_box(-2, -5, 2, 5).union(Point(0, -5).buffer(2, quad_segs=32)).union(Point(0, 5).buffer(2, quad_segs=32))
    bridge = mesh_from_polygon(outline, 5.4, 7.4)
    solid = boolean([box([6, 4, 1.2], [0, 0, .6]), box([4, 4, 5], [0, 0, 3.3]), bridge], 'union')
    bores = []
    for y in (-4.6, 4.6):
        bore = trimesh.creation.cylinder(.5, 5.2, sections=64)
        bore.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
        bore.apply_translation([0, y, 6.4])
        bores.append(bore)
    keyway = box([.8, 5.2, .6], [1.85, 4.6, 7.3])
    return boolean([solid, *bores, keyway], 'difference')


CASES = {
    'fluted_hub': (fluted_hub, 'Twisting six-lobed hub, four rectangular ribs, square crown, axial bore and mounting holes'),
    'dome_chimney': (dome_chimney, 'Faceted spherical dome joined to a rotated square chimney and a rectangular keyway'),
    'twisted_duct': (twisted_duct, 'Hollow curved duct with changing superellipse sections, an S-bend, square base and square outlet'),
    'hooked_keyway': (hooked_keyway, 'Thick reentrant curved hook joined to a cubic foot, rectangular stem and notched end tab'),
    'bored_saddle': (bored_saddle, 'Rounded two-wing saddle, rectangular pedestal and plinth, blind side bores and a rectangular keyway'),
}


def generate(root, names=None):
    target = allowed_path(root/'examples/hybrid_validation')
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = target/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if names and manifest_path.is_file() else {}
    for name in names or CASES:
        create, description = CASES[name]
        mesh = create()
        if not mesh.is_volume or len(mesh.split()) != 1:
            raise ValueError(f'{name} is not a single watertight solid')
        path = target/(name+'.stl')
        mesh.export(path)
        manifest[name] = {'file': str(path), 'description': description, 'faces': len(mesh.faces),
                          'volume_mm3': mesh.volume, 'dimensions_mm': mesh.extents.tolist()}
    (target/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def render(document, result, report, target):
    import pyvista as pv
    def polydata(mesh):
        return pv.PolyData(mesh.vertices, np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel())
    plotter = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(1500, 550))
    for panel in range(3):
        plotter.subplot(0, panel)
        plotter.set_background('#f4f7fb')
        plotter.enable_parallel_projection()
        plotter.add_axes()
        if panel != 1:
            plotter.add_mesh(polydata(document.mesh), color='#7c98b1', opacity=.3 if panel == 2 else 1.)
        if panel and result is not None:
            plotter.add_mesh(polydata(result.mesh), color='#d47812', opacity=.8 if panel == 2 else 1.)
        if panel == 2 and report is not None and len(report.get('faces', [])):
            supports = trimesh.Trimesh(report['vertices'], report['faces'], process=False)
            plotter.add_mesh(polydata(supports), color='#307fca', opacity=.5)
        title = ['Input geometry', 'Simulated material', 'Overlay / support proposal'][panel]
        if panel == 1 and result is None:
            title += '\nNo deposition commands produced'
        elif panel == 1 and result.metrics['partial']:
            title += '\nPartial diagnostic print'
        plotter.add_text(title, font_size=11, color='#243447')
        plotter.view_isometric()
        plotter.reset_camera(bounds=np.asarray(document.mesh.bounds).T.ravel())
        plotter.camera.zoom(.85)
    plotter.screenshot(str(target))
    plotter.close()


def render_catalog(root, manifest):
    import pyvista as pv
    target = root/'artifacts/hybrid_validation/models.png'
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = (len(manifest)+1)//2
    plotter = pv.Plotter(off_screen=True, shape=(rows, 2), window_size=(1200, 500*rows))
    for panel, (name, item) in enumerate(manifest.items()):
        mesh = load_document(item['file']).mesh
        faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel()
        plotter.subplot(panel//2, panel%2)
        plotter.set_background('#f4f7fb')
        # Split sharp edges before interpolating normals, so planar shoulders
        # remain visibly square rather than appearing to be smooth fillets.
        plotter.add_mesh(pv.PolyData(mesh.vertices, faces), color=('#609fa5', '#d09347', '#94ad5b', '#9c83b5')[panel%4],
                         smooth_shading=True, split_sharp_edges=True)
        plotter.add_text(name.replace('_', ' ').title(), font_size=20, color='#243447')
        plotter.enable_parallel_projection(); plotter.add_axes()
        plotter.view_isometric(); plotter.reset_camera(); plotter.camera.zoom(.9)
    plotter.screenshot(str(target)); plotter.close()
    print('CATALOG', target, flush=True)


def run_case(root, output, name, item, pitch, settings, resume_from=None, machine=None):
    directory = output/name
    directory.mkdir(parents=True, exist_ok=True)
    document = load_document(item['file'])
    machine = default_machine() if machine is None else machine
    resume = None
    if resume_from:
        from sn_slicer.recovery import load_saved_slice
        saved = load_saved_slice(resume_from)
        if saved.document.digest != document.digest:
            raise ValueError('Resume input differs from the benchmark model')
        document, machine = saved.document, saved.machine
        settings = saved.settings.model_copy(update={'run_directory': settings.run_directory,
                                                     'output_directory': settings.output_directory})
        resume = saved.at()
    audit = Audit(settings)
    planner = Planner(document, machine, settings, audit)
    data = {'model': name, 'input': item, 'source_sha256': document.digest, 'run_directory': str(audit.directory),
            'state_log': str(audit.state_path), 'settings': settings.model_dump(), 'machine_profile': machine.model_dump(), 'pitch_mm': pitch}
    data['engine_source_hashes'] = {name: hashlib.sha256((root/'sn_slicer'/name).read_bytes()).hexdigest()
                                    for name in ('planner.py', 'support.py', 'conventional.py', 'simulation.py', 'math3d.py', 'collision.py', 'kinematics.py')}
    audit.set_state('engine_source_hashes', data['engine_source_hashes'])
    if resume is not None:
        data['resumed_from'] = str(resume.source)
        data['resumed_instruction_count'] = len(resume.instructions)
        from sn_slicer.snapshot import StateReader
        previous = StateReader(resume.source)
        try:
            data['prior_slicing_wall_seconds'] = previous.db.execute('SELECT max(elapsed) FROM events').fetchone()[0]
        finally:
            previous.close()
    started = time.perf_counter()
    try:
        plan = planner.run(resume=resume)
        data.update(status='complete', printer_program=plan.stats['output_path'], stats=plan.stats)
        # Load the file the app exported, instead of simulating planner memory.
        program = load_program(plan.stats['output_path'])
        data['independent_support_check'] = verify_program_support(program, settings, audit)
        if not data['independent_support_check']['checked']:
            data['status'] = 'verification_failed'
    except Exception as exc:
        if not getattr(exc, '_sn_slicer_logged', False):
            audit.failure(exc)
        data.update(status='blocked', error={'type': type(exc).__name__, 'code': getattr(exc, 'code', 'UNEXPECTED_ERROR'),
                                             'message': str(exc), 'details': getattr(exc, 'details', {})})
        program = planner.plan
    finally:
        data['slicing_wall_seconds'] = time.perf_counter()-started
        audit.close()
    data['constructed_instructions'] = len(program.instructions)
    data['total_observed_slicing_wall_seconds'] = data['slicing_wall_seconds']+data.get('prior_slicing_wall_seconds', 0)
    if resume is not None:
        data['resume_prefix_preserved'] = program.instructions[:len(resume.instructions)] == resume.instructions
    data['constructed_extrusions'] = sum(i.kind == 'extrude' for i in program.instructions)
    result = None
    started = time.perf_counter()
    if program.instructions and any(i.kind == 'extrude' for i in program.instructions):
        try:
            result = simulate_program(program, document.mesh, pitch=pitch)
            mesh_path = directory/('reconstructed.stl' if program.complete else 'partial-reconstruction.stl')
            result.mesh.export(mesh_path)
            data['reconstruction'] = str(mesh_path)
            data['simulation'] = result.metrics
            data['reconstruction_components'] = len(result.mesh.split())
            data['reconstruction_watertight'] = result.mesh.is_watertight
        except Exception as exc:
            data['simulation_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    data['simulation_wall_seconds'] = time.perf_counter()-started
    from sn_slicer.snapshot import StateReader
    reader = StateReader(audit.state_path)
    try:
        proposal = reader.state('support_proposal')
        data['support_proposal_columns'] = 0 if proposal is None else len(proposal['contacts'])
        data['event_count'] = reader.db.execute('SELECT count(*) FROM events').fetchone()[0]
        data['state_log_bytes'] = audit.state_path.stat().st_size
    finally:
        reader.close()
    render(document, result, proposal, directory/'comparison.png')
    data['comparison_image'] = str(directory/'comparison.png')
    (directory/'result.json').write_text(json.dumps(json_value(data), indent=2), encoding='utf-8')
    return data


def collect(root):
    base = root/'artifacts/hybrid_validation'
    attempts, latest = [], {}
    for name in CASES:
        paths = sorted(base.glob(f'*/{name}/result.json'))
        for path in paths:
            data = json.loads(path.read_text(encoding='utf-8'))
            if 'machine_profile' not in data:
                from sn_slicer.snapshot import StateReader
                reader = StateReader(data['state_log'])
                try:
                    data['machine_profile'] = reader.state('machine')
                finally:
                    reader.close()
            if data.get('resumed_from') and data.get('printer_program'):
                from itertools import islice
                from sn_slicer.planner import Instruction
                from sn_slicer.snapshot import StateReader
                program = load_program(data['printer_program'])
                chain, visited, source = [], set(), data['resumed_from']
                count = data['resumed_instruction_count']
                while source and source not in visited:
                    visited.add(source)
                    reader = StateReader(source)
                    try:
                        verified, retained = True, 0
                        for retained, item in enumerate(islice(reader.instructions(), count), 1):
                            if retained > len(program.instructions) or Instruction(**item) != program.instructions[retained-1]:
                                verified = False
                        verified &= retained == count
                        elapsed = reader.db.execute('SELECT max(elapsed) FROM events').fetchone()[0]
                        origin = reader.state('resumed_from', {})
                    finally:
                        reader.close()
                    chain.append({'state_log': source, 'instructions': retained, 'elapsed_seconds': elapsed,
                                  'prefix_preserved': verified})
                    source = origin.get('file')
                    count = origin.get('instructions', 0)
                data['resumption_chain'] = chain
                data['all_resume_prefixes_preserved'] = all(step['prefix_preserved'] for step in chain)
                data['total_observed_slicing_wall_seconds'] = data['slicing_wall_seconds']+sum(step['elapsed_seconds'] for step in chain)
                path.write_text(json.dumps(data, indent=2), encoding='utf-8')
            data['result_file'] = str(path)
            # Keep alternate machine/physical settings visible beside the stock
            # tests. A newer fine-resolution attempt must not hide a stock failure.
            process = {key: data['settings'][key] for key in
                       ('layer_height', 'line_width', 'infill', 'walls', 'solid_layers', 'intent', 'smoothing')}
            machine_digest = hashlib.sha256(json.dumps(data['machine_profile'], sort_keys=True).encode()).hexdigest()
            key = (name, machine_digest, json.dumps(process, sort_keys=True))
            data['configuration'] = {'machine': data['machine_profile']['name'], 'machine_sha256': machine_digest, **process}
            diagnostic = path.with_name('diagnostics.json')
            if diagnostic.is_file():
                data['diagnostics'] = str(diagnostic)
                data['cross_sections'] = str(path.with_name('cross-sections.png'))
            attempts.append(data)
            # A batch may start its second case much later than the folder's
            # timestamp. Use the case's actual run identifier for recency.
            if key not in latest or Path(data['run_directory']).name > Path(latest[key]['run_directory']).name:
                latest[key] = data
    results = list(latest.values())
    target = base/'summary'
    target.mkdir(parents=True, exist_ok=True)
    (target/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (target/'all_attempts.json').write_text(json.dumps(attempts, indent=2), encoding='utf-8')
    lines = ['# Composite model validation', '',
             f"[Model catalogue](<{(base/'models.png').as_posix()}>) · [Investigation findings and remaining defects](<{(base/'diagnosis.md').as_posix()}>)", '',
             'Each model joins curved and rectangular geometry in one watertight solid. The table retains the latest attempt for each model and machine/process configuration; all earlier attempts remain in all_attempts.json. Stock tests use 0.25 mm layers, 0.45 mm line width and 100% infill. Alternate settings are listed explicitly. Each completed native printer file is loaded back into the independent simulator. The source model supplies the comparison reference only.', '',
             'Volumetric IoU uses SciPy Jaccard on common occupancy grids at each recorded pitch. Surface distance uses SciPy Hausdorff on boundary voxel coordinates. Metrics measure this geometric bead reconstruction, including any gaps and overlapping bead envelopes. Thermal flow and sag are outside that reconstruction.', '',
             '| Model | Layer / line (mm) | Machine | Planner / support result | IoU | Coverage | Material outside reference | Surface Hausdorff |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for data in results:
        metrics = data.get('simulation', {})
        partial = metrics.get('partial', False)
        status = data['status']+(' / partial print' if partial else '')
        values = [f"{100*metrics[key]:.2f}%" if key in metrics else '—' for key in ('similarity', 'coverage', 'excess')]
        distance = f"{metrics['surface_hausdorff_mm']:.3f} mm" if 'surface_hausdorff_mm' in metrics else '—'
        config = data['configuration']
        lines.append(f"| {data['model']} | {config['layer_height']:g} / {config['line_width']:g} | {config['machine']} | {status} | {' | '.join(values)} | {distance} |")
    lines.extend(['', 'Scores for partial programs describe only the accepted prefix and are excluded from complete-print quality claims.', '',
                  '[SciPy Jaccard metric](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jaccard.html), [SciPy Hausdorff distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.directed_hausdorff.html)', ''])
    for data in results:
        config = data['configuration']
        lines.extend([f"## {data['model']} — {config['layer_height']:g}/{config['line_width']:g} mm", '', data['input']['description'], '',
                      f"Machine: {config['machine']}. Occupancy grid spacing: {data['pitch_mm']:g} mm. Infill: {100*config['infill']:g}%.", '',
                      f"The model has {data['input']['faces']:,} triangles and {data['input']['volume_mm3']:.3f} mm³ of solid volume. The attempt constructed {data['constructed_instructions']:,} instructions. Current-attempt slicing and verification took {data['slicing_wall_seconds']:.1f} seconds.", ''])
        if 'resumption_chain' in data:
            preserved = 'Every retained instruction prefix matched the final program exactly.' if data['all_resume_prefixes_preserved'] else 'At least one retained prefix differs; inspect resumption_chain in results.json.'
            lines.extend([f"The run resumed through {len(data['resumption_chain'])} earlier logs. {preserved} Observed slicing time across all attempts was {data['total_observed_slicing_wall_seconds']:.1f} seconds.", ''])
        for label, key in [('Input STL', None), ('Run log', 'state_log'), ('Printer program', 'printer_program'),
                           ('Reconstructed material', 'reconstruction'), ('Comparison image', 'comparison_image'),
                           ('Motion and log diagnostics', 'diagnostics'), ('Cross sections', 'cross_sections')]:
            path = data['input']['file'] if key is None else data.get(key)
            if path:
                lines.append(f"- [{label}](<{Path(path).as_posix()}>)")
        if 'error' in data:
            lines.extend(['', f"Planning stopped with `{data['error']['code']}`. {data['error']['message']}",
                          f"The final view contains {data['support_proposal_columns']} proposed support locations."])
        if data.get('independent_support_check', {}).get('checked') is False:
            lines.extend(['', 'The exported program failed independent support verification. Treat this as a failed attempt.'])
        for check in data.get('resolution_checks', []):
            metrics = check['metrics']
            distance=f"{metrics['surface_hausdorff_mm']:.3f} mm" if 'surface_hausdorff_mm' in metrics else metrics.get('surface_distance_status','not computed')
            lines.extend(['', f"Resolution check at {check['pitch_mm']:g} mm: IoU {100*metrics['similarity']:.2f}%, coverage {100*metrics['coverage']:.2f}%, Hausdorff {distance}."])
        lines.append('')
    lines.extend(['## Attempt history', '',
                  '| Model | Result file | Status | IoU |', '| --- | --- | --- | --- |'])
    for data in attempts:
        score = data.get('simulation', {}).get('similarity')
        score = '—' if score is None else f'{100*score:.2f}%'
        path = Path(data['result_file'])
        lines.append(f"| {data['model']} | [{path.parent.parent.name}](<{path.as_posix()}>) | {data['status']} | {score} |")
    (target/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('SUMMARY', target/'report.md', flush=True)
    return results


def resimulate(path, pitch, resolution_check=False):
    from sn_slicer.planner import Instruction, Plan
    from sn_slicer.snapshot import StateReader
    path = allowed_path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    document = load_document(data['input']['file'])
    if document.digest != data['source_sha256']:
        raise ValueError('The reference model differs from the recorded input')
    reader = StateReader(data['state_log'])
    try:
        proposal = reader.state('support_proposal')
        if data.get('printer_program'):
            program = load_program(data['printer_program'])
        else:
            program = Plan(reader.state('machine'), reader.state('settings'), document.source, document.digest,
                           [Instruction(**i) for i in reader.instructions()], complete=False)
    finally:
        reader.close()
    if not program.instructions:
        print('No accepted deposition to reconstruct', flush=True)
        return
    # Retain the prior comparison, so a material-model correction is auditable.
    baseline = path.with_name('baseline-result.json')
    if not baseline.exists():
        baseline.write_bytes(path.read_bytes())
        for field, name in [('reconstruction', 'baseline-reconstruction.stl'), ('comparison_image', 'baseline-comparison.png')]:
            if data.get(field) and Path(data[field]).is_file():
                path.with_name(name).write_bytes(Path(data[field]).read_bytes())
    started = time.perf_counter()
    result = simulate_program(program, document.mesh, pitch=pitch)
    name = f'reconstructed-{pitch:g}mm.stl' if resolution_check else ('reconstructed.stl' if program.complete else 'partial-reconstruction.stl')
    target = path.with_name(name)
    result.mesh.export(target)
    metrics = json_value(result.metrics)
    if resolution_check:
        data.setdefault('resolution_checks', []).append({'pitch_mm': pitch, 'metrics': metrics, 'reconstruction': str(target)})
    else:
        data.update(simulation=metrics, reconstruction=str(target), pitch_mm=pitch,
                    simulation_wall_seconds=time.perf_counter()-started,
                    reconstruction_components=len(result.mesh.split()), reconstruction_watertight=result.mesh.is_watertight)
        render(document, result, proposal, Path(data['comparison_image']))
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')
    print('RESIMULATED', data['model'], json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generate-only', action='store_true')
    parser.add_argument('--case', action='append', choices=CASES)
    parser.add_argument('--pitch', type=float, default=.12)
    parser.add_argument('--reuse-models', action='store_true', help='Read the existing manifest without regenerating input files')
    parser.add_argument('--collect', action='store_true', help='Compile the latest attempt for each model and retain the full attempt history')
    parser.add_argument('--resume-from', help='Continue one selected model from its interrupted full-state log')
    parser.add_argument('--resimulate', help='Re-run a recorded result using its saved instructions')
    parser.add_argument('--resolution-check', action='store_true', help='Keep a second reconstruction pitch alongside the main result')
    parser.add_argument('--settings', help='Settings JSON for a calibrated alternative test profile')
    parser.add_argument('--machine', help='Machine JSON for a separately reported machine configuration')
    parser.add_argument('--render-models', action='store_true', help='Render the input model catalogue without slicing')
    args = parser.parse_args()
    if args.resume_from and len(args.case or []) != 1:
        parser.error('--resume-from requires exactly one --case')
    root = Path(__file__).resolve().parents[2]
    if args.resimulate:
        resimulate(args.resimulate, args.pitch, args.resolution_check)
        return
    if args.collect:
        collect(root)
        return
    manifest = (json.loads((root/'examples/hybrid_validation/manifest.json').read_text(encoding='utf-8'))
                if args.reuse_models else generate(root, args.case))
    print('MODELS', json.dumps(manifest), flush=True)
    if args.render_models:
        render_catalog(root, manifest)
        return
    if args.generate_only:
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:6]
    output = root/'artifacts/hybrid_validation'/stamp
    output.mkdir(parents=True, exist_ok=True)
    settings = Settings(layer_height=.25, line_width=.45, walls=2, infill=1., solid_layers=3,
                        segment_length=1., chord_tolerance=.03, visual_enabled=False, record_replay=False,
                        state_solver_iterations=False, log_steps=False,
                        run_directory=str(root/'runs/hybrid_validation'), output_directory=str(root/'sliced_models/hybrid_validation'))
    if args.settings:
        alternate = Settings.model_validate_json(allowed_path(args.settings).read_text(encoding='utf-8'))
        settings = alternate.model_copy(update={'run_directory': settings.run_directory, 'output_directory': settings.output_directory,
                                                'visual_enabled': False, 'record_replay': False, 'log_steps': False})
    machine = load_machine(allowed_path(args.machine)) if args.machine else default_machine()
    results = []
    for name in args.case or CASES:
        print('START', name, 'OUTPUT', output, flush=True)
        data = run_case(root, output, name, manifest[name], args.pitch, settings, args.resume_from, machine)
        results.append(data)
        (output/'results.json').write_text(json.dumps(json_value(results), indent=2), encoding='utf-8')
        print('RESULT', name, data['status'], data.get('simulation', {}), data.get('error', {}).get('code'), flush=True)
    print('RESULTS', output/'results.json', flush=True)


if __name__ == '__main__':
    main()
