"""Inspect accepted motion, full-state evaluations and reconstructed sections."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sn_slicer.audit import json_value
from sn_slicer.config import Machine, Settings
from sn_slicer.export import load_program
from sn_slicer.geometry import allowed_path, load_document, polygons, section
from sn_slicer.planner import Instruction, Plan
from sn_slicer.simulation import _execute
from sn_slicer.snapshot import StateReader


def inspect(path):
    path = allowed_path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    document = load_document(data['input']['file'])
    reader = StateReader(data['state_log'])
    try:
        machine, settings = Machine.model_validate(reader.state('machine')), Settings.model_validate(reader.state('settings'))
        program = load_program(data['printer_program']) if data.get('printer_program') else Plan(
            machine.model_dump(), settings.model_dump(), document.source, document.digest,
            [Instruction(**item) for item in reader.instructions()], complete=False)
        diagnosis = {
            'state_log': data['state_log'], 'program_complete': program.complete,
            'error': data.get('error'), 'pending_segment': reader.state('pending_segment'),
            'fallback_events': dict(reader.db.execute("SELECT message,count(*) FROM events WHERE stage='fallback' GROUP BY message")),
            'rotary_alignment_events': reader.db.execute("SELECT count(*) FROM events WHERE stage='rotary_alignment'").fetchone()[0],
        }
        chunks = reader.state('chunks', [])
        diagnosis['chunks'] = [{'id': c['id'], 'parent': c['parent'], 'frame': c['frame'],
                                'local_bounds': np.asarray(c['vertices']).min(axis=0).tolist()+np.asarray(c['vertices']).max(axis=0).tolist()}
                               for c in chunks]
        if data.get('error'):
            rows = reader.db.execute("SELECT sequence FROM events WHERE stage='failure' ORDER BY sequence DESC LIMIT 1").fetchall()
            if rows:
                event = reader.event(rows[0][0])
                diagnosis['failure_evaluation'] = {key: event.get(key) for key in ('sequence', 'context', 'message', 'data')}
    finally:
        reader.close()
    if not program.instructions:
        target = path.with_name('diagnostics.json')
        target.write_text(json.dumps(json_value(diagnosis), indent=2), encoding='utf-8')
        print(target, flush=True)
        return
    joints, _, beads, _, _ = _execute(machine, settings, program.instructions, data['pitch_mm'], lambda: None, lambda *_: None)
    moves = np.abs(np.diff(joints, axis=0))
    depositing = np.array([i.kind == 'extrude' for i in program.instructions])
    diagnosis['axes_during_deposition'] = {
        axis.name: {'moving_commands': int(np.count_nonzero(moves[depositing, i] > 1e-5)),
                    'min': float(joints[1:][depositing, i].min()), 'max': float(joints[1:][depositing, i].max())}
        for i, axis in enumerate(machine.axes)}
    diagnosis['deposition_modes'] = dict(Counter(i.mode for i in program.instructions if i.kind == 'extrude'))
    heights = np.array([2*b.radii[2] for b in beads if b.flat_sided])
    diagnosis['bead_height_quantiles_mm'] = dict(zip(('min', 'p1', 'p5', 'median', 'p95', 'max'),
                                                    np.quantile(heights, [0, .01, .05, .5, .95, 1]))) if len(heights) else {}
    diagnosis['beads_below_ten_percent_nominal_height'] = int(np.count_nonzero(heights < settings.layer_height*.1))
    diagnosis['bead_count'] = len(beads)
    if data.get('reconstruction'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        printed = trimesh.load_mesh(allowed_path(data['reconstruction']), process=True)
        low, high = document.mesh.bounds[:, 2]
        heights = list(low+(high-low)*np.array([.25, .5, .75]))
        witness = data.get('simulation', {}).get('surface_distance_witness_mm', {}).get('print')
        if witness and low < witness[2] < high:
            heights.append(witness[2]+data['pitch_mm']*.13)
        figure, axes = plt.subplots(1, len(heights), figsize=(4*len(heights), 4), constrained_layout=True)
        comparisons = []
        for axis, z in zip(np.atleast_1d(axes), heights):
            expected, deposited = section(document.mesh, z), section(printed, z)
            missing, extra = expected.difference(deposited), deposited.difference(expected)
            comparisons.append({'z_mm': z, 'reference_area_mm2': expected.area, 'printed_area_mm2': deposited.area,
                                'missing_area_mm2': missing.area, 'excess_area_mm2': extra.area})
            for geometry, color in ((expected, '#243447'), (deposited, '#d47812')):
                for poly in polygons(geometry):
                    for ring in (poly.exterior, *poly.interiors):
                        axis.plot(*np.asarray(ring.coords).T, color=color, linewidth=.8)
            axis.set_aspect('equal'); axis.set_title(f'z = {z:.3f} mm'); axis.set_xlabel('x (mm)'); axis.set_ylabel('y (mm)')
        figure.suptitle('Reference boundaries (blue/black) and reconstructed material (orange)')
        target = path.with_name('cross-sections.png')
        figure.savefig(target, dpi=150); plt.close(figure)
        diagnosis['cross_sections'] = comparisons
        diagnosis['cross_section_image'] = str(target)
    target = path.with_name('diagnostics.json')
    target.write_text(json.dumps(json_value(diagnosis), indent=2), encoding='utf-8')
    print(target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+')
    for result in parser.parse_args().results:
        inspect(result)
