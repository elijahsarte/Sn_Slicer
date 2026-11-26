"""Isolated pytest runner and deterministic Python function profiler for Test Lab."""
from __future__ import annotations
import argparse
import ast
from functools import lru_cache
import cProfile
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import pstats
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'kinematics generic_ik wrist parallel_ik math3d': 'Kinematics / transforms',
    'collision material_collision normal_clearance proximity': 'Collision / proximity',
    'support': 'Bead / material support',
    'geometry native_formats cad boundary_weld solid_boolean hollow hollow_solid': 'Mesh / section geometry',
    'contours circle_path path_roundoff conventional gap_fill layer_schedule homogeneity height_profile': 'Contours / planar paths',
    'field field_charts field_normals normal_conditioning field_operators field_spacing field_substrate notebook_field notebook_math deformation': 'Rotary fields / linear algebra',
    'meshing meshing_worker': 'Tetrahedral meshing',
    'planner local_motion routing deposition_routes path_arrival isolated_motion terminal_recovery speculative_cycle': 'Motion planning / recovery',
    'chunks attachment_partition subdomain_split core_staging preparation prepared_cache': 'Decomposition / preparation',
    'quality': 'Golden objective / quality',
    'instruction_blocks instruction_shortcuts shortcut_discovery affine_shortcut translation_symmetry': 'Instruction reuse / shortcuts',
    'simulation simulation_process machine_verification': 'Simulation / verification',
    'audit log_codec snapshot export recovery': 'Logging / export / checkpoints',
}
MODULE_GROUP = {m: group for modules, group in GROUPS.items() for m in modules.split()}

def group_for(module, operation=''):
    # General vector/matrix helpers support multiple skills; classify explicit
    # path resampling separately from machine transformations.
    if module == 'math3d' and operation.startswith(('resample', '_resample_scalar')):
        return 'Contours / planar paths'
    return MODULE_GROUP.get(module, 'Other slicer code')

@lru_cache(maxsize=128)
def _qualified_names(filename):
    names={}
    try: tree=ast.parse(Path(filename).read_text(encoding='utf-8-sig'))
    except (OSError,UnicodeError,SyntaxError): return names
    class Visitor(ast.NodeVisitor):
        def __init__(self): self.stack=[]
        def visit_ClassDef(self,node):
            self.stack.append(node.name);self.generic_visit(node);self.stack.pop()
        def visit_FunctionDef(self,node):
            name='.'.join(self.stack+[node.name]);line=min([node.lineno]+[d.lineno for d in node.decorator_list]);names[(line,node.name)]=name;names[(node.lineno,node.name)]=name
            self.stack.append(node.name);self.generic_visit(node);self.stack.pop()
        visit_AsyncFunctionDef=visit_FunctionDef
        def _expression(self,node,label):
            names[(node.lineno,label)] = '.'.join(self.stack+[label+':'+str(node.lineno)])
            self.generic_visit(node)
        def visit_Lambda(self,node): self._expression(node,'<lambda>')
        def visit_GeneratorExp(self,node): self._expression(node,'<genexpr>')
        def visit_ListComp(self,node): self._expression(node,'<listcomp>')
        def visit_SetComp(self,node): self._expression(node,'<setcomp>')
        def visit_DictComp(self,node): self._expression(node,'<dictcomp>')
    Visitor().visit(tree);return names

def profile_rows(prof):
    """Python-level counts and self/cumulative seconds; self is additive."""
    rows = []
    for (filename, line, name), (primitive, calls, own, cumulative, _) in pstats.Stats(prof).stats.items():
        path = Path(filename)
        if path.parent.name != 'sn_slicer' or path.stem in {'testsuite_worker', 'testsuite_gui'}:
            continue
        module = path.stem
        qualified=_qualified_names(filename).get((line,name)) or (name+':'+str(line))
        rows.append(dict(operation=f'{module}.{qualified}', line=line, module=module, group=group_for(module,qualified),
                         calls=calls, primitive=primitive, self_s=own, cumulative_s=cumulative))
    return sorted(rows, key=lambda x: x['self_s'], reverse=True)

def source_fingerprint():
    h = hashlib.sha256()
    for base in ('sn_slicer', 'tests'):
        for p in sorted((ROOT / base).rglob('*.py')):
            if 'Old' in p.parts or '__pycache__' in p.parts: continue
            h.update(p.relative_to(ROOT).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]

class Writer:
    def __init__(self, path): self.f = open(path, 'w', encoding='utf-8', buffering=1)
    def emit(self, event, **data):
        self.f.write(json.dumps(dict(event=event, **data), ensure_ascii=True) + '\n'); self.f.flush()
    def close(self): self.f.close()

def selection_targets(selected, root=ROOT):
    """All tests is a directory target; only explicit node IDs need file validation."""
    if selected is None:
        return ['tests'], None
    if not isinstance(selected, list) or not all(isinstance(n, str) for n in selected):
        raise ValueError('Selection must be a JSON list of test IDs')
    normalized = set()
    for node in selected:
        filename, sep, suffix = node.partition('::')
        filename = filename.replace('\\', '/')
        path = PurePosixPath(filename)
        if (path.is_absolute() or not path.parts or path.parts[0] != 'tests'
                or '..' in path.parts or path.suffix != '.py'
                or not (root / filename).resolve().is_relative_to((root/'tests').resolve())
                or not (root / filename).is_file()):
            raise ValueError(f'Selected test must be a Python file under tests/: {node}')
        normalized.add(path.as_posix() + sep + suffix)
    return sorted({n.split('::', 1)[0] for n in normalized}), normalized


def run_pytest(args, writer):
    import pytest
    targets, selected = selection_targets(json.loads(Path(args.selection).read_text(encoding='utf-8')) if args.selection else None)
    class Plugin:
        def __init__(self): self.data = {}; self.collected = 0
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, session, config, items):
            if selected is not None:
                removed = [i for i in items if i.nodeid not in selected]
                items[:] = [i for i in items if i.nodeid in selected]
                config.hook.pytest_deselected(items=removed)
            self.collected = len(items)
        def pytest_collection_finish(self, session):
            writer.emit('collection', nodes=[i.nodeid for i in session.items]);
        def pytest_collectreport(self, report):
            if report.failed: writer.emit('collection_error', node=report.nodeid, detail=str(report.longrepr))
            elif report.skipped: writer.emit('collection_skip', node=report.nodeid, detail=str(report.longrepr))
        def pytest_runtest_logstart(self, nodeid, location):
            self.data[nodeid] = {'stages': {}, 'operations': [], 'detail': [], 'profiled': False}
            writer.emit('start_test', node=nodeid)
        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_call(self, item):
            if not args.profile or item.get_closest_marker('no_profile'):
                if args.profile: self.data[item.nodeid]['profile_note'] = 'Test owns its own profiler; executed without the outer profiler.'
                yield; return
            self.data[item.nodeid]['profiled'] = True
            prof = cProfile.Profile(); prof.enable()
            try: yield
            finally:
                prof.disable(); self.data[item.nodeid]['operations'] = profile_rows(prof)
        def pytest_runtest_logreport(self, report):
            row = self.data.setdefault(report.nodeid, {'stages':{}, 'operations':[], 'detail':[]})
            outcome = report.outcome
            if hasattr(report, 'wasxfail'): outcome = 'xfailed' if report.skipped else 'xpassed'
            row['stages'][report.when] = {'status':outcome, 'seconds':report.duration}
            if report.failed or report.skipped: row['detail'].append(str(report.longrepr))
        def pytest_runtest_logfinish(self, nodeid, location):
            row = self.data.pop(nodeid); stages = row['stages']; statuses = [v['status'] for v in stages.values()]
            status = next((s for s in ('failed','xpassed','xfailed','skipped') if s in statuses), 'passed' if 'passed' in statuses else 'unknown')
            writer.emit('test', node=nodeid, status=status, seconds=sum(v['seconds'] for v in stages.values()),
                        call_s=stages.get('call',{}).get('seconds',0), **row)
    if not targets:
        writer.emit('collection', nodes=[])
        return 5
    if not (ROOT/'tests').is_dir():
        raise FileNotFoundError(f'Test directory missing: {ROOT / "tests"}')
    cmd = [*targets, '-q', '--continue-on-collection-errors', '-p', 'no:cacheprovider']
    if args.mode == 'collect': cmd += ['--collect-only']
    return int(pytest.main(cmd, plugins=[Plugin()]))

def run_model(args, writer):
    from sn_slicer.__main__ import main
    # Force serial top-level preparation: this profiler observes only this thread.
    output = Path(args.events).with_suffix('.snjob')
    cmd = [args.model, '--headless', '--fresh', '--no-parallel', '--output', str(output)]
    from sn_slicer.config import Settings, default_machine, load_machine
    from sn_slicer.geometry import allowed_path
    for path in (args.model,args.machine,args.settings):
        if path: allowed_path(path)
    from sn_slicer.preferences import load_user_settings
    from sn_slicer.machine_profile import load_active_machine
    settings = Settings.model_validate_json(Path(args.settings).read_text(encoding='utf-8')) if args.settings else load_user_settings()
    machine = load_machine(args.machine) if args.machine else (load_active_machine() or default_machine())
    work = output.parent / (output.stem + '_data'); work.mkdir(exist_ok=True)
    input_settings=settings.model_dump(exclude={'run_directory','output_directory'},mode='json')
    settings = settings.model_copy(update={'run_directory': str(work/'runs'), 'output_directory': str(work/'output')})
    settings_path=work/'settings.json'; settings_path.write_text(settings.model_dump_json(indent=2),encoding='utf-8')
    machine_path=work/'machine.json'; machine_path.write_text(machine.model_dump_json(indent=2),encoding='utf-8')
    cmd += ['--machine',str(machine_path),'--settings',str(settings_path)]
    with open(args.model,'rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    fingerprint=hashlib.sha256(json.dumps([digest,input_settings,machine.model_dump(mode='json')],sort_keys=True).encode()).hexdigest()
    writer.emit('model_inputs', settings=str(settings_path), machine=str(machine_path), model_sha256=digest,input_fingerprint=fingerprint)
    prof = cProfile.Profile(); start = time.perf_counter(); status='passed'; detail=[]; rc=0
    try:
        rc = prof.runcall(main, cmd) or 0
        if rc: status='failed'
    except SystemExit as exc:
        rc = exc.code or 0; status = 'failed' if rc else 'passed'
    except BaseException:
        import traceback
        status='failed'; rc=1; detail=[traceback.format_exc()]
    finally:
        writer.emit('test', node=str(Path(args.model)), status=status, seconds=time.perf_counter()-start,
                    call_s=time.perf_counter()-start, stages={}, detail=detail, operations=profile_rows(prof))
    return int(rc) if isinstance(rc,int) else 1

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('mode', choices=['collect','run','model']); p.add_argument('--events',required=True)
    p.add_argument('--selection'); p.add_argument('--profile',action='store_true'); p.add_argument('--model'); p.add_argument('--machine'); p.add_argument('--settings')
    args=p.parse_args(argv); os.chdir(ROOT); w=Writer(args.events)
    w.emit('meta', mode=args.mode, profile=args.profile or args.mode=='model', timestamp=time.strftime('%Y-%m-%d %H:%M:%S'),
           python=sys.version.split()[0], platform=platform.platform(), root=str(ROOT), profile_scope='test call phase / current Python thread', group_schema=2, source=source_fingerprint(), model=args.model, machine=args.machine, settings=args.settings)
    if args.mode != 'model':
        import importlib.util
        required=('pytest','pytestqt','manifold3d','rtree','tetgen','meshio','PySide6','pyvista','pyvistaqt')
        missing=[n for n in required if importlib.util.find_spec(n) is None]
        if missing: w.emit('dependency_warning', missing=missing, detail='Use the slicer Python environment with runtime and test dependencies installed.')
    start=time.perf_counter(); code=1
    try: code=run_model(args,w) if args.mode=='model' else run_pytest(args,w)
    except BaseException:
        import traceback
        w.emit('worker_error',detail=traceback.format_exc()); raise
    finally:
        w.emit('finish',code=code,wall_s=time.perf_counter()-start); w.close()
    return code

if __name__=='__main__': raise SystemExit(main())
