from __future__ import annotations

from .performance import timed

import io
import json
import zipfile
from pathlib import Path
from contextlib import suppress
from operator import attrgetter
from math import isfinite
import hashlib

import numpy as np
import trimesh

from .audit import PlanningError
from .config import Machine, Settings, settings_from_saved
from .geometry import allowed_path, geometry_mesh


LEGACY_JOB_COLUMNS = ("kind", "joints", "point", "normal", "seconds", "extrusion", "chunk", "layer", "mode", "role")
JOB_COLUMNS = (*LEGACY_JOB_COLUMNS,"bead_height")
JOB_SYMBOL_COLUMNS = (0, 6, 8, 9)
_JOB_ROW = attrgetter(*JOB_COLUMNS)


def job_dict(plan):
    """Column-coded printer instructions; exact numbers, no file compression."""
    symbols, indices, records = [], {}, []
    for instruction in plan.instructions:
        row = list(_JOB_ROW(instruction))
        for column in JOB_SYMBOL_COLUMNS:
            value = row[column]
            index = indices.get(value)
            if index is None:
                index = len(symbols)
                indices[value] = index
                symbols.append(value)
            row[column] = index
        records.append(row)
    return {"schema": 3, "format": "sn-slicer-job", "machine": plan.machine, "settings": plan.settings,
            "source": plan.source, "source_sha256": plan.source_sha256, "complete": plan.complete,
            "preview": plan.preview, "stats": plan.stats, "instruction_columns": JOB_COLUMNS,
            "symbol_columns": JOB_SYMBOL_COLUMNS, "symbols": symbols, "instructions": records}


def load_program(path):
    return decode_program(json.loads(allowed_path(path).read_text(encoding="utf8")))


def decode_program(data):
    from .planner import Instruction, Plan
    if data.get("format") == "sn-slicer-job":
        columns=tuple(data["instruction_columns"])
        if ((data.get('schema'),columns) not in ((2,LEGACY_JOB_COLUMNS),(3,JOB_COLUMNS))
                or tuple(data["symbol_columns"]) != JOB_SYMBOL_COLUMNS):
            raise ValueError("Unknown printer instruction schema")
        instructions = []
        for values in data["instructions"]:
            if len(values) != len(columns): raise ValueError("Invalid instruction length")
            values = list(values)
            for column in JOB_SYMBOL_COLUMNS:
                index = values[column]
                if not isinstance(index, int) or not 0 <= index < len(data["symbols"]): raise ValueError("Invalid instruction symbol")
                values[column] = data["symbols"][index]
            instructions.append(Instruction(**dict(zip(columns, values))))
    else:
        instructions = [Instruction(**row) for row in data["instructions"]]
    return Plan(data["machine"], data["settings"], data["source"], data["source_sha256"], instructions,
                complete=data["complete"], stats=data.get("stats", {}), preview=data.get("preview", False))


@timed('export.program')
def export_program(plan, path):
    path = allowed_path(path)
    if plan.preview or plan.stats.get("testing_only"):
        raise PlanningError("CHUNK_TEST_EXPORT", "Isolated chunk tests assume prerequisite solids; export a replay or log instead of a printer program")
    if not plan.complete:
        raise PlanningError("INCOMPLETE_EXPORT", "Only complete plans may be exported as printer programs")
    if plan.stats.get('deposition_support', {}).get('checked') is not True:
        raise PlanningError('SUPPORT_VERIFICATION_REQUIRED', 'Verify deposition support before exporting this program. Use Simulation → Verify saved program support for an older file.')
    if not plan.instructions:
        raise PlanningError("EMPTY_EXPORT", "Plan has no instructions")
    machine = Machine.model_validate(plan.machine)
    minimum, maximum = np.asarray([a.minimum for a in machine.axes]), np.asarray([a.maximum for a in machine.axes])
    for start in range(0, len(plan.instructions), 8192):
        batch = plan.instructions[start:start+8192]
        try:
            joints = np.asarray([i.joints for i in batch], dtype=float)
            values = np.asarray([[*i.point, *i.normal, i.seconds, i.extrusion] for i in batch], dtype=float)
        except (TypeError, ValueError) as exc:
            raise PlanningError('INVALID_INSTRUCTION', 'Program contains an invalid motion') from exc
        if (joints.shape != (len(batch), len(machine.axes)) or values.shape != (len(batch), 8)
                or not np.isfinite(joints).all() or not np.isfinite(values).all() or np.any(values[:, 6] <= 0)):
            raise PlanningError('INVALID_INSTRUCTION', 'Program contains an invalid motion')
        if np.any(joints < minimum-1e-6) or np.any(joints > maximum+1e-6):
            raise PlanningError('INVALID_INSTRUCTION', 'Program exceeds a joint limit')
        for instruction in batch:
            height=instruction.bead_height
            if height is not None and (not (isfinite(height) if type(height) in (float,int) else np.isfinite(height)) or height<=0):
                raise PlanningError('INVALID_INSTRUCTION','Program contains an invalid physical bead height')
    if path.suffix.lower() in (".gcode", ".nc"):
        if any(not a.letter for a in machine.axes):
            raise PlanningError("AXIS_MAPPING_REQUIRED", "Every joint needs a unique G-code letter; use .snjob for an unlimited named-axis program")
        text = gcode(plan, machine)
    else:
        text = json.dumps(job_dict(plan), separators=(",", ":"), allow_nan=False)
    temporary = path.with_name(path.name+".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError:
        with suppress(OSError):
            temporary.unlink()
        raise
    return path


@timed('export.gcode')
def export_gcode_sidecar(plan, proprietary_path):
    """Export the same verified plan to G-code without changing the native job.

    No controller-agnostic mapping exists for unlabeled or unsupported custom
    axes. In that case record the reason rather than emitting unsafe motions.
    """
    machine=Machine.model_validate(plan.machine)
    if any(not axis.letter for axis in machine.axes):
        return {'status':'requires_axis_mapping',
                'missing':[axis.name for axis in machine.axes if not axis.letter]}
    target=allowed_path(proprietary_path).with_suffix('.gcode')
    if target==allowed_path(proprietary_path):
        return {'status':'already_gcode','path':str(target)}
    export_program(plan,target)
    return {'status':'written','path':str(target),
            'controller_requirement':'G93 inverse-time feed and every configured mapped axis'}


def _timed_instructions(instructions, machine, settings):
    """Apply optional volumetric melt-rate clamping and minimum layer time."""
    max_flow = float(getattr(settings, "max_volumetric_flow_mm3_s", 0.0) or 0.0)
    min_layer_time = float(getattr(settings, "min_layer_time_s", 0.0) or 0.0)
    if max_flow <= 0.0 and min_layer_time <= 0.0:
        return [float(inst.seconds) for inst in instructions]
    filament_area = np.pi * (float(machine.filament_diameter) * 0.5) ** 2
    durations = []
    for inst in instructions:
        sec = float(inst.seconds)
        if max_flow > 0.0 and inst.extrusion > 0.0:
            vol = float(inst.extrusion) * filament_area
            sec = max(sec, vol / max_flow)
        durations.append(sec)
    if min_layer_time > 0.0 and instructions:
        start = 0
        while start < len(instructions):
            key = (instructions[start].chunk, instructions[start].layer)
            end = start + 1
            while end < len(instructions) and (instructions[end].chunk, instructions[end].layer) == key:
                end += 1
            total = sum(durations[start:end])
            if 0.0 < total < min_layer_time:
                factor = min_layer_time / total
                for i in range(start, end):
                    durations[i] *= factor
            start = end
    return durations


def gcode(plan, machine):
    # OUTPUT CONVENTION ADAPTED from main.ipynb cell 18, lines 8-73:
    # absolute joint coordinates, relative E and G93 inverse-time F. Unlike the
    # hardcoded polar C/X/Z/B conversion (lines 34-52), axes here come from IK.
    lines = ["; Sn Slicer 0.3 - joint-coordinate program", "; Output convention: main.ipynb, cell 18, lines 8-73 (adapted)", "; Controller must support every mapped joint and G93 inverse-time motion.", "; Initial joint state must match the machine profile:", "; "+" ".join(f"{a.name}={a.home:g}" for a in machine.axes), "; Collision checks are sampled; profile calibration is required."]
    if machine.start_gcode.strip():
        lines.extend(machine.start_gcode.splitlines())
    lines.extend(["G21", "G90", "M83", "G93"])
    previous_context = None
    letters = tuple(a.letter for a in machine.axes)
    motion_template = "G1 "+" ".join(letter+"{:.6f}" for letter in letters)+" E{:.6f} F{:.6f}"
    durations = _timed_instructions(plan.instructions, machine, plan.settings)
    for instruction, seconds in zip(plan.instructions, durations):
        context = (instruction.chunk, instruction.layer, instruction.mode, instruction.kind)
        if context != previous_context:
            lines.append(f"; {instruction.chunk} layer={instruction.layer} mode={instruction.mode} operation={instruction.kind}")
            previous_context = context
        # ADAPTED inverse-time formula from main.ipynb cell 17, lines 118-123.
        # G1 also for travel: some controllers ignore G93 on G0.
        if len(instruction.joints) == len(letters):
            lines.append(motion_template.format(*instruction.joints, instruction.extrusion, 60/seconds))
        else:
            # Preserve the direct helper's historical zip behavior. Export
            # rejects malformed joint counts before reaching this function.
            axes = " ".join(f"{letter}{v:.6f}" for letter,v in zip(letters,instruction.joints))
            lines.append(f"G1 {axes} E{instruction.extrusion:.6f} F{60/seconds:.6f}")
    lines.extend(["G94", "; END complete plan"])
    if machine.end_gcode.strip():
        lines.extend(machine.end_gcode.splitlines())
    return "\n".join(lines)+"\n"


def save_replay(path, document, machine, settings, events_path, plan=None, state_path=None):
    path = allowed_path(path)
    memory = io.BytesIO()
    np.savez_compressed(memory, vertices=document.mesh.vertices, faces=document.mesh.faces)
    metadata = {"schema": 1, "machine": machine.model_dump(), "settings": settings.model_dump(), "source": document.source, "source_sha256": document.digest, "complete": bool(plan and plan.complete)}
    native=document.mesh.metadata.get('native_section')
    native_file=None
    if native is not None:
        candidate=allowed_path(native['path'])
        if candidate.is_file():
            with candidate.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
        else:
            digest=None
        if digest==document.digest:
            metadata['native_section']={key:value for key,value in native.items() if key!='path'}
            metadata['native_suffix']=candidate.suffix.lower()
            native_file=candidate
    temporary = path.with_name(path.name+".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(metadata, allow_nan=False))
        # The NPZ is already losslessly deflated; do not deflate it again.
        archive.writestr("model.npz", memory.getvalue(), compress_type=zipfile.ZIP_STORED)
        if native_file is not None:
            # A replay owns the original native geometry, not only a mesh
            # approximation. This preserves analytic surfaces when reopened.
            archive.write(native_file,'model.native')
        custom = [component for component in machine.components if component.collision and component.geometry.kind == "mesh"]
        saved_meshes = {}
        if state_path is not None and state_path.exists():
            from .snapshot import StateReader
            reader = StateReader(state_path)
            try:
                if custom:
                    saved_meshes = reader.state("component_meshes", {})
                with archive.open("events.jsonl", "w") as stream:
                    from .audit import json_value
                    for event in reader.replay_events(log_math=settings.log_math,
                                                      instruction_math=settings.instruction_math):
                        stream.write((json.dumps(json_value(event), separators=(",", ":"))+"\n").encode())
            finally: reader.close()
        else:
            archive.write(events_path, "events.jsonl")
        if custom:
            arrays = {}
            for component in custom:
                mesh = saved_meshes.get(component.name)
                if mesh is None:
                    original = geometry_mesh(component.geometry)
                    mesh = {"vertices": original.vertices, "faces": original.faces}
                for key, value in mesh.items():
                    arrays[f"{component.name}/{key}"] = value
            with archive.open("components.npz", "w") as stream:
                # NumPy's inner archive needs seekable output. Compress once
                # in the outer replay archive.
                model = io.BytesIO()
                np.savez(model, **arrays)
                stream.write(model.getbuffer())
        if plan:
            archive.writestr("plan.json", json.dumps(job_dict(plan), separators=(",", ":"), allow_nan=False))
    temporary.replace(path)
    return path


def _checked_mesh(vertices, faces):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Invalid replay vertices")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Invalid replay faces")
    return {"vertices": vertices, "faces": faces}


def _checked_npz(archive, name):
    data = io.BytesIO(archive.read(name))
    with zipfile.ZipFile(data) as numpy_archive:
        if sum(i.file_size for i in numpy_archive.infolist()) > 256*1024**2:
            raise ValueError("Replay geometry exceeds the 256 MiB expanded-array limit")
    data.seek(0)
    return np.load(data, allow_pickle=False)


# A recovery cursor streams only the records required to restore an accepted
# source boundary. Its input limit is separate from the ordinary viewer, which
# may retain every event. Keep all non-event members and individual records
# bounded independently (including native model/array validation below).
RECOVERY_REPLAY_STAGES = frozenset({"run", "machine", "instruction", "instruction_cycle",
    "resume_checkpoint", "resume_edge_checkpoint", "resume_path_state", "shortcut_adoption",
    "schedule_batch", "chunk_test", "failure", "complete"})
RECOVERY_EVENT_BYTES = 2 * 1024**3
REPLAY_OTHER_BYTES = 512 * 1024**2
REPLAY_LINE_BYTES = 64 * 1024**2


def load_replay(path, event_sink=None, include_program=False, *, recovery_only=False):
    # No pickle, code execution, or archive extraction. Apply decompressed limits.
    with zipfile.ZipFile(allowed_path(path)) as archive:
        members = {i.filename: i for i in archive.infolist()}
        if len(members) != len(archive.infolist()):
            raise ValueError("Replay contains duplicate archive entries")
        if recovery_only:
            if event_sink is None:
                raise ValueError("Recovery replay loading requires a streaming event sink")
            if (sum(i.file_size for name, i in members.items() if name != "events.jsonl") > REPLAY_OTHER_BYTES
                    or ("events.jsonl" in members and members["events.jsonl"].file_size > RECOVERY_EVENT_BYTES)):
                raise ValueError("Recovery replay exceeds its bounded uncompressed member limits")
        elif sum(i.file_size for i in members.values()) > REPLAY_OTHER_BYTES:
            raise ValueError("Replay exceeds the 512 MiB uncompressed limit")
        if not {"manifest.json", "model.npz", "events.jsonl"}.issubset(members):
            raise ValueError("Replay is missing required data")
        metadata = json.loads(archive.read("manifest.json"))
        if 'model.native' in members:
            # No implicit execution.  The native source is only opened by
            # OpenCascade if the user starts a new geometry-slicing job.
            import hashlib
            import tempfile
            suffix=metadata.get('native_suffix','')
            if suffix not in ('.step','.stp','.iges','.igs','.brep'):
                raise ValueError('Invalid native CAD source suffix')
            contents=archive.read('model.native')
            if hashlib.sha256(contents).hexdigest()!=metadata.get('source_sha256'):
                raise ValueError('Replay native source hash mismatch')
            cache=Path(tempfile.gettempdir())/'sn-slicer-native-models'
            cache.mkdir(parents=True,exist_ok=True)
            filename=cache/(metadata['source_sha256']+suffix)
            if not filename.is_file() or hashlib.sha256(filename.read_bytes()).hexdigest()!=metadata['source_sha256']:
                temporary=filename.with_suffix(filename.suffix+'.tmp')
                temporary.write_bytes(contents)
                temporary.replace(filename)
            metadata['native_source']=str(filename)
        if metadata.get("schema") != 1:
            raise ValueError("Unsupported replay schema")
        machine = Machine.model_validate(metadata["machine"])
        settings = settings_from_saved(metadata["settings"])
        if include_program and "plan.json" in members:
            metadata["program"] = decode_program(json.loads(archive.read("plan.json")))
        with _checked_npz(archive, "model.npz") as data:
            mesh = trimesh.Trimesh(**_checked_mesh(data["vertices"], data["faces"]), process=False)
        if metadata.get('native_source') and metadata.get('native_section'):
            mesh.metadata['native_section']={**metadata['native_section'],
                                             'path':metadata['native_source']}
        if "components.npz" in members:
            with _checked_npz(archive, "components.npz") as data:
                metadata["component_meshes"] = {c.name: _checked_mesh(data[f"{c.name}/vertices"], data[f"{c.name}/faces"])
                                                for c in machine.components if c.collision and c.geometry.kind == "mesh"}
        events = []
        with archive.open("events.jsonl") as stream:
            retained = 0
            while line := stream.readline(REPLAY_LINE_BYTES + 1):
                if len(line) > REPLAY_LINE_BYTES:
                    raise ValueError("Replay event exceeds 64 MiB")
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("schema") != 1 or not isinstance(event.get("stage"), str) or not isinstance(event.get("message"), str):
                    raise ValueError("Invalid replay event")
                elapsed = event.get("elapsed")
                if not isinstance(elapsed, (float, int)) or not np.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("Invalid replay timestamp")
                if recovery_only:
                    if event["stage"] not in RECOVERY_REPLAY_STAGES:
                        continue
                    retained += 1
                    if retained > 1_000_000:
                        raise ValueError("Recovery replay exceeds its retained-record limit")
                visual = event.get("visual", {})
                motion = visual.get("instruction")
                if motion is None and event["stage"] == "instruction":
                    motion = event.get("data", {}).get("instruction")
                if motion:
                    coordinates = motion.get("joints", [])+motion.get("point", [])+motion.get("normal", [])
                    if len(motion.get("joints", [])) != len(machine.axes) or len(motion.get("point", [])) != 3 or len(motion.get("normal", [])) != 3 or not np.isfinite(coordinates).all():
                        raise ValueError("Invalid replay motion coordinates")
                    if motion.get("mode") not in ("rotary", "conventional", "planar_fallback", "quality_fallback", "transition"):
                        raise ValueError("Unknown replay motion mode")
                    visual.setdefault("instruction", motion)
                    visual.setdefault("index", event.get("data", {}).get("index", 0))
                    event["visual"] = visual
                if event['stage'] == 'instruction_cycle' or 'instruction_blocks' in visual:
                    from .instruction_blocks import records
                    blocks = ([event['data']['block']] if event['stage'] == 'instruction_cycle'
                              else visual['instruction_blocks'])
                    for block in blocks:
                        # Validate the template and bounded recipe, without
                        # expanding every repeated layer just to open a replay.
                        probe = {**block, 'copies': 1}
                        if not isinstance(block['copies'], int) or not 0 < block['copies']*len(block['template']) <= 1_000_000:
                            raise ValueError('Invalid replay instruction block size')
                        if any(len(c['joints']) != len(machine.axes) for c in records(probe)):
                            raise ValueError('Invalid replay instruction block axes')
                for name in ("contour", "support", "field_points", "field_vectors"):
                    if name in visual:
                        array = np.asarray(visual[name], dtype=float)
                        if array.size and (array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all()):
                            raise ValueError(f"Invalid replay {name}")
                if event_sink is None:
                    events.append(event)
                else:
                    event_sink(event)
    return metadata, machine, settings, mesh, events
