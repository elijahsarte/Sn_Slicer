"""Select a saved slicing boundary without changing the original job."""
from dataclasses import dataclass, field
from pathlib import Path
from bisect import bisect_right
from functools import cached_property

import numpy as np
import trimesh

from .audit import PlanningError
from .config import Machine, Settings, settings_from_saved
from .export import load_replay
from .geometry import Document, allowed_path
from .snapshot import StateReader
from .native_formats import REPLAY_SUFFIXES, STATE_SUFFIXES


@dataclass
class ResumePoint:
    source: Path
    instructions: list
    checkpoint: dict | None
    component_meshes: dict
    beads: dict = field(default_factory=dict)
    selected_chunks: list | None = None
    selection_history: list = field(default_factory=list)
    verification_prefix: list | None = None
    requested_instruction_count: int | None = None
    shortcut_adoptions: list = field(default_factory=list)
    material_pages: list = field(default_factory=list)
    path_state: dict | None = None
    discarded_failed_suffix: int = 0
    failure_code: str | None = None


@dataclass
class SavedSlice:
    source: Path
    document: Document
    machine: Machine
    settings: Settings
    instructions: list
    checkpoints: list
    component_meshes: dict
    selected_chunks: list | None = None
    selection_history: list = field(default_factory=list)
    shortcut_adoptions: list = field(default_factory=list)

    path_states: dict = field(default_factory=dict)
    terminal_result: dict | None = None
    source_revision: str | None = None
    pending_verification: bool = False

    @cached_property
    def _checkpoint_index(self):
        from .resume_index import checkpoint_index
        rows, beads, pages = checkpoint_index(self.instructions, self.checkpoints, self.path_states)
        return [row[0] for row in rows], rows, beads, pages

    def at(self, instruction_count=None):
        count = len(self.instructions) if instruction_count is None else instruction_count
        if not 0 <= count <= len(self.instructions):
            raise ValueError("The requested instruction is outside the saved job")
        counts, rows, bead_events, pages = self._checkpoint_index
        index = bisect_right(counts, count)-1
        checkpoint = None
        beads = {}; material_pages = []; path_state = None
        if index >= 0:
            boundary, checkpoint, page_range = rows[index]
            # Only earlier material can participate in a recovered prefix.
            for n, records in bead_events:
                if n>boundary:break
                beads.update((i,(h,w)) for i,h,w in records if i<boundary)
            if page_range is not None:
                material_pages = pages[slice(*page_range)]
            path_state = self.path_states.get(checkpoint.get("path_state_id"))
        else:
            boundary = 0
        verify = self.instructions[:count] if boundary < count else None
        if checkpoint is not None:
            history = self.selection_history[:checkpoint.get('schedule_count',0)]
        else:
            history = [choice for choice in self.selection_history
                       if choice.get('start_instruction',count) < count]
        # Checkpoint-free replays expose the selection through the legacy
        # instructions API. Only a checkpoint can authorize direct restoration.
        commands = verify if verify and not self.checkpoints else self.instructions[:boundary]
        return ResumePoint(self.source, commands, checkpoint,
                           self.component_meshes,beads,self.selected_chunks,history,
                           verification_prefix=verify,requested_instruction_count=count,
                           shortcut_adoptions=self.shortcut_adoptions,
                           material_pages=material_pages,path_state=path_state)


    def failed_edge_retry(self):
        """Return a *virtual planning* restart before a confirmed failed edge.

        Exact instruction selection (`at`) is unchanged. A failed terminal
        suffix is not a completed source edge and must not be replayed as an
        obligation under a newer algorithm. Require a matching terminal
        failure, an exact indexed material boundary, and a source-edge cursor.
        Do not rewind unrelated paths, arbitrary selections, or completed jobs.
        """
        if self.pending_verification:
            # Unreproduced parent commands are not a failed child trial.
            return None
        terminal = self.terminal_result or {}
        if terminal.get('stage') != 'failure':
            return None
        failure = terminal.get('data') or {}
        if failure.get('code') not in ('SEGMENT_TIME_LIMIT', 'SEGMENT_WORK_LIMIT',
                                       'NO_DEPOSITION_ROUTE', 'UNSUPPORTED_MOTION',
                                       'UNSUPPORTED_DEPOSITION'):
            return None
        exact = self.at()
        cp, state = exact.checkpoint, exact.path_state
        if (not cp or state is None or not exact.material_pages
                or not exact.material_pages[-1].get('complete_geometry')
                or cp.get('edge_position') is None or exact.verification_prefix is None):
            return None
        context = failure.get('context') or {}
        position = cp['edge_position']
        ends = state.get('ends', ())
        if not isinstance(position, int) or not 0 <= position < len(ends):
            return None
        boundary = len(exact.instructions)
        if (context.get('chunk') != cp.get('chunk') or context.get('contour') != cp.get('contour')
                or context.get('layer') != state.get('layer') or context.get('point') != ends[position]
                or context.get('instruction') != boundary):
            return None
        suffix = self.instructions[boundary:]
        if not suffix or any(i.chunk != cp['chunk'] or i.layer != state['layer']
                             or i.role != state['role'] for i in suffix):
            return None
        # Only replan uncompleted virtual instructions; no physical printer
        # execution/resume is inferred. Leave the source journal untouched.
        # The selected checkpoint can own hundreds of thousands of tiny
        # pages. Collapse the chosen prefix once so the live planner need
        # not retain every historical Python page or reconstruct it twice.
        if len(exact.material_pages) > 1:
            from .resume_index import decode_pages
            c, r, b, a, h = decode_pages(exact.material_pages)
            exact.material_pages = [dict(sphere_start=0, bead_start=0, centers=c,
                radii=r, bead_centers=b, bead_axes=a, bead_halves=h, complete_geometry=True)]
        exact.verification_prefix = None
        exact.discarded_failed_suffix = len(suffix)
        exact.failure_code = failure['code']
        return exact

    def retry(self):
        """Default latest-job retry, retaining exact semantics when no proof exists."""
        return self.failed_edge_retry() or self.at()


def _schedule_positions(history,instructions):
    """Recover historical batch starts in older journals without that field."""
    result=[];cursor=0
    for choice in history:
        record=dict(choice)
        def belongs(command):
            return command.chunk==record['chunk'] and (record['whole'] or command.layer==record['layer'])
        if record.get('start_instruction') is None:
            while cursor<len(instructions) and not belongs(instructions[cursor]):cursor+=1
            record['start_instruction']=cursor
        else:cursor=max(cursor,min(len(instructions),record['start_instruction']))
        while cursor<len(instructions) and belongs(instructions[cursor]):cursor+=1
        result.append(record)
    return result


def load_saved_slice(path, *, allow_preview=False):
    from .planner import Instruction

    path = allowed_path(path)
    checkpoints, records = [], []
    path_states = {}
    selection_history=[]
    shortcut_adoptions = []
    last_contour = {}
    preview = False
    selected_chunks = None
    terminal_result = None
    source_revision = None
    pending_verification = False
    # The replay stores many tiny exact numeric pages and repetitive static
    # checkpoint fields. Retain arrays, not millions of boxed Python floats.
    # Consecutive equal static values share references; checkpoint data is
    # read-only and restoration creates its own runtime copies.
    shared = {}

    def compact_checkpoint(data):
        page = data.get('material_page')
        if page is not None:
            for key in ('centers', 'radii', 'bead_centers', 'bead_axes', 'bead_halves'):
                page[key] = np.asarray(page[key], dtype=float)
        for key in ('path_blocks', 'chunk_counts', 'chunk_material_ranges',
                    'chunk_material_spans', 'quality_degradation'):
            value = data.get(key)
            try:
                same = key in shared and shared[key] == value
            except (ValueError, TypeError):
                same = False
            if same:
                if key in data: data[key] = shared[key]
            else: shared[key] = value
        return data

    def record_geometry_event(stage, data):
        if stage == 'resume_path_state':
            path_states[data['id']]=data
        elif stage in ('resume_checkpoint','resume_edge_checkpoint'):
            if stage == 'resume_edge_checkpoint' and data.get('edge_position') is None:
                # Keep even an otherwise stripped event identifiable as partial.
                # Its material delta may still be needed by later checkpoints.
                data = dict(data, incomplete_edge=True)
            checkpoints.append(compact_checkpoint(data))
            if stage=='resume_checkpoint' and 'chunk' in data and 'contour' in data:
                last_contour[data['chunk']] = data['contour']
        elif stage == 'shortcut_adoption':
            chunk = data['chunk']
            # Early async journals recorded the adoption immediately after
            # pulling a path and before committing its boundary.
            shortcut_adoptions.append({
                **data, 'path_index': data.get('path_index', last_contour.get(chunk, -1)+1)})

    if path.suffix.lower() in REPLAY_SUFFIXES:
        missing_commands = False

        def receive(event):
            nonlocal preview, missing_commands, selected_chunks, terminal_result, source_revision
            stage = event["stage"]
            if stage == "run":
                source_revision = event.get('data', {}).get('algorithm_revision')
            elif stage in ('failure', 'complete'):
                terminal_result = {'stage': stage, 'data': event.get('data', {})}
            elif stage == "instruction":
                terminal_result = None
                instruction = event.get("data", {}).get("instruction") or event.get("visual", {}).get("instruction")
                if instruction is not None:
                    index = event.get("data", {}).get("index", event.get("visual", {}).get("index", len(records)))
                    records.append((index, Instruction(**instruction)))
                else:
                    missing_commands = True
            elif stage == 'instruction_cycle':
                terminal_result = None
                from .instruction_blocks import records as block_records
                records.extend(enumerate((Instruction(**c) for c in block_records(event['data']['block'])),
                                         event['data']['start_index']))
            elif stage in ('resume_checkpoint','resume_edge_checkpoint','resume_path_state','shortcut_adoption'):
                record_geometry_event(stage, event['data'])
            elif stage=='schedule_batch':selection_history.append(event['data'])
            elif stage == "chunk_test":
                preview = True
                selected_chunks=event['data'].get('selected')

        meta, machine, _, mesh, _ = load_replay(path, event_sink=receive, include_program=True, recovery_only=True)
        program = meta.get("program")
        if program is not None:
            records = list(enumerate(program.instructions))
            preview = preview or program.preview or program.stats.get("testing_only")
            if program.complete: terminal_result = {'stage':'complete'}
        elif meta.get('complete'):
            terminal_result = {'stage':'complete'}
        elif missing_commands:
            raise PlanningError("RESUME_INPUT", "The replay omits saved motion commands. Use the full-state log from the original run.")
        settings = meta["settings"]
        component_meshes = meta.get("component_meshes", {})
        document = Document(mesh, meta["source"], meta["source_sha256"], np.zeros(3))
    elif path.suffix.lower() in STATE_SUFFIXES:
        reader = StateReader(path, recover=True)
        try:
            data = reader.state("document")
            if not data:
                raise PlanningError("RESUME_INPUT", "The saved log does not contain the original model")
            document = Document(trimesh.Trimesh(data["vertices"], data["faces"], process=False), data["source"],
                                data["sha256"], np.asarray(data["translation"]), data.get("units", "mm"))
            machine = Machine.model_validate(reader.state("machine"))
            settings = reader.state("settings")
            terminal_result = reader.state('result', None)
            if terminal_result is not None:
                terminal_seq = terminal_result.get('sequence')
                if terminal_seq is not None and reader.db.execute(
                        "SELECT 1 FROM events WHERE sequence>? AND stage IN ('instruction','instruction_cycle') LIMIT 1",
                        (terminal_seq,)).fetchone():
                    terminal_result = None
            run_row = reader.db.execute("SELECT sequence FROM events WHERE stage='run' ORDER BY sequence LIMIT 1").fetchone()
            if run_row is not None:
                source_revision = reader.event_data(run_row[0])[1].get('algorithm_revision')
            custom = {c.name for c in machine.components if c.geometry.kind == "mesh"}
            component_meshes = ({name: mesh for name, mesh in reader.state("component_meshes", {}).items() if name in custom}
                                if custom else {})
            records = [(index, Instruction(**record)) for index, record in zip(
                (i for i, in reader.db.execute("SELECT idx FROM instructions ORDER BY idx")), reader.instructions())]
            for seq, stage in reader.db.execute(
                    "SELECT sequence,stage FROM events WHERE stage IN "
                    "('resume_checkpoint','resume_edge_checkpoint','resume_path_state','shortcut_adoption') ORDER BY sequence"):
                record_geometry_event(stage, reader.event_data(seq)[1])
            selection_history=[reader.event_data(seq)[1] for seq, in reader.db.execute(
                "SELECT sequence FROM events WHERE stage='schedule_batch' ORDER BY sequence")]
            inherited=reader.state('inherited_resume',{})
            # The child can stop before replaying all parent certificates.
            # Preserve parent order and do not apply a replayed event twice.
            parent_events = inherited.get('shortcut_adoptions', [])
            if parent_events:
                positions = {(e['chunk'], e['path_index']): e for e in parent_events}
                merged = list(parent_events)
                for event in shortcut_adoptions:
                    key = event['chunk'], event['path_index']
                    if key not in positions:
                        merged.append(event)
                    elif positions[key] != event:
                        raise PlanningError('RESUME_GEOMETRY_MISMATCH',
                                            'Conflicting inherited section certificates',
                                            chunk=key[0], contour=key[1])
                shortcut_adoptions = merged
            inherited_count=len(inherited.get('instructions',[]))
            if (len(records)<inherited_count or (inherited_count and len(records)==inherited_count
                    and not any(c.get('instructions')==inherited_count for c in checkpoints))):
                records=list(enumerate(Instruction(**record) for record in inherited['instructions']))
                checkpoint=inherited.get('checkpoint')
                checkpoints=[{**checkpoint,'beads':inherited.get('beads',[])}] if checkpoint else []
                if checkpoints and inherited.get('material_page') is not None:
                    checkpoints[0]['material_page']=inherited['material_page']
                if inherited.get('path_state') is not None:
                    state=inherited['path_state'];path_states[state['id']]=state
                selection_history=inherited.get('selection_history',[])
            # A second interruption may precede even the first verification
            # command. Only existing child records may own checkpoints.
            target = inherited.get('verification_prefix')
            if target and len(records) < len(target):
                requested = inherited.get('requested_instruction_count')
                if requested is not None and requested != len(target):
                    raise PlanningError('RESUME_PREFIX', 'Inconsistent inherited verification count')
                copied = len(records)
                checkpoints = [c for c in checkpoints if c.get('instructions', -1) <= copied]
                records.extend((i, Instruction(**target[i])) for i in range(copied, len(target)))
                pending_verification = True
            chunk_test=reader.state('chunk_test',{})
            if not chunk_test and inherited.get('selected_chunks'):
                chunk_test={'selected':inherited['selected_chunks']}
            preview = bool(chunk_test)
            selected_chunks=chunk_test.get('selected')
        finally:
            reader.close()
    else:
        raise ValueError("Choose a Sn Slicer full-state log (.snlog or .fflog) or replay (.snreplay or .ffreplay)")
    if preview and (not allow_preview or not selected_chunks):
        raise PlanningError("RESUME_CHUNK_PREVIEW", "Isolated chunk tests use assumed material. Start a new test for that region.")
    if any(index != expected for expected, (index, _) in enumerate(records)):
        raise PlanningError("RESUME_PREFIX", "The saved instruction stream has missing or unordered records")
    instructions = [record for _, record in records]
    checkpoints = [c for c in checkpoints if c.get("version") == 3 and 0 <= c.get("instructions", -1) <= len(instructions)]
    # Reproduce the path preparation used by older saved instruction prefixes.
    settings = settings_from_saved({
        "fill_layout_version": 1, "adaptive_gap_fill": False, "fast_slicing": False,
        "layer_section_version": 1, "instruction_shortcut_version": 1, **settings,
        **({} if 'schedule_version' in settings else {'schedule_version':1,'interleave_siblings':False}),
        **({} if 'quality_fallback' in settings else {'quality_fallback':False}),
    })
    selection_history=_schedule_positions(selection_history,instructions)
    return SavedSlice(path, document, machine, settings, instructions, checkpoints,
                      component_meshes, selected_chunks, selection_history, shortcut_adoptions,path_states,
                      terminal_result, source_revision, pending_verification)
