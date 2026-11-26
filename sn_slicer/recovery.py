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
        return ResumePoint(self.source, self.instructions[:boundary],checkpoint,
                           self.component_meshes,beads,self.selected_chunks,history,
                           verification_prefix=verify,requested_instruction_count=count,
                           shortcut_adoptions=self.shortcut_adoptions,
                           material_pages=material_pages,path_state=path_state)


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

    def record_geometry_event(stage, data):
        if stage == 'resume_path_state':
            path_states[data['id']]=data
        elif stage in ('resume_checkpoint','resume_edge_checkpoint'):
            checkpoints.append(data)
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
            nonlocal preview, missing_commands, selected_chunks
            stage = event["stage"]
            if stage == "instruction":
                instruction = event.get("data", {}).get("instruction") or event.get("visual", {}).get("instruction")
                if instruction is not None:
                    index = event.get("data", {}).get("index", event.get("visual", {}).get("index", len(records)))
                    records.append((index, Instruction(**instruction)))
                else:
                    missing_commands = True
            elif stage == 'instruction_cycle':
                from .instruction_blocks import records as block_records
                records.extend(enumerate((Instruction(**c) for c in block_records(event['data']['block'])),
                                         event['data']['start_index']))
            elif stage in ('resume_checkpoint','resume_edge_checkpoint','resume_path_state','shortcut_adoption'):
                record_geometry_event(stage, event['data'])
            elif stage=='schedule_batch':selection_history.append(event['data'])
            elif stage == "chunk_test":
                preview = True
                selected_chunks=event['data'].get('selected')

        meta, machine, _, mesh, _ = load_replay(path, event_sink=receive, include_program=True)
        program = meta.get("program")
        if program is not None:
            records = list(enumerate(program.instructions))
            preview = preview or program.preview or program.stats.get("testing_only")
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
                      component_meshes, selected_chunks, selection_history, shortcut_adoptions,path_states)
