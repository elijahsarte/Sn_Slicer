from __future__ import annotations

import re
from math import ceil
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)


class Transform(Model):
    """One operation in a joint's ordered local-frame transform chain.

    A rotation is T(origin) R(normalized direction, angle degrees) T(-origin).
    Expressions accept q and arithmetic/trigonometry; they are never Python eval.
    """
    kind: Literal["translate", "rotate"] = "rotate"
    vector: tuple[str, str, str] = ("1", "0", "0")
    origin: tuple[float, float, float] = (0, 0, 0)
    amount: str = "q"


class Axis(Model):
    name: str
    component: str
    letter: str = ""
    unit: Literal["mm", "deg"] = "deg"
    minimum: float = -180
    maximum: float = 180
    home: float = 0
    speed: float | None = Field(default=None, gt=0)
    acceleration: float | None = Field(default=None, gt=0)
    setup_seconds: float = Field(default=0, ge=0)
    transforms: list[Transform] = Field(default_factory=lambda: [Transform()])

    @model_validator(mode="after")
    def check(self):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", self.name):
            raise ValueError("Axis names must start with a letter and use letters/digits/underscores")
        if self.minimum >= self.maximum or not self.minimum <= self.home <= self.maximum:
            raise ValueError(f"Invalid limits or home for {self.name}")
        if self.letter and (not re.fullmatch(r"[A-Z]", self.letter) or self.letter in "EGFMNOST"):
            raise ValueError("G-code joint letter must be an unused, non-command uppercase letter")
        if not self.transforms:
            raise ValueError("An axis needs at least one transform")
        return self


class Geometry(Model):
    kind: Literal["box", "cylinder", "sphere", "cone", "mesh", "none"] = "box"
    size: tuple[float, float, float] = (20, 20, 20)
    radius: float = Field(default=5, gt=0)
    height: float = Field(default=10, gt=0)
    offset: tuple[float, float, float] = (0, 0, 0)
    mesh_path: str = ""

    @model_validator(mode="after")
    def check(self):
        if min(self.size) <= 0:
            raise ValueError("Geometry sizes must be positive")
        if self.kind == "mesh" and not self.mesh_path:
            raise ValueError("Custom geometry requires a mesh path")
        return self


class Component(Model):
    name: str
    parent: str = "world"
    attachments: list[str] = Field(default_factory=list)
    origin: tuple[float, float, float] = (0, 0, 0)
    geometry: Geometry = Field(default_factory=Geometry)
    collision: bool = True
    color: str = "#627586"
    ignore_collisions_with: list[str] = Field(default_factory=list)


class Machine(Model):
    name: str = "Cartesian head / three-axis rotary bed"
    components: list[Component]
    axes: list[Axis]
    bed: str = "bed"
    tool: str = "nozzle"
    tcp: tuple[float, float, float] = (0, 0, 0)
    tool_up: tuple[float, float, float] = (0, 0, 1)
    nozzle_diameter: float = Field(default=0.4, gt=0)
    filament_diameter: float = Field(default=1.75, gt=0)
    clearance: float = Field(default=0.15, ge=0)
    contact_allowance: float = Field(default=0.6, gt=0)
    start_gcode: str = ""
    end_gcode: str = ""

    @model_validator(mode="after")
    def check(self):
        names = [c.name for c in self.components]
        if len(names) != len(set(names)) or "world" in names:
            raise ValueError("Component names must be unique and cannot be 'world'")
        if self.bed not in names or self.tool not in names:
            raise ValueError("Bed and tool must refer to existing components")
        parents = {c.name: c.parent for c in self.components}
        for c in self.components:
            seen = {c.name}
            parent = c.parent
            while parent != "world":
                if parent in seen or parent not in parents:
                    raise ValueError(f"Invalid or cyclic parent chain at {c.name}")
                seen.add(parent)
                parent = parents[parent]
            if c.name in c.attachments or any(n not in names and n != "world" for n in c.attachments):
                raise ValueError(f"Invalid attachment for {c.name}")
            if len(c.attachments) != len(set(c.attachments)):
                raise ValueError(f"Duplicate attachment for {c.name}")
            if any(n not in names for n in c.ignore_collisions_with):
                raise ValueError(f"Unknown collision exclusion for {c.name}")
        axis_names = [a.name for a in self.axes]
        letters = [a.letter for a in self.axes if a.letter]
        if len(axis_names) != len(set(axis_names)) or len(letters) != len(set(letters)):
            raise ValueError("Axis names and populated G-code letters must be unique")
        if any(a.component not in names for a in self.axes):
            raise ValueError("Each axis must attach to an existing component")
        if not self.axes or np.linalg.norm(self.tool_up) < 1e-10:
            raise ValueError("A machine needs axes and a nonzero tool-up vector")
        return self


class IntentRegion(Model):
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]
    intent: Literal["curved", "faceted"]

    @model_validator(mode="after")
    def check(self):
        if np.any(np.asarray(self.maximum) <= self.minimum):
            raise ValueError("Intent-region maximum must exceed minimum")
        return self


class Settings(Model):
    fast_slicing: bool = True
    layer_section_version: Literal[1, 2, 3] = 3
    instruction_shortcut_version: Literal[1, 2, 3, 4, 5, 6, 7, 8, 9] = 9
    allow_fatal_configurations: bool = False
    layer_height: float = Field(default=0.4, gt=0, le=5)
    line_width: float = Field(default=0.45, gt=0, le=5)
    walls: int = Field(default=2, ge=1, le=20)
    hollow: bool = True
    hollow_thickness: float | None = Field(default=None, gt=0)
    infill: float = Field(default=0.2, ge=0, le=1)
    solid_layers: int = Field(default=3, ge=0, le=30)
    print_speed: float = Field(default=30, gt=0)
    travel_speed: float = Field(default=100, gt=0)
    segment_length: float = Field(default=2, gt=0, le=20)
    chord_tolerance: float = Field(default=0.04, gt=0, le=1)
    intent: Literal["auto", "curved", "faceted"] = "auto"
    intent_regions: list[IntentRegion] = Field(default_factory=list)
    smoothing: bool = True
    smoothing_length: float = Field(default=1.5, ge=0, le=20)
    adaptive_gap_fill: bool = True
    gap_min_width_ratio: float = Field(default=.5,gt=0,le=1)
    parallel_slicing: bool = False
    geometry_preflight: bool = False
    interleave_siblings: bool = True
    schedule_version: Literal[1, 2] = 2
    schedule_lookahead_layers: int = Field(default=2, ge=1, le=4)
    schedule_pose_samples: int = Field(default=2, ge=1, le=8)
    schedule_clearance_mm: float = Field(default=2., gt=0, le=20)
    schedule_choice_seconds: float = Field(default=2., gt=0, le=30)
    parallel_workers: int = Field(default=2, ge=1, le=8)
    backend: Literal["builtin", "prusa", "cura"] = "builtin"
    slicer_executable: str = ""
    slicer_profile: str = ""
    external_timeout: float = Field(default=300, gt=0)
    field_enabled: bool = True
    prefer_geodesic_fields: bool = False
    field_smoothing: float = Field(default=20, ge=0)
    field_multiplier: float = Field(default=2, gt=0, le=10)
    field_initial_smoothing: int = Field(default=30, ge=0, le=100)
    field_angle: float = Field(default=120, ge=0, le=180)
    field_max_cells: int = Field(default=50000, ge=10)
    field_search_time_limit: float = Field(default=900, ge=0, allow_inf_nan=False,
        description="Cooperative initial field chart search limit in seconds. Zero disables it.")
    field_meshing_time_limit: float = Field(default=120, gt=0, le=3600)
    field_max_steiner_points: int = Field(default=10000, ge=0, le=1000000)
    max_overhang: float = Field(default=45, ge=0, lt=90)
    max_bridge_span: float = Field(default=5, ge=0, le=100)
    support_spacing: float = Field(default=2, gt=0, le=20)
    chunking: bool = True
    max_chunk_depth: int = Field(default=3, ge=0, le=8)
    minimum_chunk_volume: float = Field(default=1, gt=0)
    position_tolerance: float = Field(default=0.08, gt=0, le=1)
    segment_position_tolerance_factor: float = Field(default=.005, ge=0, le=0.5, description="Fraction of source deposition length; zero preserves the legacy absolute tolerance")
    minimum_deposition_segment_mm: float = Field(default=.005, gt=0, le=1, description="Preferred minimum physical deposition edge; certified path compaction preserves real features")
    minimum_deposition_tolerance_mm: float = Field(default=.000025, gt=0, le=1, description="Absolute floor of length-relative deposition position tolerance, capped by configured absolute tolerance")
    orientation_tolerance: float = Field(default=3, gt=0, le=30)
    # Deprecated compatibility fields for old profiles/journals; ignored by posture search.
    quality_fallback: bool = True
    normal_degradation_limit_deg: float = Field(default=12., ge=0, le=60)
    override_quality_limit: bool = False
    override_normal_deviation_deg: float = Field(default=60., ge=0, le=90)
    ik_evaluations: int = Field(default=80, ge=10, le=1000)
    ik_seeds: int = Field(default=8, ge=1, le=100)
    route_samples: int = Field(default=160, ge=0, le=5000)
    segment_work_limit: int = Field(default=96, ge=8, le=4096)
    segment_time_limit: float = Field(default=30, gt=0, le=600)
    arrival_time_limit: float = Field(default=60, gt=0, le=600)
    allow_planar_fallback: bool = True
    strict_cone_tip_clearance: bool = False  # Experimental outlet-bounded body clearance; no automatic legacy fallback.
    collision_step_mm: float = Field(default=1.5, gt=0, le=10)
    collision_step_deg: float = Field(default=3, gt=0, le=15)
    retraction: float = Field(default=0.8, ge=0)
    travel_lift: float = Field(default=3, gt=0)
    gpu_mode: Literal["auto", "off"] = "auto"  # Optional large-grid CUDA; VTK still uses OpenGL.
    visual_enabled: bool = True
    record_replay: bool = True
    performance_profiling: bool = True
    background_logging: bool = True
    record_state: bool = True
    run_directory: str = "runs"
    output_directory: str = "sliced_models"
    fill_layout_version: Literal[1, 2] = 2
    state_solver_iterations: bool = True
    visual_segment_limit: int = Field(default=50000, ge=1024, le=1000000)
    log_steps: bool = True
    text_log_detail: Literal["summary", "full"] = "summary"
    log_math: bool = False
    instruction_math: bool = False
    max_volumetric_flow_mm3_s: float = Field(default=0.0, ge=0.0, le=500.0)
    min_layer_time_s: float = Field(default=0.0, ge=0.0, le=600.0)
    seam_hiding: bool = False
    tsp_path_ordering: bool = False
    optimize_bridge_angle: bool = False
    log_solver_iterations: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def check_hollow_thickness(self):
        if self.hollow and self.hollow_thickness is not None:
            minimum = max(2*self.line_width, self.layer_height)
            if self.hollow_thickness < minimum:
                raise ValueError(f"Hollow thickness must be at least {minimum:g} mm for these line and layer dimensions")
        return self

    @property
    def hollow_wall_thickness(self):
        return self.hollow_thickness if self.hollow_thickness is not None else 2*self.walls*self.line_width

    @property
    def hollow_cap_thickness(self):
        return self.hollow_thickness if self.hollow_thickness is not None else max(1, self.solid_layers)*self.layer_height

    @property
    def deposition_line_width(self):
        if not self.hollow or self.hollow_thickness is None:
            return self.line_width
        count = self.hollow_thickness/self.line_width
        if not np.isfinite(count):
            return self.line_width
        # Space a whole number of beads across the wall, without exceeding
        # the profile width or leaving a remainder thinner than one bead.
        return min(self.line_width, self.hollow_thickness/ceil(count-1e-12))

    @property
    def perimeter_count(self):
        if not self.hollow or self.hollow_thickness is None:
            return self.walls
        width = self.deposition_line_width
        if self.hollow_thickness >= 2*self.walls*width:
            return self.walls
        return max(1, min(self.walls, int(self.hollow_thickness/(2*width)+1e-12)))


def default_machine() -> Machine:
    components = [
        Component(name="bed", geometry=Geometry(size=(220, 220, 8), offset=(0, 0, -4)), color="#dce5ee"),
        Component(name="carriage_x", geometry=Geometry(kind="none"), collision=False),
        Component(name="carriage_y", parent="carriage_x", geometry=Geometry(kind="none"), collision=False),
        Component(name="carriage_z", parent="carriage_y", geometry=Geometry(kind="none"), collision=False),
        Component(name="nozzle", parent="carriage_z", geometry=Geometry(kind="cone", radius=3, height=12, offset=(0, 0, 12)), color="#eab66d", ignore_collisions_with=["arm"]),
        Component(name="arm", parent="carriage_z", geometry=Geometry(size=(18, 18, 28), offset=(0, 0, 26)), color="#7a94a8", ignore_collisions_with=["nozzle"]),
    ]
    axes = []
    for i, letter in enumerate("XYZ"):
        vector = ["0", "0", "0"]
        vector[i] = "q"
        axes.append(Axis(name=letter, letter=letter, component=f"carriage_{letter.lower()}", unit="mm", minimum=-180, maximum=350 if i == 2 else 180, home=120 if i == 2 else 0, speed=100, transforms=[Transform(kind="translate", vector=tuple(vector))]))
    for letter, vector, limit in [("A", ("1", "0", "0"), 110), ("B", ("0", "1", "0"), 110), ("C", ("0", "0", "1"), 360)]:
        axes.append(Axis(name=letter, letter=letter, component="bed", minimum=-limit, maximum=limit, speed=40, transforms=[Transform(vector=vector)]))
    return Machine(components=components, axes=axes)


def default_nine_axis_machine() -> Machine:
    """Reference 9-axis machine: XYZ linear, bed A/B/C (RPY), and arm U/V/W (RPY)."""
    components = [
        Component(name="bed", geometry=Geometry(size=(220, 220, 8), offset=(0, 0, -4)), color="#dce5ee"),
        Component(name="carriage_x", geometry=Geometry(kind="none"), collision=False),
        Component(name="carriage_y", parent="carriage_x", geometry=Geometry(kind="none"), collision=False),
        Component(name="carriage_z", parent="carriage_y", geometry=Geometry(kind="none"), collision=False),
        Component(name="nozzle", parent="arm", geometry=Geometry(kind="cone", radius=1, height=3, offset=(0, 0, 3)), color="#eab66d", ignore_collisions_with=["arm"]),
        Component(name="arm", parent="carriage_z", geometry=Geometry(size=(4, 4, 4), offset=(0, 0, 5)), color="#7a94a8", ignore_collisions_with=["nozzle"]),
    ]
    axes = []
    for i, letter in enumerate("XYZ"):
        vector = ["0", "0", "0"]
        vector[i] = "q"
        axes.append(Axis(name=letter, letter=letter, component=f"carriage_{letter.lower()}", unit="mm", minimum=-180, maximum=350 if i == 2 else 180, home=120 if i == 2 else 0, speed=100, transforms=[Transform(kind="translate", vector=tuple(vector))]))
    for letter, vector, limit in [("A", ("1", "0", "0"), 110), ("B", ("0", "1", "0"), 110), ("C", ("0", "0", "1"), 360)]:
        axes.append(Axis(name=letter, letter=letter, component="bed", minimum=-limit, maximum=limit, speed=120, transforms=[Transform(vector=vector)]))
    for name, letter, vector in [("HeadX", "U", ("1", "0", "0")), ("HeadY", "V", ("0", "1", "0")), ("HeadZ", "W", ("0", "0", "1"))]:
        axes.append(Axis(name=name, letter=letter, component="arm", minimum=-180, maximum=180, speed=15, transforms=[Transform(vector=vector)]))
    return Machine(name="XYZ carriage / three-axis rotary bed / three-axis rotary arm", components=components, axes=axes)


def settings_from_saved(data):
    """Read settings from a persisted job without changing pre-Hollow jobs."""
    if isinstance(data, Settings):
        return data
    if isinstance(data, dict) and 'hollow' not in data:
        data = {**data, 'hollow': False}
    if isinstance(data, dict) and 'segment_position_tolerance_factor' not in data:
        data = {**data, 'segment_position_tolerance_factor': 0.}
    return Settings.model_validate(data)


def load_machine(path: str | Path) -> Machine:
    path = Path(path).resolve()
    if any(part.casefold() == "old" for part in path.parts):
        raise ValueError("The Old directory is excluded from this application")
    machine = Machine.model_validate_json(path.read_text(encoding="utf-8"))
    for component in machine.components:
        if component.geometry.kind == "mesh":
            mesh_path = Path(component.geometry.mesh_path)
            component.geometry.mesh_path = str((path.parent/mesh_path).resolve()) if not mesh_path.is_absolute() else str(mesh_path)
    return machine
