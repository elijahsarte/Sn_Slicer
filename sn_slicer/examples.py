from pathlib import Path

from .config import Settings, Transform, default_machine
from .geometry import allowed_path, demo_mesh


def write_examples(root):
    root = allowed_path(root)
    profiles = root/"profiles"; profiles.mkdir(exist_ok=True)
    examples = root/"examples"; examples.mkdir(exist_ok=True)
    machine = default_machine()
    (profiles/"six_axis_bed.json").write_text(machine.model_dump_json(indent=2), encoding="utf-8")
    three_axis = machine.model_copy(deep=True)
    three_axis.name = "Cartesian three-axis printer"
    three_axis.axes = three_axis.axes[:3]
    (profiles/"three_axis.json").write_text(three_axis.model_dump_json(indent=2), encoding="utf-8")
    diagonal = machine.model_copy(deep=True)
    diagonal.name = "Demonstration: rotate bed about y = x"
    diagonal.axes[3].transforms = [Transform(vector=("1", "1", "0"), amount="q")]
    (profiles/"diagonal_axis.json").write_text(diagonal.model_dump_json(indent=2), encoding="utf-8")
    screw = machine.model_copy(deep=True)
    screw.name = "Demonstration: coupled screw joint"
    screw.axes[-1].transforms.append(Transform(kind="translate", vector=("0", "0", "q / 360 * 5")))
    (profiles/"screw_axis.json").write_text(screw.model_dump_json(indent=2), encoding="utf-8")
    compact = machine.model_copy(deep=True)
    compact.name = "Geometry demonstration: compact head / full-rotation bed"
    for component in compact.components:
        if component.name == "nozzle":
            component.geometry.radius = 1
            component.geometry.height = 3
            component.geometry.offset = (0, 0, 3)
        if component.name == "arm":
            component.geometry.size = (4, 4, 4)
            component.geometry.offset = (0, 0, 5)
    for axis in compact.axes:
        if axis.name in ("A", "B"):
            axis.minimum = -180
            axis.maximum = 180
    (profiles/"compact_head_demo.json").write_text(compact.model_dump_json(indent=2), encoding="utf-8")
    (profiles/"default_settings.json").write_text(Settings().model_dump_json(indent=2), encoding="utf-8")
    quick = Settings(layer_height=1, line_width=.6, walls=1, infill=0, solid_layers=0, segment_length=4, ik_seeds=5, log_steps=True)
    (profiles/"fast_preview.json").write_text(quick.model_dump_json(indent=2), encoding="utf-8")
    for kind in ("cube", "cylinder", "mushroom", "hook"):
        demo_mesh(kind).export(examples/(kind+".stl"))
    print("Created examples/ and profiles/")
