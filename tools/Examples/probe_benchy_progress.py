"""Reproduce the stuck source segment using the saved run's actual machine.

Only reads the original journal/model; writes a separate diagnostic run. This
does not claim that the complete object is printable on this machine.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from sn_slicer.audit import Audit
from sn_slicer.config import Machine, Settings
from sn_slicer.geometry import load_document
from sn_slicer.math3d import unit
from sn_slicer.planner import Instruction, Planner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in (args.run/"events.jsonl").open(encoding="utf-8")]
    machine = Machine.model_validate(next(e["data"]["machine"] for e in events if e["stage"] == "machine"))
    settings = Settings.model_validate(events[0]["data"]["settings"])
    settings.record_state = settings.record_replay = settings.visual_enabled = settings.log_steps = False
    settings.segment_time_limit = 15
    document = load_document(args.model)
    prefix = [e["data"]["instruction"] for e in events if e["stage"] == "instruction" and e["data"]["index"] < 1216]
    contour = next(e["visual"]["contour"] for e in events if e["stage"] == "classify" and e["context"].get("layer") == 1 and e["context"].get("contour") == 58)
    audit = Audit(settings)
    planner = Planner(document, machine, settings, audit)
    try:
        for i in prefix:
            if i["kind"] == "extrude": planner.world.deposit(planner.current_point, np.array(i["point"]))
            planner.q = np.array(i["joints"]); planner.current_point = np.array(i["point"])
            planner.plan.instructions.append(Instruction(**i))
        planner._context = {"chunk": "chunk-001", "layer": 1, "role": "wall"}
        planner._contour_fallback = True  # The journal records fallback at point 44.
        point = np.array(contour[52]); tangent = unit(point-np.array(contour[51]))
        normal = np.array(prefix[-1]["normal"])
        started = time.perf_counter()
        planner.print_segment(point, normal, tangent, True, .02)
        print(json.dumps({"seconds": time.perf_counter()-started, "new_instructions": len(planner.plan.instructions)-len(prefix), "point_error_mm": float(np.linalg.norm(planner.current_point-point)), "mode": planner.plan.instructions[-1].mode, "machine_x_operations": len(machine.axes[0].transforms)}, indent=2))
    finally:
        audit.close()


if __name__ == "__main__":
    main()
