"""Read-only source-run investigation and bounded geometry/motion reproduction.

Run from the workspace root; all new records go under artifacts, never into the
source run. The original notebook is not executed or modified.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from sn_slicer.audit import Audit, PlanningError, json_value
from sn_slicer.chunks import Chunk, decompose
from sn_slicer.config import Machine, Settings
from sn_slicer.field import RotationField
from sn_slicer.geometry import load_document
from sn_slicer.kinematics import Kinematics
from sn_slicer.planner import Planner
from sn_slicer.preparation import certify_chunks, has_curvature
from sn_slicer.snapshot import StateReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-log", default="runs/20261106T055903-b70d8436/session.fflog")
    parser.add_argument("--model", default="examples/benchy upsidedown tilted.stl")
    parser.add_argument("--phase", choices=("geometry", "plan"), default="geometry")
    parser.add_argument("--chunk", default=None)
    parser.add_argument("--whole-field", action="store_true")
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    reader = StateReader(args.source_log)
    machine = Machine.model_validate(reader.state("machine"))
    settings = Settings.model_validate(reader.state("settings"))
    original = reader.state("document")
    failure = reader.state("result")
    count = reader.db.execute("SELECT count(*) FROM instructions").fetchone()[0]
    reader.close()
    settings = settings.model_copy(update={"record_replay": False, "record_state": True,
        "state_solver_iterations": False, "visual_enabled": False, "log_level": "WARNING",
        "output_directory": "artifacts/benchy-arm-investigation/programs"})
    report = {"source_log": args.source_log, "source_instruction_count": count,
              "source_result": failure, "phase": args.phase}
    start = time.perf_counter()

    def progress(event):
        if event["stage"] in {"chunk", "strategy", "deformation_candidate", "field_support_check", "failure"}:
            print(event["stage"], event["message"], str(json_value(event.get("data", {})))[:900], flush=True)
        if event["stage"] == "instruction" and event["data"]["index"] % 100 == 0:
            print("instruction", event["data"]["index"], event["context"], flush=True)

    audit = Audit(settings, "artifacts/benchy-arm-investigation/reproductions", callback=progress)
    report["reproduction_log"] = str(audit.state_path)
    checkpoint = audit.checkpoint
    def bounded():
        checkpoint()
        if time.perf_counter()-start > args.seconds:
            raise PlanningError("VALIDATION_BUDGET", "Investigation time limit reached", seconds=args.seconds)
    audit.checkpoint = bounded
    planner = None
    try:
        document = load_document(args.model, audit=audit)
        if document.digest != original["sha256"]:
            raise ValueError("Copied STL differs from the source run")
        kin = Kinematics(machine)
        q = kin.home.copy()
        q[-3] = 90
        pose = kin.forward(q)
        report["attachment_probe"] = {"joints": q, "arm": pose.frames["arm"],
            "nozzle": pose.frames["nozzle"], "tool_up": pose.up,
            "nozzle_follows_arm": bool(np.allclose(pose.frames["arm"], pose.frames["nozzle"]))}
        chunks = ([Chunk("whole-field", document.mesh, np.eye(4))] if args.whole_field
                  else decompose(document.mesh, settings, audit))
        report["chunks"] = [{"id": c.id, "parent": c.parent, "volume": c.mesh.volume,
                              "frame": c.to_part} for c in chunks]
        report["volume_error"] = sum(c.mesh.volume for c in chunks)-document.mesh.volume
        report["certificate"] = certify_chunks(chunks, document.mesh, settings, audit)
        if args.phase == "plan":
            planner = Planner(document, machine, settings, audit)
            plan = planner.run([args.chunk] if args.chunk else None, chunks)
            report["plan"] = {"complete": plan.complete, "stats": plan.stats}
        else:
            for c in chunks:
                if args.chunk and c.id != args.chunk: continue
                curved = len(c.support_points) > 0 and np.ptp(c.support_points[:, 2]) > settings.chord_tolerance
                if not curved and not args.whole_field: continue
                with audit.scope(chunk=c.id, evaluation="geometry_reproduction"):
                    field = RotationField(c.mesh, settings, audit, c.support_points)
                    report.setdefault("fields", []).append({"chunk": c.id, "accepted": True,
                                                             "cells": len(field.cells)})
    except Exception as exc:
        if not getattr(exc, "_sn_slicer_logged", False): audit.failure(exc)
        report["stop"] = {"code": getattr(exc, "code", type(exc).__name__), "message": str(exc),
                          "details": getattr(exc, "details", {})}
    finally:
        if planner is not None:
            report["instructions"] = len(planner.plan.instructions)
            report["extrusions"] = sum(i.kind == "extrude" for i in planner.plan.instructions)
        report["seconds"] = time.perf_counter()-start
        audit.close()
        path = Path("artifacts/benchy-arm-investigation")/(args.phase+"-"+("whole-field" if args.whole_field else args.chunk or "all")+"-report.json")
        path.write_text(json.dumps(json_value(report), indent=2), encoding="utf-8")
        print("REPORT", path, report.get("stop", {}).get("code"), flush=True)


if __name__ == "__main__":
    main()
