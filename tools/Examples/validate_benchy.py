"""Repeatable bounded validation without a multi-gigabyte solver trace."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sn_slicer.audit import Audit, json_value
from sn_slicer.config import Settings, default_machine
from sn_slicer.geometry import load_document
from sn_slicer.planner import Planner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--chunk")
    parser.add_argument("--test-plane", nargs=6, type=float, metavar=("PX","PY","PZ","NX","NY","NZ"))
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--seconds", type=float, default=600, help="Overall validation budget")
    args = parser.parse_args()
    settings = Settings(record_state=False, record_replay=False, visual_enabled=False, log_level="WARNING", parallel_slicing=args.parallel)
    def progress(event):
        if event["stage"] in ("chunk", "chunks", "strategy", "independence", "complete", "failure", "deformation"):
            print(event["stage"], event["message"], str(event.get("data", {}))[:400], flush=True)
        if event["stage"] == "instruction" and event["data"]["index"] % 1000 == 0:
            print("progress", event["data"]["index"], event["context"].get("chunk"), event["context"].get("layer"), flush=True)
    audit = Audit(settings, Path("artifacts")/"benchy-validation", callback=progress)
    start = time.perf_counter(); planner = None
    checkpoint = audit.checkpoint
    def bounded_checkpoint():
        from sn_slicer.audit import PlanningError
        checkpoint()
        if time.perf_counter()-start > args.seconds:
            raise PlanningError("VALIDATION_BUDGET", "Validation time budget reached", seconds=args.seconds)
    audit.checkpoint = bounded_checkpoint
    try:
        document = load_document(args.model)
        planner = Planner(document, default_machine(), settings, audit)
        if args.test_plane:
            from sn_slicer.chunks import plane_test_chunks
            chunks = plane_test_chunks(document.mesh, args.test_plane[:3], args.test_plane[3:], settings, audit)
            planner.run(["test-region"], chunks)
        else:
            planner.run([args.chunk] if args.chunk else None)
    except Exception as exc:
        if not getattr(exc, "_sn_slicer_logged", False): audit.failure(exc)
        print("STOP", type(exc).__name__, str(exc), getattr(exc, "details", {}), flush=True)
    finally:
        audit.close()
        report = {"seconds": time.perf_counter()-start, "complete": bool(planner and planner.plan.complete),
                  "instructions": len(planner.plan.instructions) if planner else 0,
                  "last": planner.plan.instructions[-1].__dict__ if planner and planner.plan.instructions else None,
                  "failure": audit.in_memory_failure}
        destination = Path("artifacts")/("benchy-chunk-test-result.json" if args.chunk or args.test_plane else "benchy-validation-result.json")
        destination.write_text(json.dumps(json_value(report), indent=2), encoding="utf8")
        print(json.dumps(json_value({k:v for k,v in report.items() if k != "failure"})), flush=True)


if __name__ == "__main__":
    main()
