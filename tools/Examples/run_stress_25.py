"""Slice and independently reconstruct stress models 16-25.

Runs at most two complete jobs concurrently by default, retains each run's
native recovery files, and writes exact input hashes and measured outcomes to
the ignored artifacts/ directory. A failed model does not cancel its peers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUTPUTS = ROOT / "artifacts" / "stress_25"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=_json_value), encoding="utf-8")
    temporary.replace(path)


def _simulate(job_path: Path, model_path: Path, pitch: float, mesh_path: Path):
    import trimesh
    from sn_slicer.export import load_program
    from sn_slicer.geometry import load_document
    from sn_slicer.simulation import simulate_program

    program = load_program(job_path)
    if not program.complete:
        raise RuntimeError("Exported program is marked incomplete")
    reference = load_document(model_path).mesh
    result = simulate_program(program, reference, pitch)
    result.mesh.export(mesh_path)
    return result.metrics, len(program.instructions), program.stats


def _run_one(
    number: int,
    algorithm_revision: str,
    source_revision: str,
    parallel: bool,
    field_max_cells: int | None,
):
    model_path = ROOT / "examples" / "stress_25" / f"{number:02d}.stl"
    machine_path = ROOT / "examples" / "stress_15" / "profiles" / "07.json"
    base_settings_path = ROOT / "examples" / "stress_15" / "settings" / "01.json"
    folder = OUTPUTS / f"{number:02d}" / source_revision
    if field_max_cells is not None:
        folder /= f"field-max-cells-{field_max_cells}"
    run_directory = folder / "runs"
    output_directory = folder / "output"
    settings_path = folder / "settings.json"
    job_path = output_directory / f"{number:02d}.snjob"
    log_path = folder / "slice.log"
    result_path = folder / "result.json"
    mesh_path = folder / "reconstruction.stl"
    folder.mkdir(parents=True, exist_ok=True)
    if result_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if (existing.get("source_revision") == source_revision
                and existing.get("model_sha256") == _sha256(model_path)
                and existing.get("status") == "complete"):
            return existing

    settings = json.loads(base_settings_path.read_text(encoding="utf-8"))
    settings.update(
        infill=1.0,
        parallel_slicing=parallel,
        parallel_workers=2,
        visual_enabled=False,
        gpu_mode="off",
        record_state=True,
        record_replay=True,
        performance_profiling=True,
        run_directory=str(run_directory),
        output_directory=str(output_directory),
    )
    if field_max_cells is not None:
        settings["field_max_cells"] = field_max_cells
    _write_json(settings_path, settings)
    output_directory.mkdir(parents=True, exist_ok=True)
    initial = {
        "model_id": f"{number:02d}",
        "model_sha256": _sha256(model_path),
        "machine_path": str(machine_path.relative_to(ROOT)),
        "machine_sha256": _sha256(machine_path),
        "settings_path": str(settings_path.relative_to(ROOT)),
        "settings_sha256": _sha256(settings_path),
        "algorithm_revision": algorithm_revision,
        "source_revision": source_revision,
        "parallel_slicing": parallel,
        "field_max_cells": settings["field_max_cells"],
        "run_directory": str(run_directory.relative_to(ROOT)),
        "job_path": str(job_path.relative_to(ROOT)),
        "started_at_unix": time.time(),
    }
    _write_json(result_path, {**initial, "status": "slicing"})

    if job_path.exists():
        from sn_slicer.export import load_program

        program = load_program(job_path)
        if not program.complete:
            job_path.unlink()
    if not job_path.exists():
        has_recovery = run_directory.exists() and any(run_directory.iterdir())
        if has_recovery:
            command = [
                sys.executable, "-m", "sn_slicer", "--headless", "--resume-latest",
                "--settings", str(settings_path), "--output", str(job_path),
            ]
        else:
            command = [
                sys.executable, "-m", "sn_slicer", str(model_path), "--headless",
                "--machine", str(machine_path), "--settings", str(settings_path),
                "--output", str(job_path),
            ]
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n$ " + " ".join(command) + "\n")
            log.flush()
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            result = {
                **initial,
                "status": "slice_failed",
                "exit_code": completed.returncode,
                "log_path": str(log_path.relative_to(ROOT)),
                "finished_at_unix": time.time(),
            }
            _write_json(result_path, result)
            return result

    try:
        from sn_slicer.export import load_program

        program = load_program(job_path)
        if not program.complete:
            raise RuntimeError("Slicer returned a non-complete printer program")
        import numpy as np

        from sn_slicer.geometry import load_document

        reference = load_document(model_path).mesh
        bounding_volume = float(np.prod(reference.extents))
        pitch = max(.16, (1.25 * bounding_volume / 15_000_000) ** (1 / 3))
        metrics, instruction_count, stats = _simulate(job_path, model_path, pitch, mesh_path)
        result = {
            **initial,
            "status": "complete",
            "complete_program": True,
            "program_bytes": job_path.stat().st_size,
            "instruction_count": instruction_count,
            "plan_stats": stats,
            "simulation_status": "complete",
            "reconstruction_path": str(mesh_path.relative_to(ROOT)),
            "simulation_metrics": metrics,
            "finished_at_unix": time.time(),
        }
    except Exception as exc:
        result = {
            **initial,
            "status": "slice_complete_simulation_failed",
            "complete_program": job_path.exists(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "log_path": str(log_path.relative_to(ROOT)),
            "finished_at_unix": time.time(),
        }
    _write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 2))
    parser.add_argument("--parallel-slicing", action="store_true")
    parser.add_argument("--only", nargs="+", type=int, choices=range(16, 26))
    parser.add_argument("--field-max-cells", type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.field_max_cells is not None and args.field_max_cells < 10:
        parser.error("--field-max-cells must be at least 10")
    from sn_slicer.algorithm import ALGORITHM_REVISION

    source_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    numbers = args.only or list(range(16, 26))
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            executor.submit(
                _run_one,
                number,
                ALGORITHM_REVISION,
                source_revision,
                args.parallel_slicing,
                args.field_max_cells,
            ): number
            for number in numbers
        }
        for future in as_completed(futures):
            number = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "model_id": f"{number:02d}",
                    "status": "runner_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                _write_json(OUTPUTS / f"{number:02d}" / "result.json", result)
            print(f"{number:02d}: {result.get('status')}", flush=True)


if __name__ == "__main__":
    main()
