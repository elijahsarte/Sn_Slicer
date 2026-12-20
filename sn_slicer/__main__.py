from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def _failure_summary(exc):
    details = getattr(exc, 'details', None)
    shell = details.get('partition_shell') if isinstance(details, dict) else None
    if isinstance(shell, dict) and shell.get('message'):
        return f"{exc}\nShell preparation also stopped. {shell['message']}"
    child = details.get('partition_failure') if isinstance(details, dict) else None
    if isinstance(child, dict) and child.get('message'):
        piece = child.get('piece') or 'attachment'
        return f"{exc}\nPartition trial stopped at {piece}. {child['message']}"
    return str(exc)


def _post_terminal_notification(title, message, failed):
    # The native Qt DLLs belong in a fresh GUI process. Geometry workers can
    # already have different versions of native libraries loaded here.
    import subprocess
    executable = Path(sys.executable).with_name("pythonw.exe")
    process = subprocess.Popen([str(executable if executable.is_file() else sys.executable),
                                "-m", "sn_slicer.notifications"], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    with process.stdin:
        process.stdin.write(json.dumps([title, message, failed]).encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sn Slicer hybrid multi-axis slicer")
    parser.add_argument("model", nargs="?", help="3D file to open and slice in the GUI (STL/OBJ/3MF/STEP and other supported formats)")
    parser.add_argument("--headless", action="store_true", help="Slice without opening the GUI")
    parser.add_argument("--disable-live-slicing-vis", action="store_true",
                        help="Keep the GUI and progress/logging, but suppress live slicing visualization")
    parser.add_argument('--progress-interval',type=float,default=10.,help='Headless status interval in seconds; 0 disables periodic status')
    gui_start = parser.add_mutually_exclusive_group()
    gui_start.add_argument("--slice-on-open", dest="slice_on_open", action="store_true",
                           help="Start slicing the supplied model or demo with live visualization")
    gui_start.add_argument("--open-only", dest="slice_on_open", action="store_false",
                           help="Open the model in the GUI and wait for the Slice button")
    parser.set_defaults(slice_on_open=None)
    parser.add_argument("--demo", choices=["cube", "cylinder", "mushroom", "hook"])
    parser.add_argument("--machine", help="Machine profile JSON (overrides the saved active machine)")
    parser.add_argument("--settings", help="Slicing settings JSON (overrides the last settings saved in the GUI)")
    parser.add_argument("--output", help="Output .snjob or mapped .gcode")
    parser.add_argument("--resume-from", help="Headless: resume from a .snlog or .snreplay")
    parser.add_argument('--restart-from-replay',help='Headless: start a new run from a saved replay, with --through-instruction N')
    parser.add_argument('--resume-latest',action='store_true',help='Resume the latest stopped terminal job in the configured run directory')
    parser.add_argument('--fresh',action='store_true',help='Start a new job instead of automatically recovering a matching interrupted terminal job')
    parser.add_argument('--override-quality-limit',type=float,metavar='DEGREES',
                        help=argparse.SUPPRESS)
    parser.add_argument("--through-instruction", type=int, help="Resume through this instruction count, defaulting to the latest saved point")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=None, help="Prepare certified independent chunks concurrently")
    parser.add_argument("--list-chunks", action="store_true", help="Headless: report chunk eligibility without slicing")
    parser.add_argument("--test-chunks", help="Headless testing only: comma-separated eligible chunk IDs; printer export disabled")
    parser.add_argument("--scale", type=float, default=1, help="Input length multiplier (25.4 for inch meshes)")
    parser.add_argument("--write-examples", action="store_true", help="Create examples/ and profiles/ without slicing")
    args = parser.parse_args(argv)
    if args.slice_on_open is not None and (args.headless or not (args.model or args.demo)):
        parser.error("--slice-on-open and --open-only require a model or demo in GUI mode")
    if args.restart_from_replay:
        if args.resume_from or args.resume_latest:
            parser.error('--restart-from-replay conflicts with other resume options')
        from .native_formats import REPLAY_SUFFIXES
        if Path(args.restart_from_replay).suffix.lower() not in REPLAY_SUFFIXES:
            parser.error('--restart-from-replay requires a replay file')
        args.resume_from=args.restart_from_replay
        args.fresh=True
    if args.progress_interval<0 or not __import__('math').isfinite(args.progress_interval):
        parser.error('--progress-interval must be finite and nonnegative')
    if args.resume_from and (not args.headless or args.model or args.demo or args.machine or args.parallel is not None or args.list_chunks or args.test_chunks):
        parser.error("--resume-from requires --headless and uses the model and planning profile saved in the file")
    if args.resume_latest and (not args.headless or args.resume_from or args.fresh or args.model or args.demo or args.test_chunks):
        parser.error('--resume-latest requires --headless and uses the saved job input')
    if args.through_instruction is not None and not (args.resume_from or args.resume_latest):
        parser.error("--through-instruction requires --resume-from")
    if args.write_examples:
        from .examples import write_examples
        write_examples(Path.cwd()); return 0
    if not args.headless:
        from .gui import launch
        slice_on_open = bool(args.model) if args.slice_on_open is None else args.slice_on_open
        return launch(args.model, machine_path=args.machine, settings_path=args.settings, scale=args.scale,
                      demo=args.demo, slice_on_open=slice_on_open,
                      disable_live_slicing_vis=args.disable_live_slicing_vis)

    # Load the desktop entry point before importing the headless native stack.
    # Importing that stack first can crash Qt during initialization on Windows.
    import numpy as np

    from .audit import Audit
    from .config import Settings, default_machine, load_machine
    from .crash import install_crash_handler
    from .export import save_replay
    from .geometry import Document, allowed_path, load_document
    from .machine_profile import load_active_machine
    from .planner import Planner

    install_crash_handler()
    machine = None
    if not args.resume_from:
        try:
            machine = load_machine(allowed_path(args.machine)) if args.machine else load_active_machine()
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load machine profile: {exc}")
        if machine is None:
            machine = default_machine()
    if args.settings:
        try:
            settings = Settings.model_validate_json(allowed_path(args.settings).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load slicing settings: {exc}")
    else:
        from .preferences import load_user_settings

        try:
            settings = load_user_settings()
        except (OSError, TypeError, ValueError) as exc:
            print(f"Could not load saved GUI slicing settings. Using default settings. {exc}", file=sys.stderr)
            settings = Settings()
    if args.parallel is not None: settings.parallel_slicing = args.parallel
    # Terminal termination must leave recovery data even if GUI logging was
    # switched off. It does not change any geometric or machine decision.
    settings.record_state=True
    from .terminal_recovery import latest_session,job_key,start_marker,write_marker
    if args.resume_latest:
        args.resume_from=latest_session(settings.run_directory,include_stopped=True)
        if args.resume_from is None:parser.error('No stopped terminal job exists in this run directory')
    saved = resume = None
    if args.resume_from:
        from .recovery import load_saved_slice
        try:
            saved = load_saved_slice(args.resume_from,allow_preview=True)
            resume = saved.retry() if args.through_instruction is None else saved.at(args.through_instruction)
        except Exception as exc:
            parser.error(str(exc))
        machine = saved.machine
        settings = saved.settings.model_copy(update={"run_directory": settings.run_directory, "output_directory": settings.output_directory, "performance_profiling": settings.performance_profiling})
        settings.record_state=True
    if args.override_quality_limit is not None:
        print('[settings] Legacy quality-limit option ignored: posture angles are unrestricted.',flush=True)
    if args.disable_live_slicing_vis:
        settings.visual_enabled = False
    last_progress=time.monotonic()
    def progress(event):
        nonlocal last_progress
        if event["stage"] in ("chunks", "strategy", "rotation_field", "field_shell_begin", "deformation", "complete", "failure", "fallback"):
            print(f"[{event['stage']}] {event['message']}", flush=True)
            last_progress=time.monotonic()
        elif args.progress_interval and time.monotonic()-last_progress>=args.progress_interval:
            context=event.get('context',{});data=event.get('data',{})
            layer=context.get('layer',data.get('layer'))
            location=context.get('chunk',data.get('chunk',''))
            if layer is not None and layer>=0:location+=f' layer {layer+1}'
            if context.get('instruction') is not None:location+=f" command {context['instruction']:,}"
            print(f"[progress] {location.strip()} | {event['message']}",flush=True)
            last_progress=time.monotonic()
    # Chunk-boundary GUI animation suppression must not hide terminal status.
    audit = Audit(settings, callback=progress,defer_visual_callbacks=False, background=True, callback_mode="progress", progress_interval=args.progress_interval)
    document = plan = marker = None
    terminal_status='failed'
    outcome_detail = ""
    try:
        if saved is not None:
            document = saved.document
        elif args.demo:
            from .examples import demo_mesh
            mesh = demo_mesh(args.demo)
            document = Document(mesh, f"Example - {args.demo}", hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest(), np.zeros(3))
        elif args.model:
            document = load_document(args.model, args.scale, audit=audit)
        else:
            parser.error("--headless requires a model, --demo or --resume-from")
        selected_chunks=args.test_chunks.split(',') if args.test_chunks else (saved.selected_chunks if saved else None)
        key=job_key(document,machine,settings,selected_chunks)
        if saved is None and not args.fresh and not args.list_chunks:
            interrupted=latest_session(settings.run_directory,key)
            if interrupted is not None:
                from .recovery import load_saved_slice
                saved=load_saved_slice(interrupted,allow_preview=True);resume=saved.retry()
                document,machine=saved.document,saved.machine
                print(f'[resume] Recovering {interrupted} at command {len(resume.instructions):,}',flush=True)
        # The selected ResumePoint owns its exact retained instructions and
        # material. Release the archive-wide checkpoint/seek index before
        # planning; it is no longer needed by the headless runner.
        saved = None
        if resume is not None and resume.discarded_failed_suffix:
            print(f'[resume] Replanning {resume.discarded_failed_suffix:,} unfinished virtual command(s) after exact source-edge checkpoint {len(resume.instructions):,} ({resume.failure_code}). The original log is unchanged.',flush=True)
        marker=start_marker(audit.directory,key,selected_chunks,resume.source if resume else None)
        print(f'[run] Diagnostics: {audit.directory}',flush=True)
        if args.list_chunks:
            from .chunks import decompose
            from .preparation import certify_chunks
            from .audit import json_value
            chunks = decompose(document.mesh, settings, audit)
            print(json.dumps(json_value(certify_chunks(chunks, document.mesh, settings, audit)), indent=2))
            audit.close()
            terminal_status='complete'
            return 0
        meshes = resume.component_meshes if resume else None
        plan = Planner(document, machine, settings, audit, meshes).run(selected_chunks,
                                                                       resume=resume, output=args.output)
        audit.close()
        print(json.dumps(plan.stats, indent=2))
        terminal_status='complete'
        return 0
    except KeyboardInterrupt:
        terminal_status='interrupted'
        audit.emit('interrupted','Terminal interruption saved; rerun the command to recover the last committed boundary')
        print(f'Interrupted. Recovery log: {audit.state_path}',file=sys.stderr,flush=True)
        return 130
    except Exception as exc:
        outcome_detail = _failure_summary(exc)
        if not getattr(exc, "_sn_slicer_logged", False):
            audit.failure(exc)
        print(f"Error: {outcome_detail}\nDiagnostics: {audit.directory}", file=sys.stderr)
        return 1
    finally:
        try:audit.close()
        except OSError as exc:
            terminal_status='failed'
            outcome_detail=outcome_detail or str(exc)
            print(f'Could not finish writing diagnostics: {exc}',file=sys.stderr)
        if marker is not None:
            marker['status']=terminal_status;write_marker(audit.directory,marker)
        if document is not None and settings.record_replay:
            try:
                save_replay(audit.directory/("session.snreplay" if plan else "partial.snreplay"), document, machine, settings, audit.events_path, plan, state_path=audit.state_path)
            except Exception as exc:
                print(f"Could not save replay: {exc}", file=sys.stderr)
        if sys.platform == "win32":
            try:
                operation = "Chunk analysis" if args.list_chunks else "Chunk test" if args.test_chunks or getattr(plan, "preview", False) else "Build"
                outcome = {"complete": "succeeded" if operation == "Build" else "finished",
                           "interrupted": "interrupted", "failed": "failed"}[terminal_status]
                model = document.source if document is not None else args.model or args.demo or args.resume_from or ""
                detail = outcome_detail or (f"{len(plan.instructions):,} instructions" if plan is not None else "")
                _post_terminal_notification(f"{operation} {outcome}", f"{Path(model).name}\n{detail}".strip(), failed=terminal_status == "failed")
            except Exception as exc:
                print(f"Could not display the build notification: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
