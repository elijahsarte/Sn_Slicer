"""Process-wide diagnostics complementing per-evaluation run journals."""
import atexit
import faulthandler
import json
import os
import platform
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

_stream = None


def install_crash_handler():
    global _stream
    if _stream is not None:
        return
    directory = Path("runs").resolve()/"crashes"
    if any(part.casefold() == "old" for part in directory.parts):
        raise ValueError("Old directory is excluded")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    _stream = (directory/(stamp+".log")).open("a", encoding="utf-8", buffering=1)
    _stream.write(json.dumps({"python": sys.version, "platform": platform.platform(), "started_utc": stamp})+"\n")
    faulthandler.enable(file=_stream, all_threads=True)
    if os.environ.get('SN_SLICER_DEBUG_STACK_SECONDS'):
        faulthandler.dump_traceback_later(float(os.environ['SN_SLICER_DEBUG_STACK_SECONDS']),
                                        repeat=True, file=_stream)
    original = sys.excepthook
    def hook(kind, value, tb):
        _stream.write("\nUNHANDLED PYTHON EXCEPTION\n")
        traceback.print_exception(kind, value, tb, file=_stream)
        _stream.flush()
        original(kind, value, tb)
    sys.excepthook = hook
    threading.excepthook = lambda args: hook(args.exc_type, args.exc_value, args.exc_traceback)
    atexit.register(_stream.flush)
