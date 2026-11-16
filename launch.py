"""Launch Sn Slicer with the Python environment selected by the caller."""
import os
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if sys.stdout is not None:
        print(f"Starting Sn Slicer with Python {sys.version.split()[0]}...", flush=True)
    from sn_slicer.__main__ import main

    raise SystemExit(main())
