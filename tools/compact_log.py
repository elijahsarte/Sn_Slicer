"""Losslessly convert a diagnostic log; leave its source unchanged."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sn_slicer.snapshot import compact_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sn Slicer log-language conversion")
    parser.add_argument("source"); parser.add_argument("target")
    args = parser.parse_args()
    result = compact_log(args.source, args.target, progress=lambda n,total: print(f"{n:,}/{total:,} evaluations", flush=True))
    print(f"Saved {result}: {result.stat().st_size:,} bytes; original retained.")
