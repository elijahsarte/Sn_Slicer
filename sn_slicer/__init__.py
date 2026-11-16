"""Sn Slicer hybrid multi-axis slicer. All dimensions are millimetres/degrees."""

import os
import sys

# Applies after the first package import. Source entry points should start
# Python with -B (launch.py sets this before importing the package).
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# Many small 3-D solves run alongside Qt. Large BLAS thread pools waste memory
# and compete with the renderer on modest computers. Respect explicit choices.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VTK_SMP_MAX_THREADS", "2")
__version__ = "0.3.0"
