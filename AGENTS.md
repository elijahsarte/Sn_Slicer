# Workspace rules

- Never access, traverse, modify or run anything in `Old`.
- Keep `main.ipynb` unchanged. Attribute every extraction/adaptation in source
  comments with its original cell and line locations. Keep those citations out
  of the graphical interface; use the presentation filter for GUI diagnostics.
- For every change to core slicing (decomposition, fields, conventional paths,
  kinematics, routing, material support, collision, simulation or recovery),
  update `docs/CORE_ALGORITHM_CHANGES.md`. Describe the previous behavior,
  exact new mathematics/decisions, affected files, validation, and remaining
  limitations. Update the revision/identifiers in `sn_slicer/algorithm.py`.
- Do not label a geometry-preparation/search failure as proof that the machine
  cannot print a model. Distinguish geometry, IK, collision, material support and
  bounded-search failures; never bypass those checks to obtain a complete job.
- Preserve original runs. Put investigations and reproduced runs in `artifacts`.
- When resuming slicing work, check `runs` and the investigation directories
  under `artifacts` for the latest run status, exported jobs and validation
  reports. A run may have finished between chats. Continue from its verified
  outcome or recoverable checkpoint before launching a duplicate.

- Core algorithms, speedups, caches and mathematical shortcuts must support arbitrary
  machine topologies: any axis count/order, user-defined translation/rotation
  transforms and expressions, component chains, bed/tool connections and
  independent attachments. Derive safe optimizations dynamically from the actual
  machine definition; never add a special-case fix solely for one machine.
  Retain conservative general fallbacks and physical/quality validations.
