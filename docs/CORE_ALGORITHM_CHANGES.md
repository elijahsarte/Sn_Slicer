# Core algorithm change log

## 2026-11-17.78 — Hollow shell geometry

Previous: source mesh sections were filled with the configured sparse infill and
solid layers, but did not contain an explicit interior cavity.

New: for each exact source section A(z), the internal cavity is defined by
`C(z) = buffer(A(z), -2*walls*line_width) ∩ A(z-cap_height) ∩ A(z+cap_height)`,
with `cap_height = max(1, solid_layers)*layer_height`. The slicer prepares
`A(z) \ C(z)` as the material to print, depositing all material remaining in
that mathematical shell, independent of sparse infill. Existing holes, complex
contours and closed horizontal roofs/floors are retained. The same section
operations apply before any arbitrary-axis tool-pose search or curved-field
mapping. Virtual chunk top/bottom cut faces are not treated as exposed lids.

Modified: `sn_slicer/config.py`, `sidebar_controls.py`, `dialogs.py`, `gui.py`,
`conventional.py`, `preparation.py`, `hollow.py`, `recovery.py`, `export.py`,
`algorithm.py` and tests.

Validation: settings serialization, polygon shell geometry, planar cylinder
roof/floor/middle layer output, non-hollow compatibility, and compilation.

Limitations: wall thickness is defined in slice-plane XY, while roof thickness
is defined along the chunk's local build Z. It is therefore an anisotropic
shell, not a uniform Euclidean-distance 3D solid offset. Cross-field and
chunk-join surfaces depend on their original local section frames. Overwide
unsupported roofs must still pass actual support and bridge checks.
