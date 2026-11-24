"""Conservative live-edit policy for a slice with already committed instructions.

Editable values are applied by the slicer worker at its next audit checkpoint.
Other settings may change geometry, machine or collision state and are fixed
for the lifetime of a slicing run.  Never rewrite a committed instruction.
"""

# These affect only commands not yet generated.  Do not add geometry, support,
# machine, routing, or shortcut-certificate-version settings to this list.
LIVE_SLICING_OPTIONS = frozenset({"fast_slicing", "print_speed", "travel_speed"})


def validate_live_change(settings, name, value):
    from .config import Settings
    if name not in LIVE_SLICING_OPTIONS:
        raise ValueError(f"{name!r} cannot change after slicing begins")
    # A parallel worker may already have calculated and timestamped a whole
    # joint program. Changing timing mid-run would make that saved archive
    # disagree with the requested speed; such options must be greyed out.
    if settings.parallel_slicing and name in {'print_speed', 'travel_speed'}:
        raise ValueError('Motion speeds are locked while preplanned parallel instructions may be in flight')
    return Settings.model_validate({**settings.model_dump(), name: value})
