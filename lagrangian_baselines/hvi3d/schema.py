"""Shared field names and channel layout for canonical HVI3D states."""

FIELD_SPECS = (
    ("pos", "position", 3),
    ("vel", "velocity", 3),
    ("density", "density", 1),
    ("energy", "energy", 1),
    ("stressd", "stressd", 6),
    ("eps_equiv", "eps_equiv", 1),
    ("damage", "damage", 1),
)
FIELD_NAMES = tuple(name for name, _, _ in FIELD_SPECS)
FIELD_WIDTHS = tuple(width for _, _, width in FIELD_SPECS)
STATE_WIDTH = sum(FIELD_WIDTHS)
