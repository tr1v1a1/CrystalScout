"""Keep the legacy import path bound to physics.edit_geometry."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import edit_geometry as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
