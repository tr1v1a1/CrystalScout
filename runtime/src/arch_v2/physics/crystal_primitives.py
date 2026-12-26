"""Keep the legacy import path bound to physics.crystal_primitives."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import crystal_primitives as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
