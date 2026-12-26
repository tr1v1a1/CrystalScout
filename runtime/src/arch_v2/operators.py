"""Keep the legacy import path bound to physics.operators."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import operators as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
