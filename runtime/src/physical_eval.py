"""Keep the legacy import path bound to physics.relaxation."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import relaxation as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
