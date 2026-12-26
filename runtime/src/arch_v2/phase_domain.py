"""Keep the legacy import path bound to physics.phase_domain."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import phase_domain as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
