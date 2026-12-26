"""Keep the legacy import path bound to physics.profile."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import profile as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
