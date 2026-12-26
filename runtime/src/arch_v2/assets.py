"""Keep the legacy import path bound to physics.assets."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import assets as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
