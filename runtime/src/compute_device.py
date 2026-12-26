"""Keep the legacy import path bound to physics.device."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import device as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
