"""Keep the legacy import path bound to physics.descriptors."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import descriptors as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
