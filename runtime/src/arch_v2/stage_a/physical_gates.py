"""Keep the legacy import path bound to physics.physical_gates."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import physical_gates as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
