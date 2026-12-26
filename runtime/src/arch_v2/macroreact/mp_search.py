"""Keep the legacy import path bound to physics.mp_reference."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import mp_reference as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
