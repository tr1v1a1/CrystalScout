"""Keep the legacy import path bound to physics.relaxation_guard."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import relaxation_guard as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
