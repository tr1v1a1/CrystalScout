"""Keep the legacy import path bound to physics.common."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import common as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
