"""Keep the legacy import path bound to physics.screen."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import screen as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
