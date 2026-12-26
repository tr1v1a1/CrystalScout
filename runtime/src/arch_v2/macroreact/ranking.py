"""Keep the legacy import path bound to physics.ranking."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import ranking as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
