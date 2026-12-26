"""Keep the legacy import path bound to physics.periodic."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import periodic as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
