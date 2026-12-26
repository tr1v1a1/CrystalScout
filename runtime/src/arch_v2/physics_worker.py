"""Keep the legacy import path bound to physics.worker."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import worker as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
