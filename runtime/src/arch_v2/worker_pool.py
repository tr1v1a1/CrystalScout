"""Keep the legacy import path bound to physics.worker_pool."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import worker_pool as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
