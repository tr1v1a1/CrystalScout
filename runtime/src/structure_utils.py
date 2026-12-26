"""Keep the legacy import path bound to physics.structures."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import structures as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
