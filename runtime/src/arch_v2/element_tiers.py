"""Keep the legacy import path bound to physics.element_domain."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import element_domain as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
