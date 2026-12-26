"""Keep the legacy import path bound to physics.edit_policy."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import edit_policy as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
