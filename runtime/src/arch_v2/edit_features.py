"""Keep the legacy import path bound to physics.edit_features."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import edit_features as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
