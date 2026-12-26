"""Keep the legacy import path bound to physics.diagnostics."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics import diagnostics as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
