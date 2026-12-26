"""Keep the legacy import path bound to physics.evaluation.terminal."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import terminal as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
