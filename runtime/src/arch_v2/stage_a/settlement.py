"""Keep the legacy import path bound to physics.evaluation.settlement."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import settlement as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
