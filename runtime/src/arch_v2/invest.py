"""Keep the legacy import path bound to physics.evaluation.high_confidence."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import high_confidence as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
