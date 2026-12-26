"""Keep the legacy import path bound to physics.evaluation.metrics."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import metrics as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
