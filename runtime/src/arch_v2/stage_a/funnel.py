"""Keep the legacy import path bound to physics.evaluation.funnel."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import funnel as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
