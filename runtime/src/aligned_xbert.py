"""Keep the legacy import path bound to physics.evaluation.xbert."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import xbert as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
