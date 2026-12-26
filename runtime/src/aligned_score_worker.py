"""Keep the legacy import path bound to physics.evaluation.v5."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import v5 as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
