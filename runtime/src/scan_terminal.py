"""Keep the legacy import path bound to physics.evaluation.rescore."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import rescore as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
