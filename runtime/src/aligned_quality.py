"""Keep the legacy import path bound to physics.evaluation.quality."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import quality as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
