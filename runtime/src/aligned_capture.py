"""Keep the legacy import path bound to physics.evaluation.capture."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from physics.evaluation import capture as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
