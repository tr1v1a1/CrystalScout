"""Keep the legacy import path bound to tools.decisions."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools import decisions as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
