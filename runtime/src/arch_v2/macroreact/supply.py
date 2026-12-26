"""Keep the legacy import path bound to tools.supply."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools import supply as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
