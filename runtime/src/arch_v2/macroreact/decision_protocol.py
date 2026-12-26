"""Keep the legacy import path bound to tools.schemas."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools import schemas as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
