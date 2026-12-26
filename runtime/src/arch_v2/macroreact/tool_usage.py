"""Keep the legacy import path bound to tools.usage."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools import usage as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
