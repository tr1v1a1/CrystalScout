"""Keep the legacy import path bound to memory.frontier."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import frontier as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
