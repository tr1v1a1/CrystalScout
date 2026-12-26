"""Keep the legacy import path bound to memory.library."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import library as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
