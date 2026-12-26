"""Keep the legacy import path bound to memory.retry."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import retry as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
