"""Keep the legacy import path bound to memory.paths."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import paths as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
