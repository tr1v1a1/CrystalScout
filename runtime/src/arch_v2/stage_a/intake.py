"""Keep the legacy import path bound to memory.intake."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import intake as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
