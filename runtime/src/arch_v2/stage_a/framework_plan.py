"""Keep the legacy import path bound to memory.reservations."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import reservations as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
