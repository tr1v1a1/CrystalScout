"""Keep the legacy import path bound to memory.resource_guard."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import resource_guard as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
