"""Keep the legacy import path bound to memory.structure_index."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import structure_index as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
