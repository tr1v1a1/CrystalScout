"""Keep the legacy import path bound to memory.admission."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import admission as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
