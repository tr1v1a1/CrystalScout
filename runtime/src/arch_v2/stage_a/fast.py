"""Keep the legacy import path bound to agent.selection."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import selection as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
