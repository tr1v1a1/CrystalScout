"""Keep the legacy import path bound to agent.portfolio."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import portfolio as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
