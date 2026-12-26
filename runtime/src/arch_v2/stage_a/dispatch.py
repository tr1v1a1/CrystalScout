"""Keep the legacy import path bound to agent.dispatch."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import dispatch as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
