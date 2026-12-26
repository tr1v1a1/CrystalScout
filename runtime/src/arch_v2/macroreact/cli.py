"""Keep the legacy import path bound to agent.cli."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import cli as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
