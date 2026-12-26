"""Keep the legacy import path bound to agent.seed_loop."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import seed_loop as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
