"""Keep the legacy import path bound to agent.batch_control."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import batch_control as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
