"""Keep the legacy import path bound to agent.diagnostics."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import diagnostics as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
