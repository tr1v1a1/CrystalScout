"""Keep the legacy import path bound to agent.slate_guard."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import slate_guard as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
