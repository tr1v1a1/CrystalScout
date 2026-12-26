"""Keep the legacy import path bound to agent.menus."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import menus as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
