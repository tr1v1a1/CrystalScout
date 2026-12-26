"""Keep the legacy import path bound to agent.edit_menu."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import edit_menu as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
