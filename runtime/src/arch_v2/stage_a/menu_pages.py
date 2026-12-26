"""Keep the legacy import path bound to agent.menu_pages."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import menu_pages as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
