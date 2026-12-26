"""Keep the legacy import path bound to llm.planner."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from llm import planner as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
