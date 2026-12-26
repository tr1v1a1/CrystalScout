"""Keep the legacy import path bound to agent.slate_features."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import slate_features as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
