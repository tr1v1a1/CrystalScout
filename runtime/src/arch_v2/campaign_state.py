"""Keep the legacy import path bound to memory.campaign_state."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from memory import campaign_state as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
