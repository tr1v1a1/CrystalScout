"""Keep the legacy import path bound to tools.registry."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools import registry as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
