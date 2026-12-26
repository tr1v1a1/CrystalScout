"""Keep the legacy import path bound to tools.compiler.protocol."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools.compiler import protocol as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
