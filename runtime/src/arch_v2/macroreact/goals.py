"""Keep the legacy import path bound to tools.compiler.goals."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools.compiler import goals as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
