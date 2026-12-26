"""Keep the legacy import path bound to tools.compiler.recipe."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from tools.compiler import recipe as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
