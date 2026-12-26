"""Keep the legacy import path bound to llm.transport."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from llm import transport as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
