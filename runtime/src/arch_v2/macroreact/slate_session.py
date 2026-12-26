"""Keep the legacy import path bound to llm.slate_session."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from llm import slate_session as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
