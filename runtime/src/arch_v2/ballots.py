"""Keep the legacy import path bound to llm.ballots."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from llm import ballots as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
sys.modules[__name__] = _implementation
