"""Keep the legacy import path bound to agent.seed_runner."""


# ===========================================================
#                           Imports
# ===========================================================
import sys

from agent import seed_runner as _implementation


# ===========================================================
#                     Module Compatibility
# ===========================================================
if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
