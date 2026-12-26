"""Keep the legacy import path bound to agent.campaign."""


# ===========================================================
#                           Imports
# ===========================================================
import sys


# ===========================================================
#                     Campaign Entry Point
# ===========================================================
if __name__ == "__main__":
    from agent.cli import main

    main()
else:
    from agent import campaign as _implementation

    sys.modules[__name__] = _implementation
