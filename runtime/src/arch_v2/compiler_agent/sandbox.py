"""Keep the legacy import path bound to tools.compiler.sandbox."""


# ===========================================================
#                           Imports
# ===========================================================
import sys
from pathlib import Path
from runpy import run_path


# ===========================================================
#                Isolated Predicate Entry Point
# ===========================================================
if __name__ == "__main__":
    run_path(str(Path(__file__).resolve().parents[2] / "tools/compiler/sandbox.py"), run_name="__main__")
else:
    from tools.compiler import sandbox as _implementation

    sys.modules[__name__] = _implementation
