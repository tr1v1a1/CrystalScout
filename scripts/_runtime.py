"""Expose this checkout's runtime to direct script entry points and tests without an installed package."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import sys
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "scripts", ROOT / "runtime/src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
