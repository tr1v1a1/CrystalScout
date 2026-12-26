"""Use a single development bundle, separate from generated indexes and runs."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from agent.cli import FILES, library_paths
from physics.assets import BENCH, RES


# ===========================================================
#                 Configuration and Constants
# ===========================================================
DATA_DIR, CACHE_DIR = library_paths(BENCH, RES)
PREPARE = "bash generate.sh --prepare"


# ===========================================================
#               Resource Paths and Bundle Checks
# ===========================================================
def data_file(name):
    """在已配置的数据目录中解析指定文件。"""
    if name not in FILES:
        raise ValueError("Unknown development asset")
    return DATA_DIR / name


def require_bundle():
    """检查当前模式所需的数据文件是否齐全。"""
    missing = [name for name in FILES if not data_file(name).is_file()]
    if missing:
        raise ValueError(
            f"Missing development assets: {', '.join(missing)}. "
            "Set DEVELOPMENT_DIR to the complete local bundle."
        )
