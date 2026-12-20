"""Registered generation inputs and per-site moment inference."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from arch_v2.assets import RUNTIME


# ===========================================================
#                 Configuration and Constants
# ===========================================================
DATA = RUNTIME / "data/stage_a"


# ===========================================================
#                    Statistical Summaries
# ===========================================================
def moments(model, cell):
    """计算样本的统计矩。"""
    import numpy as np

    out = model.predict_structure(cell, task="em")
    m = np.asarray(out["m"], dtype=float)
    if m.shape != (len(cell),) or not np.isfinite(m).all():
        raise ValueError("Invalid per-site moment prediction")
    return out, float(abs(m).max())
