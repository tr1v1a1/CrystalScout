"""Registered generation inputs and per-site moment inference."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from physics.assets import RUNTIME


# ===========================================================
#                 Configuration and Constants
# ===========================================================
DATA = RUNTIME / "data/stage_a"


# ===========================================================
#                    Site Magnetic Moments
# ===========================================================
def moments(model, cell):
    """返回模型预测和所有位点中最大的磁矩绝对值，单位为 μB。"""
    import numpy as np

    out = model.predict_structure(cell, task="em")
    m = np.asarray(out["m"], dtype=float)
    if m.shape != (len(cell),) or not np.isfinite(m).all():
        raise ValueError("Invalid per-site moment prediction")
    return out, float(abs(m).max())
