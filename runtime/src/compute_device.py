"""Select the scientific compute device requested by the caller."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import sys


# ===========================================================
#                        Compute Device
# ===========================================================
def compute_device(requested=None):
    """解析本次计算使用的设备。"""
    import torch

    device = requested or os.environ.get("DEVICE")
    if not device:
        return (
            "cuda" if sys.platform != "darwin" and torch.cuda.is_available() else "cpu"
        )
    if device not in ("cpu", "cuda"):
        raise ValueError("DEVICE must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda requested but CUDA is unavailable")
    return device
