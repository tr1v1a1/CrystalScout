"""Geometry and resource limits for variable-cell relaxation."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import math
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from memory.resource_guard import ResourceStop, memory_sample


# ===========================================================
#                          Quarantine
# ===========================================================
class Quarantine(ResourceStop):
    """标记需要隔离的结构。"""
    def __init__(self, reason):
        """Initialize Quarantine state and dependencies."""
        super().__init__(reason)
        self.reason = reason


# ===========================================================
#              Infrastructure and Geometry Checks
# ===========================================================
class InfrastructureError(BaseException):
    """区分执行环境故障与结构本身的失败。"""
    pass


def geometry(cell):
    """在邻居搜索的内存限制内估计最小间距和图规模。"""
    radii = np.asarray(
        [
            max(covalent_radii[atomic_numbers[e.symbol]] for e in site.species)
            for site in cell
        ]
    )
    reach = 6.0
    while True:
        bounds = cell.lattice.reciprocal_lattice_crystallographic.abc
        if (
            math.prod(2 * math.ceil(1 + reach * x) + 1 for x in bounds) * len(cell) ** 2
            > 60_000_000
        ):
            raise Quarantine("memory")
        i, j, _, d = cell.get_neighbor_list(reach)
        if len(d):
            ratio = float(np.min(d / (radii[i] + radii[j])))
            if reach >= ratio * 2 * max(radii):
                break
            reach = max(reach * 1.01, ratio * 2 * max(radii))
        else:
            reach *= 2
    k = np.bincount(i[d <= 3], minlength=len(cell))
    return dict(
        n=len(cell),
        ratio=ratio,
        edges=int(np.count_nonzero(d <= 6)),
        angles=int(np.sum(k * (k - 1))),
    )


@contextmanager
def guard(policy, trace):
    """检查弛豫过程的资源限制。"""
    if not 0 < policy["soft_bytes"] < policy["hard_bytes"]:
        raise ValueError("Soft memory limit must be below hard limit")
    from chgnet.graph import CrystalGraphConverter

    original = CrystalGraphConverter.forward

    def forward(self, cell, *args, **kwargs):
        """转发受保护的模型调用。"""
        m = memory_sample()
        if max(m.values()) >= policy["soft_bytes"]:
            raise Quarantine("memory")
        g = geometry(cell)
        trace({**g, **m})
        if g["ratio"] < policy["tau"]:
            raise Quarantine("collapse")
        if g["angles"] > policy["angles"] or g["edges"] > policy["edges"]:
            raise Quarantine("memory")
        return original(self, cell, *args, **kwargs)

    with patch.object(CrystalGraphConverter, "forward", forward):
        yield
