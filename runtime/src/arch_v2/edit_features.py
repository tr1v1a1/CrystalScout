"""Rank theoretical edits before lazy validation and the three visible menu quotas."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from functools import lru_cache
from math import isfinite

from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Element


# ===========================================================
#             Element Properties and Edit Features
# ===========================================================
@lru_cache(None)
def props(symbol):
    """读取构造替位描述符所需的元素属性。"""
    e = Element(symbol)
    val = e.Z - 54 if e.is_lanthanoid else e.group if e.group <= 12 else e.group - 10
    return (
        e.Z,
        float(covalent_radii[atomic_numbers[symbol]]),
        e.X,
        set(e.common_oxidation_states),
        val,
    )


def descriptor(a, n, z):
    """计算编辑前后用于候选排序的特征。"""
    cost_radius = cost_x = bad_val = changed = dz = dv = 0
    for edit in a["edits"]:
        m = len(edit["sites"])
        za, ra, xa, oa, va = props(edit["from"])
        zb, rb, xb, ob, vb = props(edit["to"])
        cost_radius += m * abs(rb - ra) / ra
        cost_x += m * (abs(xa - xb) if isfinite(xa) and isfinite(xb) else 2)
        bad_val += m * int(not oa.intersection(ob))
        changed += m
        dz += m * (zb - za)
        dv += m * (vb - va)
    feature = [
        round(cost_radius / changed, 4),
        round(cost_x / changed, 4),
        round(bad_val / changed, 4),
        int(dv % 2 != 0),
        round(z + dz / n, 3),
        round(changed / n, 4),
    ]
    radius, x, ox, odd, zmean, fraction = feature
    return (
        radius + 0.25 * x + 0.25 * ox + 0.12 * odd - 0.001 * zmean + 0.1 * fraction,
        feature,
    )
