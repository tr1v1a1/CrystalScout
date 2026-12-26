"""Deterministic composition, valence, filling and geometry descriptors."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from functools import lru_cache

import numpy as np
import spglib
from pymatgen.core import Element


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ANIONS = set("O S Se Te N P As F Cl Br I".split())


# ===========================================================
#          Element Properties and Structure Features
# ===========================================================
@lru_cache(None)
def element(symbol):
    """查询元素特征。"""
    e = Element(symbol)
    states = e.full_electronic_structure
    n = e.row
    val = [
        sum(count for shell, orb, count in states if orb == o and shell == n - offset)
        for o, offset in (("s", 0), ("p", 0), ("d", 1), ("f", 2))
    ]
    rad = e.atomic_radius or e.atomic_radius_calculated
    return e, float(e.X), float(rad) if rad else np.nan, np.array(val, dtype=float)


@lru_cache(maxsize=32768)
def balanced(stoich, wide=False):
    """One nonzero integer oxidation state per element, less electronegative species positive."""
    ordered = sorted(
        ((element(name)[1], num, element(name)[0]) for name, num in stoich),
        key=lambda t: t[0],
    )
    for split in range(1, len(ordered)):
        if not ordered[split - 1][0] < ordered[split][0]:
            continue
        charges = {0}
        for i, (_, n, e) in enumerate(ordered):
            states = e.oxidation_states if wide else e.common_oxidation_states
            shifts = {n * int(z) for z in states if (z > 0 if i < split else z < 0)}
            charges = {old + dz for old in charges for dz in shifts}
            if not charges:
                break
        if 0 in charges:
            return True
    return False


@lru_cache(maxsize=32768)
def chemistry(stoich):
    """计算组成相关的特征。"""
    symbols = [s for s, _ in stoich]
    weights = np.array([n for _, n in stoich], float)
    weights /= weights.sum()
    es, x, r, val = zip(*(element(s) for s in symbols))
    x = np.asarray(x)
    r = np.asarray(r)

    def weighted(v):
        """计算加权统计量。"""
        ok = np.isfinite(v)
        return float(np.average(v[ok], weights=weights[ok])) if ok.any() else np.nan

    def delta(v):
        """计算编辑前后的特征差值。"""
        v = v[np.isfinite(v)]
        return float(np.ptp(v)) if len(v) else np.nan

    mean = weighted(x)
    v = weights @ np.asarray(val)
    frac = v / max(v.sum(), 1.0)
    out = [
        np.nanmin(x),
        np.nanmax(x),
        delta(x),
        mean,
        weighted((x - mean) ** 2),
        delta(r),
        weighted(r),
    ]
    for group in range(1, 19):
        out.append(sum(w for w, e in zip(weights, es) if e.group == group))
    out.extend(
        [
            sum(w for w, s in zip(weights, symbols) if s in ANIONS),
            sum(w for w, e in zip(weights, es) if e.block == "d"),
            sum(w for w, e in zip(weights, es) if e.group == 1 and e.symbol != "H"),
            sum(w for w, e in zip(weights, es) if e.group == 2),
            sum(
                w
                for w, e in zip(weights, es)
                if e.is_lanthanoid or e.symbol in ("Sc", "Y")
            ),
        ]
    )
    out.extend([v.sum(), *frac, balanced(stoich), balanced(stoich, True)])
    return out


def geometry(cell, dataset=None):
    """计算用于结构描述的几何特征。"""
    numbers = np.fromiter((s.specie.Z for s in cell), dtype=int)
    if dataset is None:
        dataset = spglib.get_symmetry_dataset(
            (cell.lattice.matrix, cell.frac_coords, numbers),
            symprec=0.10,
            angle_tolerance=5,
        )
    if dataset is None:
        raise ValueError("No symmetry dataset")
    _, ids = np.unique(dataset.mapping_to_primitive, return_index=True)
    sg = dataset.number
    return [
        int(numbers[ids].sum() % 2),
        sg,
        int(np.searchsorted([2, 15, 74, 142, 167, 194], sg, side="left") + 1),
        int(np.any(np.all(dataset.rotations == -np.eye(3, dtype=int), axis=(1, 2)))),
        cell.volume / len(cell),
        len(ids),
        len(set(dataset.equivalent_atoms)),
    ]


def features(cell, dataset=None):
    """计算候选结构的特征。"""
    amounts = cell.composition.get_el_amt_dict()
    assert all(float(v).is_integer() for v in amounts.values())
    divisor = int(np.gcd.reduce([int(v) for v in amounts.values()]))
    stoich = tuple(sorted((s, int(v) // divisor) for s, v in amounts.items()))
    return [*chemistry(stoich), *geometry(cell, dataset)]
