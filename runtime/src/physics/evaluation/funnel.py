"""统计不同物理门槛下的候选留存。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from physics.assets import read
from physics.common import DATA
from physics.diagnostics import exchange_pairs, mixed_orbits
from physics.physical_gates import DynamicJointHull, composition_key


# ===========================================================
#             Linear Programming and Hull Distance
# ===========================================================
def lp_distance(hull, key, energy):
    """通过线性规划计算凸包距离。"""
    syms = tuple(s for s, _ in key)
    _, vectors, energies = hull.surface(syms)
    fractions = np.array([v for _, v in key], float)
    fractions /= fractions.sum()
    res = linprog(
        energies, A_eq=vectors.T, b_eq=fractions, bounds=(0, None), method="highs"
    )
    if (
        not res.success
        or res.status != 0
        or not np.isfinite(res.fun)
        or not np.isfinite(energy)
    ):
        raise ValueError("Invalid LP optimum")
    return float(energy - res.fun)


def count(rows):
    """统计符合条件的条目。"""
    return dict(
        structures=len(rows),
        formulas=len({r["formula"] for r in rows}),
        frameworks=len({r["framework"] for r in rows}),
    )


def pressure_funnels(rows, cells):
    """分阶段汇总候选筛选的损耗。"""
    cal = read(DATA / "pressure_calibration.json")
    pairs = exchange_pairs()
    for row, c in zip(rows, cells, strict=True):
        row["core_pair"] = any(
            set(p) <= set(c.symbol_set)
            for p in (("Hf", "Zr"), ("Pt", "Pd"), ("Ir", "Rh"))
        )
        row["restored_exchange_orbits"] = mixed_orbits(c, pairs)
    result = {}
    for name, offset in (
        ("unshifted", 0.0),
        ("development", cal["dev_eV_atom"]),
        ("historical", cal["historical_eV_atom"]),
    ):
        hull = DynamicJointHull()
        keys = [composition_key(c) for c in cells]
        for key, r in zip(keys, rows, strict=True):
            hull.add(key, r["energy_per_atom"] + offset)
        survivors = []
        sparse_cache = {}
        for key, r in zip(keys, rows, strict=True):
            energy = r["energy_per_atom"] + offset
            ed = lp_distance(hull, key, energy)
            if ed < -1e-7:
                raise ValueError("Candidate below inclusive hull")
            r[name + "_above_hull_eV_atom"] = max(ed, 0.0)
            syms = tuple(s for s, _ in key)
            if syms not in sparse_cache:
                sparse_cache[syms] = sum(
                    len(hull.mp.get(sub, {}))
                    for n in range(2, len(syms) + 1)
                    for sub in combinations(syms, n)
                )
            r["mp_compound_compositions"] = sparse_cache[syms]
            if (
                ed <= 1e-7
                and r["strict"]
                and r["physical_tier"] != "filling_inconsistent_TI"
                and r["low_moment"]
            ):
                survivors.append(r)
        dense = [r for r in survivors if r["mp_compound_compositions"] > 2]
        core = [r for r in dense if not r["core_pair"]]
        remaining = [r for r in core if not r["restored_exchange_orbits"]]
        result[name] = dict(
            offset_eV_atom=offset,
            joint_low=count(survivors),
            dense=count(dense),
            no_core_pair=count(core),
            no_restored_orbit=count(remaining),
        )
    return result
