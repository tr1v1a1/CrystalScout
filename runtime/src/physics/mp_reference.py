"""Search-only MP minima and admitted siblings. No novelty or development labels."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import lcm

from pymatgen.core import Composition

from agent.diagnostics import decompose
from memory.library import DOMAIN


# ===========================================================
#                         Composition
# ===========================================================
@lru_cache(65536)
def composition(formula):
    """规范化配方以便在相图中查找。"""
    c = Composition(formula, strict=True)
    return tuple(
        sorted(
            (s, round(float(x), 12)) for s, x in c.fractional_composition.get_el_amt_dict().items()
        )
    )


@lru_cache(8192)
def phase(mix):
    """查询指定组成的相图数据。"""
    parts = {s: Fraction(x).limit_denominator(10000) for s, x in mix}
    denom = lcm(*(p.denominator for p in parts.values()))
    formula = Composition({s: int(x * denom) for s, x in parts.items()}).reduced_formula
    if composition(formula) != mix:
        raise ValueError("Ambiguous phase stoichiometry")
    return Composition(formula).get_el_amt_dict(), formula


# ===========================================================
#                       MP Formula Index
# ===========================================================
class MPFormulas:
    """Membership is MP-only. Live energies are used separately for decompositions."""

    def __init__(self, hull):
        """Initialize MPFormulas state and dependencies."""
        self.hull = hull

    def __contains__(self, formula):
        """检查给定配方是否属于当前集合。"""
        key = composition(formula)
        return key in self.hull.mp.get(tuple(s for s, _ in key), {})

    def phases(self, elements, *, live=True):
        """列出组成体系中可用的相记录。"""
        names = sorted(set(elements))
        if not 1 <= len(names) <= 8:
            raise ValueError("Expected one to eight elements")
        for n in range(1, len(names) + 1):
            for system in combinations(names, n):
                mp = self.hull.mp.get(system, {})
                siblings = self.hull.siblings.get(system, {}) if live else {}
                for key in sorted(mp.keys() | siblings.keys()):
                    counts, formula = phase(key)
                    own = siblings.get(key, float("inf")) < mp.get(key, float("inf"))
                    yield (
                        counts,
                        float(siblings[key] if own else mp[key]),
                        formula,
                        "live" if own else "MP",
                    )

    def floor(self, formula, *, live=True):
        """查询目标配比对应的参考能量下界。"""
        counts = Composition(formula, strict=True).get_el_amt_dict()
        phases = list(self.phases(counts, live=live))
        if not phases:
            raise ValueError("No phase data")
        return decompose(counts, phases)

    def strongest(self, elements, limit=4):
        """Formation energies relative to the lowest unary entries in this live hull."""
        if len(elements) == 1:
            # Unary queries have no compound inside their own subset. Include binaries.
            symbol = next(iter(elements))
            phases = [
                row
                for partner in sorted(DOMAIN - {symbol})
                for row in self.phases((symbol, partner))
            ]
        else:
            phases = list(self.phases(elements))
        unary = {next(iter(c)): e for c, e, _, _ in phases if len(c) == 1}
        rows = []
        for c, e, formula, source in phases:
            if len(c) < 2 or not c.keys() <= unary.keys():
                continue
            formation = e - sum(unary[s] * n for s, n in c.items()) / sum(c.values())
            rows.append((round(formation, 5), formula, source))
        return sorted(rows)[:limit]
