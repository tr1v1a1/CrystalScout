"""Domain restriction of a nonnegative mixture. Preserve stored corrected energies."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import gzip
import math
import pickle
from functools import lru_cache

from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram, PDEntry


# ===========================================================
#                       Restricted Phase
# ===========================================================
class RestrictedPhase(PatchedPhaseDiagram):
    """将相图查询限制在目标元素体系内。"""
    def __init__(self, pack):
        """Initialize RestrictedPhase state and dependencies."""
        self.allowed = frozenset(pack["domain"])
        self.covered = pack["spaces"]
        table = pack["table"]
        needed = set(pack["q"]) | set(pack["stable"])
        entries = {i: PDEntry(*table[i]) for i in needed}
        self.qhull_entries = tuple(entries[i] for i in pack["q"])
        self._qhull_spaces = tuple(frozenset(e.elements) for e in self.qhull_entries)
        self._stable_entries = tuple(entries[i] for i in pack["stable"])
        self._stable_spaces = tuple(frozenset(e.elements) for e in self._stable_entries)
        self.el_refs = {
            e.elements[0]: e for e in self._stable_entries if len(e.elements) == 1
        }
        self.build_patch = lru_cache(maxsize=16)(self._get_pd_patch_for_space)

    def get_pd_for_entry(self, entry):
        """查询条目对应的相图。"""
        space = frozenset(entry.elements)
        if not any(set(x.symbol for x in space) <= parent for parent in self.covered):
            raise ValueError("Original patched hull uses SLSQP for this space")
        return self.build_patch(space)[1]


# ===========================================================
#                      Domain Calculator
# ===========================================================
class DomainCalculator:
    """在限定的化学空间内评估分解能。"""
    def __init__(self, path):
        """Initialize DomainCalculator state and dependencies."""
        from importlib.util import module_from_spec, spec_from_file_location

        from physics.assets import EVALUATOR

        spec = spec_from_file_location(
            "plana_official_hull", EVALUATOR / "utils/e_hull_calculator.py"
        )
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        self.original = module.EHullCalculator.__new__(module.EHullCalculator)
        with gzip.open(path, "rb") as f:
            self.ppd_mp = RestrictedPhase(pickle.load(f))
        self.original.ppd_mp = self.ppd_mp

    def get_e_hull(self, rows):
        """计算相对凸包的能量差。"""
        for r in rows:
            if (
                not set(e.symbol for e in r["structure"].composition.elements)
                <= self.ppd_mp.allowed
            ):
                raise ValueError("Composition outside approved phase domain")
            if not math.isfinite(r["energy"]):
                raise ValueError("Non-finite input energy")
        try:
            return self.original.get_e_hull(rows)
        except (OSError, pickle.PickleError) as exc:
            from physics.relaxation_guard import InfrastructureError

            raise InfrastructureError(
                "Local phase I/O or serialization failed"
            ) from exc


@lru_cache(maxsize=2)
def restricted(pack):
    """构建给定元素体系的受限相图。"""
    return DomainCalculator(pack)
