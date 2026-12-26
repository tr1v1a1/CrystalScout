"""Element-blind framework admission and signed composition hulls."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from copy import copy
from itertools import combinations

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from physics.assets import analyzer
from physics.common import DATA
from physics.structures import fingerprint


# ===========================================================
#                 Configuration and Constants
# ===========================================================
FRAMEWORK_CAP = 5


PHASE = DATA / "mp_minima.pkl"


# ===========================================================
#            Framework Identification and Capacity
# ===========================================================
class AnonymousFrameworkTracker:
    """First-fit in insertion order, exact number of anonymous primitive sites per bucket."""

    def __init__(self):
        """Initialize AnonymousFrameworkTracker state and dependencies."""
        self.matcher = StructureMatcher(
            ltol=0.15,
            stol=0.20,
            angle_tol=5.0,
            primitive_cell=False,
            scale=True,
            attempt_supercell=False,
        )
        self.reps = defaultdict(list)
        self.counts = Counter()
        self.structures = {}
        self.membership = {}

    def identify(self, cell, insert=False):
        """识别结构对应的骨架。"""
        key = fingerprint(cell)
        if key in self.membership:
            return self.membership[key]
        if key not in self.structures:
            erased = Structure(
                cell.lattice, ["Si"] * len(cell), cell.frac_coords, to_unit_cell=True
            )
            sym = analyzer(erased)
            prim = sym.get_primitive_standard_structure()
            try:
                prim = prim.get_reduced_structure("niggli")
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                prim = prim.copy()
            self.structures[key] = prim
        prim = self.structures[key]
        for ident, other in self.reps[len(prim)]:
            if self.matcher.fit(prim, other):
                self.membership[key] = ident
                return ident
        if not insert:
            return None
        self.reps[len(prim)].append((key, prim))
        self.membership[key] = key
        return key

    def full(self, cell):
        """检查对应的骨架是否已满。"""
        if max(self.counts.values(), default=0) < FRAMEWORK_CAP:
            return False
        return self.counts[self.identify(cell)] >= FRAMEWORK_CAP

    def add(self, cell):
        """更新已接纳的结构记录。"""
        ident = self.identify(cell, True)
        self.counts[ident] += 1
        return ident


# ===========================================================
#             Composition Keys and Admission Rules
# ===========================================================
def composition_key(cell):
    """将组成规范化为可复用的索引键。"""
    return tuple(
        sorted(
            (s, round(float(v), 12))
            for s, v in cell.composition.fractional_composition.get_el_amt_dict().items()
        )
    )


def reject_sibling(mp_ed, live_ed):
    """根据静态和实时分解能判定是否剔除同族候选。"""
    # 实时分解能超上限直接拒绝，否则同时检查绝对值及相对静态值的增量。
    return live_ed > 0.20 or (live_ed > 0.02 and live_ed - mp_ed > 0.02)


# ===========================================================
#            Joint Hull Construction and Distances
# ===========================================================
class DynamicJointHull:
    """Index composition minima by exact element set. Rebuild only chemical subsystems affected by new phases."""

    def __init__(self, minima=None):
        """Initialize DynamicJointHull state and dependencies."""
        if minima is None:
            with PHASE.open("rb") as f:
                minima = pickle.load(f)
        self.mp = defaultdict(dict)
        for k, e in minima.items():
            self.mp[tuple(s for s, _ in k)][k] = e
        self.siblings = defaultdict(dict)
        self.surfaces = {}
        self.lp_fallbacks = 0

    def add(self, key, e):
        """更新同组成的最低能量并使受影响的凸包缓存失效。"""
        if (
            not np.isfinite(e)
            or not key
            or any(not np.isfinite(v) or v <= 0 for _, v in key)
        ):
            raise ValueError("Invalid phase")
        key = tuple((s, round(float(v), 12)) for s, v in key)
        system = tuple(s for s, _ in key)
        group = self.siblings[system]
        if key in group and group[key] <= e:
            return
        group[key] = float(e)
        for syms in list(self.surfaces):
            if set(system) <= set(syms):
                del self.surfaces[syms]

    def surface(self, syms):
        """为指定元素体系构建并缓存下凸包。"""
        if syms in self.surfaces:
            return self.surfaces[syms]
        vals = {}
        for k in range(1, len(syms) + 1):
            for subsystem in combinations(syms, k):
                vals.update(self.mp.get(subsystem, {}))
                for mix, e in self.siblings.get(subsystem, {}).items():
                    # 相同化学计量只保留最低能量，避免重复组成抬高参考面。
                    vals[mix] = min(vals.get(mix, float("inf")), e)
        dim = len(syms)
        comps = np.array([[dict(m).get(s, 0.0) for s in syms] for m in vals])
        eng = np.array(list(vals.values()))
        comps = comps / comps.sum(axis=1, keepdims=True)
        if dim == 1:
            planes = np.array([[eng.min()]])
        elif len(comps) == dim:
            planes = np.linalg.solve(
                np.column_stack((comps[:, :-1], np.ones(len(comps)))), eng
            )[None, :]
        else:
            try:
                eq = ConvexHull(np.column_stack((comps[:, :-1], eng))).equations
                # 能量轴法向分量为负的面构成下凸包，排除近乎垂直的面。
                lower = eq[eq[:, -2] < -1e-10]
                planes = -lower[:, [*range(dim - 1), dim]] / lower[:, -2, None]
                if not len(planes):
                    raise ValueError("Empty lower hull")
            except (ValueError, QhullError):
                planes = None
        self.surfaces[syms] = (planes, comps, eng)
        return self.surfaces[syms]

    def live_distance(self, key, energy, mp_ed):
        """计算纳入已接纳结构后的实时凸包距离。"""
        syms = tuple(s for s, _ in key)
        if not any(
            group in self.siblings
            for n in range(1, len(syms) + 1)
            for group in combinations(syms, n)
        ):
            return mp_ed
        return self.distance(key, energy, mp_ed=mp_ed)

    def distance(self, key, energy, mp_ed=None):
        """计算相对参考体系的距离。"""
        syms = tuple(s for s, _ in key)
        x = np.array([v for _, v in key])
        x = x / x.sum()
        planes, comps, eng = self.surface(syms)
        if planes is not None:
            floor = float(np.max(planes[:, :-1] @ x[:-1] + planes[:, -1]))
        else:
            try:
                opt = linprog(
                    eng, A_eq=comps.T, b_eq=x, bounds=(0, None), method="highs"
                )
                if not opt.success or opt.status != 0 or not np.isfinite(opt.fun):
                    raise ArithmeticError(
                        f"Joint hull optimization failed: {opt.message}"
                    )
                floor = opt.fun
            except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
                if mp_ed is None:
                    raise
                self.lp_fallbacks += 1
                return float(mp_ed)
        if not np.isfinite(energy) or not np.isfinite(floor):
            raise ValueError("Invalid phase distance")
        return float(energy - floor)


# ===========================================================
#                       Provisional Hull
# ===========================================================
def clone_hull(hull: DynamicJointHull) -> DynamicJointHull:
    """Share the immutable MP minima only. A sibling bucket maps tuples to floats."""
    shadow = copy(hull)
    shadow.siblings = defaultdict(
        dict, {system: bucket.copy() for system, bucket in hull.siblings.items()}
    )
    shadow.surfaces = {}
    shadow.lp_fallbacks = 0
    return shadow
