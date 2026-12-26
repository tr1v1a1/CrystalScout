"""先按组分索引，再按近似几何排序，最终仍由同一 StructureMatcher 判定。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import defaultdict

from physics.assets import RULES, analyzer
from physics.structures import make_matcher


# ===========================================================
#                Lazy Menu and Bucket Matching
# ===========================================================
class LazyMenuAndBucketMatcher:
    """按配方索引已登记几何，并以精确结构匹配复核。"""

    def __init__(self, tolerance=0.2):
        """初始化原有元素比较器及用于排序的体积相对偏差。"""
        self.matcher = make_matcher(RULES["matcher"])
        self.tolerance = tolerance
        self.buckets = defaultdict(list)

    def add(self, key, cell, sg=None):
        """登记结构快照与已知空间群。"""
        if sg is None:
            sg = self.spacegroup(cell)
        self.buckets[cell.composition.reduced_formula].append(
            (key, cell.copy(), sg, cell.volume / len(cell))
        )

    def matches(self, cell, sg=None, first_only=False):
        """同组分全部用精确匹配复核；空间群或体积偏离不能排除容差匹配。"""
        options = self.buckets.get(cell.composition.reduced_formula, ())
        if not options:
            return []
        if sg is None and any(option[2] is not None for option in options):
            sg = self.spacegroup(cell)
        volume = cell.volume / len(cell)
        ranked = sorted(
            enumerate(options),
            key=lambda pair: (
                pair[1][2] != sg,
                abs(pair[1][3] / volume - 1) > self.tolerance,
            ),
        )
        hits = []
        for i, (key, other, _, _) in ranked:
            if self.matcher.fit(cell, other):
                hits.append((i, key))
                if first_only:
                    break
        return [key for _, key in sorted(hits)]

    @staticmethod
    def spacegroup(cell):
        """排序特征计算失败时保留未知，继续全组分匹配。"""
        from pymatgen.symmetry.analyzer import SymmetryUndeterminedError

        try:
            return analyzer(cell).get_space_group_number()
        except (SymmetryUndeterminedError, ValueError):
            return None
