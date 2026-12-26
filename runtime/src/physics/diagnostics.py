"""Final/input graph validity, parity, lineage and anonymous-framework diagnostics."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import spglib
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from physics import element_domain as tiers
from physics.assets import analyzer, read
from physics.assets import save as write
from physics.common import DATA
from physics.element_domain import BAN
from physics.physical_gates import AnonymousFrameworkTracker
from physics.profile import describe
from physics.structures import fingerprint


# ===========================================================
#              Lineage and Framework Diagnostics
# ===========================================================
def condensed(cell):
    """压缩诊断记录。"""
    if not 5.0 <= cell.volume / len(cell) <= 50.0:
        return False
    a, b, _, dist = cell.get_neighbor_list(6.0, numerical_tol=0.0)
    if not np.all(np.bincount(a, minlength=len(cell)) > 0):
        return False
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cell), len(cell)))
    return connected_components(graph, directed=False, return_labels=False) == 1


def odd(cell):
    """判断电子填充的奇偶性。"""
    return bool(
        sum(s.specie.Z for s in analyzer(cell).get_primitive_standard_structure()) % 2
    )


def lineage(cell):
    """追溯候选的亲缘关系。"""
    row = {}
    describe(cell, row)
    return {k: row[k] for k in ("chemsys", "prototype")}


def register_lineages(run, stages):
    """登记已知结构的亲缘关系。"""
    reference = read(DATA / "settlement_holdout_lineages.json")
    summary = {}
    for stage, rows in stages.items():
        out = {"n": len(rows)}
        for k in ("chemsys", "prototype"):
            values = sorted({v[k] for v in rows})
            hits = set(values) & {r[k] for r in reference}
            out[k] = dict(
                values=values,
                overlap=sorted(hits),
                candidate_count=sum(v[k] in hits for v in rows),
                holdout_ids=sorted(r["id"] for r in reference if r[k] in hits),
            )
        summary[stage] = out
    write(run / "generation_lineage.json", summary)
    return {
        k: {f: v[f]["candidate_count"] for f in ("chemsys", "prototype")}
        for k, v in summary.items()
    }


def _component_edges(work):
    """Return a spanning forest for a disjoint subset of the original pair tests."""
    rows, start, stride = work
    matcher = AnonymousFrameworkTracker().matcher
    parent = {i: i for i, _ in rows}

    def find(x):
        """查找当前分组的代表项。"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for k in range(start, len(rows) - 1, stride):
        i, a = rows[k]
        for j, b in rows[k + 1 :]:
            x, y = find(i), find(j)
            if x != y and (matcher.fit(a, b) or matcher.fit(b, a)):
                parent[x] = y
    return [(i, find(i)) for i in parent if i != find(i)]


def _parallel_edges(buckets):
    """检查图中的平行边。"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    work = []
    for rows in buckets.values():
        # Split large buckets across workers without changing a single pair predicate.
        stride = min(12, 1 + len(rows) ** 2 // 1500)
        work.extend((rows, i, stride) for i in range(stride) if i < len(rows) - 1)
    work.sort(key=lambda x: -len(x[0]) ** 2 / x[2])
    if work:
        with ProcessPoolExecutor(
            max_workers=5, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for edges in pool.map(_component_edges, work):
                yield from edges


def frameworks(cells):
    """汇总结构骨架的分布。"""
    from agent import selection

    nominal = AnonymousFrameworkTracker()
    wide = AnonymousFrameworkTracker()
    wide.matcher = StructureMatcher(
        ltol=0.20,
        stol=0.30,
        angle_tol=5.0,
        primitive_cell=False,
        scale=True,
        attempt_supercell=False,
    )
    wide.structures = nominal.structures
    buckets = defaultdict(list)
    for i, c in enumerate(cells):
        nominal.add(c)
        wide.add(c)
        p = nominal.structures[fingerprint(c)]
        buckets[len(p)].append((i, p))
    parent = list(range(len(cells)))

    def find(i):
        """查找当前分组的代表项。"""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if "speed" in selection.flags() and len(cells) >= 250:
        # Connected components of a union equal those of the union of its forests.
        # Both order-dependent first-fit trackers above remain serial.
        for i, j in _parallel_edges(buckets):
            x, y = find(i), find(j)
            if x != y:
                parent[x] = y
    else:
        for rows in buckets.values():
            for (i, a), (j, b) in combinations(rows, 2):
                x, y = find(i), find(j)
                if x != y and (nominal.matcher.fit(a, b) or nominal.matcher.fit(b, a)):
                    parent[x] = y
    cc = Counter(find(i) for i in range(len(cells)))
    return {
        k: dict(clusters=len(v), maximum=max(v.values(), default=0))
        for k, v in (
            ("frozen", nominal.counts),
            ("components", cc),
            ("wide", wide.counts),
        )
    }


# ===========================================================
#                        Exchange Pairs
# ===========================================================
def exchange_pairs():
    """收集元素交换对。"""
    tier = tiers.get_tier(tiers.TIER2)
    return sorted(
        {
            tuple(sorted((s, k)))
            for s, group in tier.substitutions.items()
            for k in group
            if s not in BAN and k not in BAN
        }
    )


def mixed_orbits(cell, pairs):
    """识别含多种元素的轨道。"""
    from pymatgen.core import Element

    nums = np.array(cell.atomic_numbers)
    symbols = set(cell.symbol_set)
    out = []
    for a, b in pairs:
        if not {a, b} <= symbols:
            continue
        i, j = Element(a).Z, Element(b).Z
        data = spglib.get_symmetry_dataset(
            (cell.lattice.matrix, cell.frac_coords, np.where(nums == j, i, nums)),
            symprec=0.1,
            angle_tolerance=5,
        )
        if data is None:
            raise ValueError("Unresolved exchange symmetry")
        eq = data.equivalent_atoms
        if set(eq[nums == i]) & set(eq[nums == j]):
            out.append([a, b])
    return out
