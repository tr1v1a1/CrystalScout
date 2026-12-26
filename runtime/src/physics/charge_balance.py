"""Enumerate charge-compensated substitutions on pairs of whole Wyckoff orbits."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import prod

from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Element, Structure


# ===========================================================
#            Ionic States and Substitution Targets
# ===========================================================
# Restrict negative ions to common anion families. This also excludes a
# spurious cation/anion partition of most intermetallic compositions.
_ANIONS = frozenset("N P As Sb O S Se Te F Cl Br I".split())


@lru_cache(maxsize=128)
def _ion_data(symbol):
    """查询元素的离子数据。"""
    e = Element(symbol)
    charges = tuple(
        int(q)
        for q in e.common_oxidation_states
        if q > 0 or (q < 0 and symbol in _ANIONS)
    )
    return float(e.X), float(covalent_radii[atomic_numbers[symbol]]), charges


@lru_cache(maxsize=4096)
def _unique_charges(stoichiometry):
    """One common charge per element, neutral and ordered by electronegativity."""
    symbols, counts = zip(*stoichiometry)
    choices = [_ion_data(s)[2] for s in symbols]
    if prod(map(len, choices)) > 256:
        return None
    solution = None
    for charges in product(*choices):
        if sum(m * q for m, q in zip(counts, charges)) != 0:
            continue
        assignment = dict(zip(symbols, charges))
        positive = max(_ion_data(s)[0] for s, q in assignment.items() if q > 0)
        negative = min(_ion_data(s)[0] for s, q in assignment.items() if q < 0)
        if positive >= negative:
            continue
        if solution is not None:
            return None
        solution = assignment
    return solution


@lru_cache(maxsize=512)
def _ion_targets(source, charge, allowed):
    """Group cross-family replacements by charge change before pairing."""
    from physics.element_domain import MAIN_FAMILIES, TRANSITION_2

    family = {source}
    for chain in MAIN_FAMILIES + TRANSITION_2:
        if source in chain.split():
            family.update(chain.split())
    x, radius, _ = _ion_data(source)
    targets = defaultdict(list)
    for target in allowed:
        if target in family:
            continue
        xt, rt, states = _ion_data(target)
        for q in states:
            if q == charge or q * charge <= 0:
                continue
            cost = abs(rt / radius - 1) + 0.2 * abs(xt - x) + 0.05 * abs(q - charge)
            targets[q - charge].append((cost, target))
    return {delta: sorted(values) for delta, values in targets.items()}


# ===========================================================
#                 Charge Balanced Orbit Pairs
# ===========================================================
def aliovalent_co_actions(
    parent: Structure,
    groups: list[tuple[int, ...]],
    allowed_elements: set[str],
    max_actions: int = 24,
) -> list[dict]:
    """Propose bounded, compensated pairs on the supplied complete orbits.

    Charges stay local. The editor must validate geometry and the space group
    with allow_aliovalent=True only for proposals from this queue.
    """
    from physics.element_domain import BAN

    if (
        max_actions <= 0
        or not 2 <= len(parent) <= 32
        or not 2 <= len(groups) <= 12
        or not parent.is_ordered
    ):
        return []
    symbols = tuple(site.specie.symbol for site in parent)
    present = set(symbols)
    allowed = set(allowed_elements) - BAN
    if not (2 <= len(present) <= 5 and present <= allowed and present & _ANIONS):
        return []
    if sorted(i for group in groups for i in group) != list(range(len(parent))):
        return []
    if any(not g or len({symbols[i] for i in g}) != 1 for g in groups):
        return []

    # Never attach oxidation state annotations to the source or the exported edit.
    amounts = Counter(symbols)
    # 仅在母体存在唯一的形式价态分配时才提出异价协同替位。
    charges = _unique_charges(tuple(sorted(amounts.items())))
    if charges is None:
        return []
    if any(
        getattr(s.specie, "oxi_state", charges[s.specie.symbol])
        != charges[s.specie.symbol]
        for s in parent
    ):
        return []
    decorated = parent.copy()
    decorated.add_oxidation_state_by_element(charges)
    cation_x = max(_ion_data(s)[0] for s in present if charges[s] > 0)
    anion_x = min(_ion_data(s)[0] for s in present if charges[s] < 0)
    targets = tuple(sorted(allowed - present))
    options = {}
    for species in decorated.types_of_species:
        s, q = species.symbol, int(species.oxi_state)
        options[s] = {}
        for delta, items in _ion_targets(s, q, targets).items():
            # A small radius-ranked neighbourhood bounds work even for many orbits.
            options[s][delta] = [
                item
                for item in items
                if (
                    _ion_data(item[1])[0] < anion_x
                    if q > 0
                    else _ion_data(item[1])[0] > cation_x
                )
            ][:4]

    proposals = {}
    for first, second in combinations(groups, 2):
        a, b = symbols[first[0]], symbols[second[0]]
        for delta, left in options[a].items():
            # 两条轨道的总电荷变化必须相消，第二条轨道每个位点的补偿电荷须为整数。
            other, remainder = divmod(-len(first) * delta, len(second))
            if remainder:
                continue
            right = options[b].get(other, ())
            for (cost_x, x), (cost_y, y) in product(left, right):
                if x == y:
                    continue
                key = (tuple(first), tuple(second), x, y)
                price = cost_x + cost_y
                if key not in proposals or price < proposals[key][0]:
                    proposals[key] = (price, delta, other)

    actions = []
    # 按子代化学计量重新求价态。仅保留唯一电中性解与两条轨道的补偿假设一致的替位。
    for key in sorted(proposals, key=proposals.get)[: 4 * max_actions]:
        first, second, x, y = key
        _, dx, dy = proposals[key]
        a, b = symbols[first[0]], symbols[second[0]]
        child = amounts.copy()
        child[a] -= len(first)
        child[b] -= len(second)
        child[x], child[y] = len(first), len(second)
        expected = {s: charges[s] for s in present if child[s]}
        expected[x], expected[y] = charges[a] + dx, charges[b] + dy
        if _unique_charges(tuple(sorted((+child).items()))) != expected:
            continue
        edits = [
            {"sites": [int(i) for i in group], "from": symbols[group[0]], "to": new}
            for group, new in ((first, x), (second, y))
        ]
        actions.append({"operation": "co_substitution", "edits": edits})
        if len(actions) >= max_actions:
            break
    return actions
