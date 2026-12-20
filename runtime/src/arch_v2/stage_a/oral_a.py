"""Generation-only helpers for the four independently gated Stage A changes."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
from collections import Counter, defaultdict
from copy import copy
from functools import lru_cache
from itertools import combinations, product
from math import isfinite, prod

import numpy as np
import spglib
from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Element, Lattice, Structure

from arch_v2.stage_a.physical_gates import (
    FRAMEWORK_CAP,
    DynamicJointHull,
)


# ===========================================================
#                 Configuration and Constants
# ===========================================================
_FLAGS = frozenset(("p1", "p2", "p3", "p4"))


# ===========================================================
#                         Active Flags
# ===========================================================
def active_flags(spec: str | None = None) -> frozenset[str]:
    """Read at the call site so separate runs can select different subsets."""
    if spec is None:
        spec = os.environ.get("TOPOMAT_ORAL_A", "p1,p2,p3,p4")
    spec = spec.strip().lower()
    if spec in ("", "0", "none", "off"):
        return frozenset()
    if spec == "all":
        return _FLAGS
    flags = frozenset(part.strip() for part in spec.split(","))
    if not flags <= _FLAGS:
        raise ValueError(f"Unknown TOPOMAT_ORAL_A entries {sorted(flags - _FLAGS)}")
    return flags


def scale_structure(cell: Structure, scale: float) -> Structure:
    """Scale lattice vectors while preserving fractions, site order and metadata."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Linear scale must be positive and finite")
    result = cell.copy()
    if abs(scale - 1.0) >= 1e-6:
        result.lattice = Lattice(cell.lattice.matrix * scale, pbc=cell.lattice.pbc)
    return result


def compute_prescale(
    parent: Structure, child: Structure, lo: float = 0.94, hi: float = 1.06
) -> float:
    """Use only the immediate parent and edit. Test the proposal and five halvings."""
    from arch_v2 import operators

    if not (isfinite(lo) and isfinite(hi) and 0 < lo <= 1 <= hi):
        raise ValueError("Scale bounds must be finite, positive and contain one")

    def volume_proxy(cell):
        """估算编辑后的体积变化。"""
        return sum(float(covalent_radii[s.specie.Z]) ** 3 for s in cell)

    ratio = volume_proxy(child) / volume_proxy(parent)
    scale = min(hi, max(lo, ratio ** (1.0 / 3.0)))
    ceiling = max(30.0, child.volume / len(child) * 1.001)
    for _ in range(6):
        if abs(scale - 1.0) < 1e-6:
            break
        trial = scale_structure(child, scale)
        if 5.0 <= trial.volume / len(trial) <= ceiling and operators.legal(trial):
            return scale
        scale = (1.0 + scale) / 2.0
    return 1.0


def _post_relax_invalid_ti(cell: Structure) -> bool:
    """在提交 V5 前拦截生成弛豫诱发的对称性坍缩奇电子（或 P4 非简单群）伪 TI。"""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from pymatgen.io.cif import CifWriter

    from arch_v2 import assets

    z = np.array([s.specie.Z for s in cell], dtype=int)
    suspect = False
    for tol in (0.10, 0.14):
        data = spglib.get_symmetry_dataset(
            (cell.lattice.matrix, cell.frac_coords, z), symprec=tol, angle_tolerance=5
        )
        if data is not None:
            _, first = np.unique(data.mapping_to_primitive, return_index=True)
            if int(z[first].sum()) % 2 == 1:
                suspect = True
                break
    if not suspect and "p4" in active_flags():
        try:
            suspect = not ti_filling_consistent(cell)
        except ValueError:
            suspect = False
    if not suspect:
        return False
    with TemporaryDirectory() as tmp:
        cif_path = Path(tmp) / "pre_v5_check.cif"
        CifWriter(cell, significant_figures=10).write_file(cif_path)
        preds = assets.predict_cifs([cif_path], True)
    return bool(preds and preds[0].get("predicted_class") == "TI_or_TCI")


def relax_candidate_vc(
    model,
    cell: Structure,
    prescale: float = 1.0,
    vc_steps: int = 50,
    fixed_steps: int = 40,
    fmax: float = 0.05,
    cell_stress_GPa: float = 0.5,
):
    """Try a variable cell, fixed scaled cell, then the original fixed cell.

    Every retry starts at the specified input, never at a failed endpoint.
    Keep compact receipts for the extra work on the same formal candidate.
    """
    from arch_v2.stage_a.diagnostics import condensed
    from physical_eval import safe_relax

    start = scale_structure(cell, prescale)
    trials = [
        ("variable", start, vc_steps, {"cell_stress_GPa": cell_stress_GPa}),
        ("fixed", start, fixed_steps, {}),
    ]
    if abs(prescale - 1.0) >= 1e-6:
        trials.append(("original", cell, fixed_steps, {}))

    attempts = []
    for mode, initial, steps, options in trials:
        try:
            relaxed, res = safe_relax(model, initial, steps=steps, fmax=fmax, **options)
            if res["converged"] and not condensed(relaxed):
                res = dict(res, converged=False, status="reject_exploded_cell")
            elif res["converged"] and _post_relax_invalid_ti(relaxed):
                res = dict(res, converged=False, status="reject_odd_electron_ti")
        except (
            ValueError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            relaxed = None
            res = dict(
                converged=False,
                status="generation_relaxation_error",
                error_type=type(exc).__name__,
            )
        if res.get("status") == "reject_odd_electron_ti":
            # 命中奇电子拦截后停止固定晶格回退，保留原判定。
            attempts.append(
                dict(
                    mode=mode,
                    **{
                        k: res[k]
                        for k in ("status", "optimizer_steps", "elapsed_seconds")
                        if k in res
                    },
                )
            )
            return None, dict(res, vc_fallback=False, vc_attempts=attempts)
        if mode == "variable" and res["converged"]:
            return relaxed, res
        attempts.append(
            dict(
                mode=mode,
                **{
                    k: res[k]
                    for k in (
                        "status",
                        "optimizer_steps",
                        "elapsed_seconds",
                        "error_type",
                    )
                    if k in res
                },
            )
        )
        if res["converged"]:
            break
    return relaxed, dict(res, vc_fallback=True, vc_attempts=attempts)


# ===========================================================
#               Dynamic Hull and Menu Priorities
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


def dynamic_slot_cap(
    healthy_count: int,
    target_exports: int,
    calls_used: int,
    calls_limit: int,
    formal_used: int,
    formal_limit: int,
    framework_available: int,
    parent_cap_rejections: int = 0,
) -> int:
    """Return the pacing cap. The caller still enforces the hard remaining budgets."""
    if framework_available <= 2 or parent_cap_rejections >= 1:
        return 1
    req = max(1, target_exports - healthy_count) / max(1, calls_limit - calls_used)
    return 2 if req <= 1.45 else min(3, framework_available)


def _physics(record):
    """加载物理评估所需的接口。"""
    return record.get("physics", record)


def prioritize_unoccupied_framework_seeds(
    seeds: list, start_idx: int, inspect_fn
) -> list:
    """Return a new ordering, preserving the consumed prefix.

    inspect_fn(seed) returns committed or the Reservations.inspect triple.
    Within each occupancy tier, introduce distinct prototypes first.
    """
    if not 0 <= start_idx <= len(seeds):
        raise ValueError("Seed cursor outside the panel")
    result = seeds[:start_idx]
    tiers = [[], [], []]
    for seed in seeds[start_idx:]:
        inspection = inspect_fn(seed)
        if isinstance(inspection, tuple):
            committed, available = inspection[:2]
        else:
            committed, available = inspection, FRAMEWORK_CAP - inspection
        tier = 2 if available <= 0 else int(committed > 0)
        tiers[tier].append(seed)

    for tier in tiers:
        counts = Counter()
        ordered = []
        for seed in tier:
            prototype = seed.get("prototype") or seed.get("id", len(counts))
            ordered.append((counts[prototype], seed))
            counts[prototype] += 1
        result.extend(s for _, s in sorted(ordered, key=lambda item: item[0]))
    return result


_CORE_PAIRS = ({"Zr", "Hf"}, {"Pd", "Pt"}, {"Rh", "Ir"})


def candidate_utility(
    record: dict,
    cell: Structure,
    known_formulas: set[str],
    online_ed_shift: float = 0.0,
    *,
    topology=True,
) -> float:
    """Lower is better. All offsets are in eV/atom and use pre-dispatch data."""
    score = _physics(record)
    ed = float(score["live_joint_Ed_eV"]) + online_ed_shift
    if not isfinite(ed):
        raise ValueError("Nonfinite live energy")
    value = ed
    if topology and ed <= -0.020 and score.get("nontrivial_probability", 0) >= 0.80:
        value -= 0.010
    if ed <= -0.030:
        value -= 0.006
    value += 0.012 if cell.composition.reduced_formula in known_formulas else -0.004
    symbols = set(cell.symbol_set)
    if any(pair <= symbols for pair in _CORE_PAIRS):
        value += 0.012
    return value


def prune_visible_menu(
    catalog: list, min_keep: int = 6, max_tail_ed: float = 0.065
) -> list:
    """Filter before building the ballot and renumber without mutating the cache."""
    eligible = [
        (a, cell)
        for a, cell in catalog
        if _physics(a)["live_joint_Ed_eV"] <= max_tail_ed
    ]
    kept = eligible if len(eligible) >= min_keep else catalog
    return [(dict(a, action_id=f"a{i:03d}"), cell) for i, (a, cell) in enumerate(kept)]


# Watanabe et al., arXiv:1603.05646, supplemental Table II (spinful TR, SOC).
# Symmorphic groups allow 2n. The one additional exclusion is SG 220 at 4.
# fmt: off
WATANABE_MULT = dict.fromkeys(range(1, 231), 2)
WATANABE_MULT.update(dict.fromkeys((
    4, 7, 9, 11, 13, 14, 15, 17, 18, 20, 24, 26, 27, 28, 30, 31, 32, 34,
    36, 37, 39, 40, 41, 43, 45, 46, 48, 49, 50, 51, 53, 55, 58, 59, 63,
    64, 66, 67, 68, 70, 72, 74, 77, 80, 84, 85, 86, 88, 90, 93, 94, 98,
    100, 101, 102, 103, 104, 105, 108, 109, 112, 113, 114, 116, 117, 118,
    120, 122, 124, 125, 126, 127, 128, 129, 131, 132, 134, 136, 137, 140,
    141, 158, 159, 161, 163, 165, 167, 173, 176, 182, 184, 185, 186, 188,
    190, 192, 193, 194, 199, 201, 203, 208, 210, 214, 218, 219, 220, 222,
    223, 224, 226, 227,
), 4))
WATANABE_MULT.update(dict.fromkeys((
    19, 29, 33, 52, 54, 56, 57, 60, 61, 62, 73, 76, 78, 91, 92, 95, 96,
    106, 110, 130, 133, 135, 138, 142, 198, 205, 206, 212, 213, 228, 230,
), 8))
WATANABE_MULT.update(dict.fromkeys((144, 145, 151, 152, 153, 154, 171, 172, 180, 181), 6))
WATANABE_MULT.update(dict.fromkeys((169, 170, 178, 179), 12))
# fmt: on


# ===========================================================
#                Primitive Cell Filling Checks
# ===========================================================
def _primitive_filling(cell, tol):
    """Count one atom per primitive index, invariant to the standard basis."""
    z = np.array([s.specie.Z for s in cell], dtype=int)
    data = spglib.get_symmetry_dataset(
        (cell.lattice.matrix, cell.frac_coords, z), symprec=tol, angle_tolerance=5
    )
    if data is None:
        raise ValueError("No space group for the proposed structure")
    _, first = np.unique(data.mapping_to_primitive, return_index=True)
    return int(data.number), int(z[first].sum())


def diagnostic_filling(cell: Structure) -> dict:
    """Necessary insulating fillings on the saved chemical primitive at each tolerance."""
    checks = {}
    for tol in (0.10, 0.01):
        try:
            group, z = _primitive_filling(cell, tol)
            mult = WATANABE_MULT[group]
            exception = group == 220 and z == 4
            checks[f"{tol:.2f}"] = dict(
                sg=group,
                primitive_Z=z,
                even=z % 2 == 0,
                multiple=mult,
                sg220_exception=exception,
                passed=z % 2 == 0 and z % mult == 0 and not exception,
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            ArithmeticError,
            spglib.SpglibError,
        ) as exc:
            checks[f"{tol:.2f}"] = dict(passed=None, error=type(exc).__name__)
    flags = [row["passed"] for row in checks.values()]
    status = "failed" if False in flags else "unknown" if None in flags else "passed"
    return dict(status=status, symprec_A=checks)


def ti_filling_consistent(cell: Structure) -> bool:
    """Necessary condition for the insulating channel, never a topology label."""
    permitted = False
    for tol in (0.10, 0.01):
        group, electrons = _primitive_filling(cell, tol)
        if electrons % 2:
            return False
        if electrons % WATANABE_MULT[group] == 0 and not (
            group == 220 and electrons == 4
        ):
            permitted = True
    return permitted


def expanded_family_substitutions(
    allowed_elements: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Add one- and two-step neighbours along each filtered family chain."""
    from arch_v2.element_tiers import BAN, MAIN_FAMILIES, TRANSITION_2

    edges = {symbol: set() for symbol in allowed_elements if symbol not in BAN}
    for family in MAIN_FAMILIES + TRANSITION_2:
        chain = [s for s in family.split() if s not in BAN]
        for i, source in enumerate(chain):
            if source not in edges:
                continue
            for target in chain[i + 1 : i + 3]:
                if target in edges:
                    edges[source].add(target)
                    edges[target].add(source)
    return {s: tuple(sorted(targets)) for s, targets in edges.items()}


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
    from arch_v2.element_tiers import MAIN_FAMILIES, TRANSITION_2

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
    from arch_v2.element_tiers import BAN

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
    # Reject children whose neutrality depends on an ambiguous reassignment.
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
