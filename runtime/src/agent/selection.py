"""Opt-in search policies. Never consult terminal labels or a previous campaign."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
from collections import Counter
from math import isfinite
from pathlib import Path

from pymatgen.core import Structure

from llm.ballots import prepare_ballot
from physics.assets import read
from physics.physical_gates import FRAMEWORK_CAP


# ===========================================================
#             Dispatch Limits and Menu Priorities
# ===========================================================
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
    """兼容直接传入的物理量和嵌入候选记录的物理量。"""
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


# ===========================================================
#                 Configuration and Constants
# ===========================================================
OPTIONS = frozenset(("compact", "pair", "quota", "priority", "page", "speed"))


# ===========================================================
#              Menu Flags and Candidate Priority
# ===========================================================
def flags(spec=None):
    """提取候选的筛选标记。"""
    spec = os.environ.get("TOPOMAT_FAST", "") if spec is None else spec
    spec = spec.lower().strip()
    if spec in ("", "none", "0"):
        return frozenset()
    result = OPTIONS if spec == "all" else frozenset(v.strip() for v in spec.split(","))
    if not result <= OPTIONS or ("pair" in result and "compact" not in result):
        raise ValueError("Unknown fast flag or paired ballots without compact prompts")
    return result


def limit_page(node):
    """限制单页可选动作的数量。"""
    # Keep more alternatives at the first exposure of a seed.
    return 24 if node["depth"] == 0 else 18


def core(cell):
    """选取菜单中的核心动作。"""
    symbols = set(cell.symbol_set)
    return any(pair <= symbols for pair in _CORE_PAIRS)


def utility(pair, known, shift, *, topology=True):
    """计算动作的启发式效用。"""
    a, cell = pair
    s = a["physics"]
    p = s["nontrivial_probability"]
    value = candidate_utility(a, cell, known, shift, topology=topology)
    # Confidence is only a penalty when unreliable, with no reward for tiny
    # differences between already saturated predictions.
    if topology:
        value += 0.045 * max(0.0, 0.90 - p)
        value += 0.016 * (p < 0.80)
    value += 0.010 * core(cell)
    value += 0.018 * (cell.composition.reduced_formula in known)
    return value, a["chem_score"], a["edited_hash"]


def shortlist(catalog, known, shift, *, topology=True):
    """Surface strong contenders first. Preserve operator alternatives near the cut."""
    ordered = sorted(
        catalog, key=lambda pair: utility(pair, known, shift, topology=topology)
    )
    if not ordered:
        return []
    boundary = max(0.015, ordered[0][0]["physics"]["live_joint_Ed_eV"] + 0.025)
    filtered = [
        pair
        for i, pair in enumerate(ordered)
        if i < 5 or pair[0]["physics"]["live_joint_Ed_eV"] <= boundary
    ]
    # Reserve an alternative for an unrepresented operator, if competitive.
    chosen = filtered[:6]
    used = {a["action"]["operation"] for a, _ in chosen}
    rest = []
    for pair in filtered[6:]:
        op = pair[0]["action"]["operation"]
        if op not in used and len(chosen) < 8:
            chosen.append(pair)
            used.add(op)
        else:
            rest.append(pair)
    chosen += rest[: 8 - len(chosen)]
    return [(dict(a, action_id=f"a{i:03d}"), c) for i, (a, c) in enumerate(chosen)]


def menu_stats(catalog, known, shift, *, topology=True):
    """汇总当前菜单的统计量。"""
    usable, rich = set(), set()
    for a, cell in catalog:
        s = a["physics"]
        formula = cell.composition.reduced_formula
        ed = s["live_joint_Ed_eV"]
        if formula in known or ed > 0.005:
            continue
        usable.add(formula)
        if ed + shift <= -0.020 and (
            not topology or s["nontrivial_probability"] >= 0.80
        ):
            rich.add(formula)
    return dict(usable=len(usable), rich=len(rich), shift=shift)


def capacity(room, stats):
    """返回剩余的可用容量。"""
    # The first offer is always open to exploration. Further seats require
    # evidence from independent formulas and will undergo the live LP again.
    good, deep = stats["usable"], stats["rich"]
    target = 4 if deep >= 4 else 3 if good >= 3 and deep >= 1 else 2 if good >= 2 else 1
    return min(room, target)


def priority(node):
    """More negative is preferable. Unused previous offers are only a hint."""
    parent = node["energy"]
    last = node.get("remaining_estimate")
    ed = parent if last is None else 0.30 * parent + 0.70 * last
    return ed + min(0.024, 0.006 * node.get("unproductive_pages", 0))


def remember(plan, claimed):
    """记录已经访问的菜单信息。"""
    node = plan["node"]
    hints = [
        r["physics"]["live_joint_Ed_eV"]
        for r, _ in plan["catalog"]
        if r["action_id"] not in claimed
    ]
    node["remaining_estimate"] = min(hints, default=0.035)
    node["unproductive_pages"] = (
        node.get("unproductive_pages", 0) + 1 if not hints or min(hints) > 0.015 else 0
    )


def compact_menu(plan, state):
    """生成精简的动作菜单。"""
    node = plan["node"]
    parent = Structure.from_dict(read(Path(node["path"])))
    rows = []
    for a, cell in plan["catalog"]:
        s = a["physics"]
        op = a["action"]["operation"]
        edits = [
            f"{e['from']}>{e['to']}@" + ".".join(map(str, e["sites"]))
            for e in a["action"]["edits"]
        ]
        radius, dx, disjoint, odd, _, fraction = a["chem_features"]
        rows.append(
            [
                a["action_id"],
                op[0],
                edits,
                round(1000 * s["live_joint_Ed_eV"], 1),
                round(1000 * s["MP_Ed_eV"], 1),
                int(s["xbert_class"] == "TI_or_TCI"),
                round(1000 * s["nontrivial_probability"]),
                round(1000 * radius),
                round(100 * dx),
                round(100 * disjoint),
                odd,
                round(100 * fraction),
                int(s["valence_balanced"]),
                round(1000 * s["max_site_muB"]),
                int(core(cell)),
            ]
        )
    recent = [
        [round(1000 * r["Ed"]), int(r["invest"])]
        for r in state["target_rows"]
        if r["root_id"] == node["root"]
    ][-3:]
    k = min(len(rows), plan["count"] + 2)
    return dict(
        parent=parent.composition.reduced_formula,
        Ed=None if node["energy"] is None else round(node["energy"] * 1000),
        published=recent,
        execute=plan["count"],
        rank=k,
        actions=rows,
    )


# ===========================================================
#                        Prepare Group
# ===========================================================
def prepare_group(slots, plans, state, dest, config):
    """One ordered list per parent, with disjoint IDs. Preserve full audit records."""
    groups = {}
    joined = []
    for j, slot in enumerate(slots):
        p = plans[slot]
        tag = "ab"[j]
        p["catalog"] = [
            (dict(a, action_id=f"{tag}{i:03d}", logical_slot=slot), c)
            for i, (a, c) in enumerate(p["catalog"])
        ]
        joined.extend(p["catalog"])
        groups[tag] = compact_menu(p, state)
    paired = len(groups) == 2
    prompt = json.dumps(dict(menus=groups), separators=(",", ":"))
    rank = {k: g["rank"] for k, g in groups.items()} if paired else groups["a"]["rank"]
    body, ids = prepare_ballot(dest, prompt, joined, rank, config, compact=True)
    return body, ids, rank


def split_reply(reply, slots, plans):
    """Only the leading slot records the single POST cost, also on failure."""
    from llm.ballots import COUNTERS

    result = {}
    for i, k in enumerate(slots):
        allowed = {a["action_id"] for a, c in plans[k]["catalog"]}
        part = dict(reply, ids=[x for x in reply["ids"] if x in allowed])
        if i:
            part.update(dict.fromkeys(COUNTERS, 0), retries=0)
        result[k] = part
    if sum(len(v["ids"]) for v in result.values()) != len(reply["ids"]):
        raise ValueError("Ambiguous ballot membership")
    return result
