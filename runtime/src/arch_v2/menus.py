"""Preselection from physically screened edits with the original chemical descriptors."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from pymatgen.core import Structure

from structure_utils import structure_digest

from . import broad_menu, operators
from .assets import read
from .campaign_state import root_protection, stamp
from .edit_features import descriptor
from .element_tiers import TIER2
from .lazy_matcher import LazyMenuAndBucketMatcher


# ===========================================================
#                     Weighted Round Robin
# ===========================================================
def weighted_round_robin(queues, quotas, limit):
    """按权重轮转分配候选名额。"""
    used = Counter()
    result = []
    for capped in (True, False):
        while len(result) < limit:
            before = len(result)
            for kind, queue in queues.items():
                if len(result) == limit or (capped and used[kind] >= quotas[kind]):
                    continue
                item = next(queue, None)
                if item is not None:
                    result.append(item)
                    used[kind] += 1
            if len(result) == before:
                break
    return result


def geometric_menu(parent, node, formulas, seen, stats):
    """生成满足几何约束的编辑菜单。"""
    orbits = operators.orbits(parent)
    by_op = (
        operators.WyckoffOrbitSubstitutionOperator().actions(parent, orbits, TIER2),
        operators.CoSubstitutionOperator().actions(parent, orbits, TIER2),
        broad_menu.single_actions(parent, orbits, TIER2),
    )
    z = sum(site.specie.Z for site in parent) / len(parent)
    peers = LazyMenuAndBucketMatcher()
    spent = set(node["spent"])

    def legal_actions(source):
        """枚举满足约束的编辑动作。"""
        scored = []
        for i, action in enumerate(source):
            if (
                len(action["edits"]) + node["substitutions"] <= 4
                and stamp(action) not in spent
            ):
                score, features = descriptor(action, len(parent), z)
                scored.append((score, i, action, features))
        for score, _, action, features in sorted(scored, key=lambda x: x[:2]):
            try:
                child = broad_menu.apply(parent, action, orbits, TIER2)
            except ValueError:
                stats["geometry_invalid"] += 1
                continue
            if child.composition.reduced_formula in formulas:
                stats["reject_reference_composition"] += 1
                continue
            if seen.matches(child, first_only=True) or peers.matches(
                child, first_only=True
            ):
                stats["reject_seen_structure"] += 1
                continue
            key = structure_digest(child.as_dict())
            peers.add(key, child)
            yield dict(
                action=action, chem_features=features, chem_score=score, edited_hash=key
            ), child

    qs = {
        k: legal_actions(source)
        for k, source in zip(broad_menu.QUOTA, by_op, strict=True)
    }
    return weighted_round_robin(
        qs, dict(wyckoff_orbit=15, co_substitution=12, single_site=9), 36
    )


def visible_menu(raw, scores):
    """构建对选择器可见的菜单。"""
    groups = defaultdict(list)
    for a, cell in raw:
        s = scores[a["edited_hash"]]
        if s["status"] != "ready_for_relaxation":
            continue
        if s["static_hull_eV_per_atom"] > 0.2 or s["xbert_class"] not in (
            "TI_or_TCI",
            "TSM",
        ):
            raise ValueError("Inconsistent prescreen evidence")
        record = dict(
            a,
            physics=s,
            features=[
                round(s["static_hull_eV_per_atom"], 7),
                int(s["xbert_class"] == "TI_or_TCI"),
                round(s["nontrivial_probability"], 7),
                *a["chem_features"],
            ],
        )
        groups[a["action"]["operation"]].append((record, cell))

    def order(pair):
        """确定本轮访问候选的先后顺序。"""
        a = pair[0]
        return (
            a["physics"]["static_hull_eV_per_atom"],
            a["chem_score"],
            a["edited_hash"],
        )

    qs = {op: iter(sorted(groups[op], key=order)) for op in broad_menu.QUOTA}
    menu = weighted_round_robin(qs, broad_menu.QUOTA, 24)
    return [(dict(a, action_id=f"a{i:03d}"), cell) for i, (a, cell) in enumerate(menu)]


def physical_protection(state):
    """确定受物理判据保护的候选。"""
    # candidate_ids carry only candidates launched in physics in v3; keep an explicit
    # list for the independent replay and for any record containing an unlaunched slot.
    batches = [
        dict(
            allocation=[dict(a, candidate_ids=a["formal_ids"]) for a in b["allocation"]]
        )
        for b in state["outer_rounds"]
    ]
    return root_protection(dict(state, outer_rounds=batches))


# ===========================================================
#                           Visible
# ===========================================================
def visible(raw, scores, gates):
    """提取可公开的候选字段。"""
    from .stage_a.physical_gates import composition_key, reject_sibling

    ready = []
    current = {}
    for a, cell in raw:
        key = a["edited_hash"]
        score = scores[key]
        if score["status"] != "ready_for_relaxation":
            continue
        assert score["max_site_muB"] < 0.10 and not (
            score["xbert_class"] == "TI_or_TCI" and score["odd_primitive"]
        )
        previous_fallbacks = gates.hull.lp_fallbacks
        t = time.perf_counter()
        live = gates.hull.live_distance(
            composition_key(cell),
            score["static_energy_per_atom"],
            score["static_hull_eV_per_atom"],
        )
        gates.hull_seconds.append(time.perf_counter() - t)
        mp = score["static_hull_eV_per_atom"]
        fallback = gates.hull.lp_fallbacks != previous_fallbacks
        if fallback:
            gates.stats["dynamic_hull_lp_fallback"] += 1
        if live < mp - 2e-3:
            raise ValueError("Joint hull exceeds reference hull energy")
        live = max(mp, live)
        if reject_sibling(mp, live):
            gates.stats["reject_dynamic_sibling_hull"] += 1
            continue
        ready.append((a, cell))
        current[key] = dict(
            score,
            static_hull_eV_per_atom=live,
            MP_Ed_eV=mp,
            live_joint_Ed_eV=live,
            dynamic_lp_fallback=fallback,
        )
    catalog = visible_menu(ready, current)
    for a, cell in catalog:
        s = a["physics"]
        a["features"].extend(
            [
                round(s["MP_Ed_eV"], 6),
                int(s["valence_balanced"]),
                round(s["max_site_muB"], 5),
            ]
        )
        s["static_hull_eV_per_atom"] = s["MP_Ed_eV"]
    return catalog


def prefilter(slots, cache, pool, stats, gates):
    """在派工前筛除不可用的编辑。"""
    cold = {}
    for plan in slots.values():
        for a, cell in plan["raw"]:
            key = a["edited_hash"]
            stats["physical_presentations"] += 1
            if key not in cache and key not in cold:
                cold[key] = dict(hash=key, structure=cell.as_dict())
    requests = list(cold.values())
    # Contiguous chunks keep batched inference useful while sharing work over four cores.
    chunks = [requests[n : n + 12] for n in range(0, len(requests), 12)]
    for group, reply in zip(chunks, pool.map("screen", chunks), strict=True):
        if "failure" in reply:
            raise RuntimeError(
                f"Menu physics failed after supervision: {reply['failure']}"
            )
        if set(reply) != {r["hash"] for r in group}:
            raise ValueError("Menu prescreen response identity mismatch")
        cache.update(reply)
    stats["new_static_inputs"] += len(requests)
    for p in slots.values():
        for a, _ in p["raw"]:
            stats[cache[a["edited_hash"]]["status"]] += 1
        p["catalog"] = visible(p["raw"], cache, gates)


# Preserve every decimal emitted by descriptor(), visible_menu() and the live hull update.
FEATURE_SCALES = (10**7, 1, 10**7, 10**4, 10**4, 10**4, 1, 1000, 10**4, 10**6, 1, 10**5)


def action_row(action_id, operation, edits, features):
    """将编辑动作整理成菜单项。"""
    values = [
        None if value is None else round(value * scale)
        for value, scale in zip(features, FEATURE_SCALES, strict=True)
    ]
    return [action_id, operation[0], edits, values]


# ===========================================================
#                       Selection Prompt
# ===========================================================
def prompt_for(plan, bank, state):
    """构造本轮选择器的输入文本。"""
    node = plan["node"]
    parent = Structure.from_dict(read(Path(node["path"])))
    menu = plan["catalog"]
    rank = min(6, len(menu))
    actions = []
    for a, _ in menu:
        edits = [[e["from"], e["to"], e["sites"]] for e in a["action"]["edits"]]
        actions.append(action_row(a["action_id"], a["action"]["operation"], edits, a["features"]))
    recent = [
        {k: r[k] for k in ("target_hit", "invest", "Ed")}
        for r in state["target_rows"]
        if r["root_id"] == node["root"]
    ][-4:]
    payload = dict(
        rank=rank,
        execute=plan["count"],
        parent=parent.composition.reduced_formula,
        parent_Ed=node["energy"],
        published=recent,
        actions=actions,
    )
    return json.dumps(payload, separators=(",", ":")), rank
