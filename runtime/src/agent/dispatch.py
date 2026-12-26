"""Ordered R4 ticket claims, shared by dispatch and isolated pre-dispatch previews."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import dataclass

from memory.campaign_state import stamp
from memory.structure_index import LazyMenuAndBucketMatcher
from physics.physical_gates import clone_hull, composition_key, reject_sibling


# ===========================================================
#                           Dispatch
# ===========================================================
@dataclass
class Dispatch:
    """保存派工和额度消耗信息。"""
    choices: list
    cursors: dict
    collisions: dict

    def keys(self):
        """提取派工所用的索引键。"""
        return [(slot, a["action_id"]) for slot, _, a, _ in self.choices]


def allocate(
    plans, replies, gates, seen, known, req_rate, raw, *, preview=False, matcher=None
):
    """Do not touch tickets, spent sets, matchers or committed hulls in preview."""
    if preview:
        gates = copy(gates)
        gates.stats = Counter()
        for name in ("reserved", "input", "final"):
            setattr(gates, name, getattr(gates, name).fork())
        if matcher is not None:
            gates.reserved.matcher = matcher
        peers = LazyMenuAndBucketMatcher()
    shadow = clone_hull(gates.hull)
    formulas = set(known)
    slots = sorted(replies)
    catalogs = {
        k: {a["action_id"]: (a, cell) for a, cell in plans[k]["catalog"]} for k in slots
    }
    tickets = {
        k: copy(plans[k]["ticket"]) if preview else plans[k]["ticket"] for k in slots
    }
    accepted = Counter()
    draft = Dispatch([], dict.fromkeys(slots, 0), {k: [] for k in slots})

    def consume(node, a):
        """扣减本轮已使用的配额。"""
        if preview:
            return
        node["spent"].append(stamp(a["action"]))
        if a["edited_hash"] in node.get("pending_hashes", ()):
            node["pending_hashes"].remove(a["edited_hash"])

    for _ in range(max((plans[k]["count"] for k in slots), default=0)):
        for k in slots:
            if accepted[k] >= plans[k]["count"]:
                continue
            node = plans[k]["node"]
            labels = replies[k]["ids"]
            while draft.cursors[k] < len(labels):
                rank = draft.cursors[k]
                draft.cursors[k] += 1
                label = labels[rank]
                a, cell = catalogs[k][label]
                if stamp(a["action"]) in node["spent"]:
                    raise ValueError("Repeated attempted action")
                if seen.matches(cell, first_only=True) or (
                    preview and peers.matches(cell, first_only=True)
                ):
                    consume(node, a)
                    draft.collisions[k].append(label)
                    continue
                formula = cell.composition.reduced_formula
                score = a["physics"]
                energy = float(score["static_energy_per_atom"])
                key = composition_key(cell)
                if accepted[k]:
                    # Leave skipped siblings available for a different future hull.
                    if formula in formulas:
                        continue
                    mp = float(
                        score["MP_Ed_eV"]
                        if "MP_Ed_eV" in score
                        else score["static_hull_eV_per_atom"]
                    )
                    live = max(
                        mp,
                        float(score.get("live_joint_Ed_eV", mp)),
                        shadow.live_distance(key, energy, mp),
                    )
                    if reject_sibling(mp, live) or (req_rate <= 1.05 and live > 0.005):
                        continue
                consume(node, a)
                if not gates.claim(cell, tickets[k]):
                    continue
                shadow.add(key, energy)
                formulas.add(formula)
                accepted[k] += 1
                draft.choices.append((k, rank, a, cell))
                cid = f"D{raw + len(draft.choices):06d}"
                if preview:
                    # SG only sorts the exhaustive same-formula matcher.
                    peers.add(cid, cell, sg=0)
                else:
                    seen.add(cid, cell)
                break
    return draft
