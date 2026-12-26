"""Wave seats are charged on dispatch, never on a probe or an empty menu."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter
from math import ceil, floor
from statistics import median

from tools.compiler.recipe import ORDERED


# ===========================================================
#                          Portfolio
# ===========================================================
class Portfolio:
    """在本地编辑和有序扩胞之间分配搜索席位。"""
    def __init__(self, mode, local_share, expansion, seats):
        """Initialize Portfolio state and dependencies."""
        if local_share is not None and (
            type(local_share) not in (float, int) or not 0 <= local_share <= 1
        ):
            raise ValueError("local_share must be null or a fraction in [0,1]")
        if expansion is not None and expansion not in ORDERED:
            raise ValueError("Invalid expansion")
        if mode in ORDERED and expansion not in (None, mode):
            raise ValueError("Match the compiled expansion or leave expansion null")
        if mode not in ("local", *ORDERED) and (
            local_share is not None or expansion is not None
        ):
            raise ValueError("Use local or an ordered mode for a split")
        self.spent = Counter()
        self.seats = seats
        self.guarded = False
        self.share = local_share
        self.target = {mode: seats}
        self.ordered = mode if mode in ORDERED else expansion or "ordered_2x_shortest"
        if mode in ORDERED or (mode == "local" and local_share is not None):
            # 双路由且至少有两席时，为局部替位保留过半或一半席位。
            requested = floor((local_share or 0) * seats + 0.5)
            keep = max(ceil(seats / 2), requested) if seats >= 2 else requested
            self.guarded = requested < keep
            self.target = {"local": keep, self.ordered: seats - keep}

    def next(self, active, exhausted, held):
        """Interleave menus in one batch. A temporarily blocked lane keeps its seats."""
        left = {m: n - self.spent[m] - held[m] for m, n in self.target.items()}
        if sum(left.values()) <= 0:
            return None, 0
        choices = [m for m in self.target if m in active and left[m] > 0]
        if choices:
            mode = min(
                choices, key=lambda m: (self.spent[m] + held[m]) / self.target[m]
            )
            return mode, left[mode]
        # 只有未满配额的路线确已耗尽才允许另一条路线回填。暂时受阻的路线保留配额。
        if all(m in exhausted for m, n in left.items() if n > 0):
            for mode in self.target:
                if mode in active and self.target[mode]:
                    return mode, sum(left.values())
        return None, 0

    def report(self, rows, labels):
        """导出本轮分配与实际派工情况。"""
        actual = Counter(r["operator_mode"] for r in rows)
        if actual != self.spent or sum(actual.values()) > self.seats:
            raise ValueError("Portfolio dispatch ledger mismatch")
        by_mode = {}
        for mode in self.target:
            group = [r for r in rows if r["operator_mode"] == mode]
            accepted = [r for r in group if r["admission"] == "accepted"]
            results = [labels[r["candidate_id"]] for r in accepted]
            by_mode[mode] = {
                "F": len(group),
                "N": len(accepted),
                "T_proxy": sum(bool(r["target_hit"]) for r in results),
                "I_proxy": sum(bool(r["invest"]) for r in results),
            }
        return {
            "requested_local_share": self.share,
            "guarded": self.guarded,
            "target": self.target,
            "actual": by_mode,
        }


def deep_first(pair):
    """A stable secondary ordering among candidates already through all gates."""
    item, _ = pair
    score = item["physics"]
    deep = score["MP_Ed_eV"] <= -0.025 and score["live_joint_Ed_eV"] <= -0.025
    return not (
        deep and item["action"]["operation"] in ("co_substitution", "wyckoff_orbit")
    )


def supply_summary(decisions, pool_id):
    """Static observations are lower bounds on measured supply, never inferred energies."""
    from agent.menus import physical_protection

    route = decisions.route
    lib = route.lib
    protection = physical_protection(route.state)
    roots = {k for k in lib.pools[pool_id] if protection[k]["available"]}
    nodes = {
        n["id"]: n
        for n in route.state["nodes"]
        if n["root"] in roots and not n.get("retired") and n["depth"] < 3
    }
    fresh = {k for k in roots if not decisions.visits[lib.clusters[k]]}
    local = {lib.clusters[k] for k in fresh}
    expanded = {lib.clusters[k] for k in fresh if lib.rows[k]["n"] <= 16}
    eds = {"local": [], "ordered_2x": []}
    axes = Counter()
    for parent, key, axis, energy in decisions.available.values():
        node = nodes.get(parent)
        if node is None or key in node["spent"]:
            continue
        eds["ordered_2x" if axis else "local"].append(energy)
        if axis:
            axes[axis] += 1
    result = {}
    for mode, samples in eds.items():
        result[mode] = [
            len(samples),
            sum(v <= -0.025 for v in samples),
            round(1000 * median(samples), 2) if samples else None,
            len(local if mode == "local" else expanded),
        ]
    result["axes_abc"] = [axes[k] for k in "abc"]
    return result
