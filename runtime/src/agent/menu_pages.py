"""Bounded continuation of the frozen geometric action ordering."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from agent.menus import (
    TIER2,
    LazyMenuAndBucketMatcher,
    broad_menu,
    descriptor,
    operators,
    stamp,
    structure_digest,
    weighted_round_robin,
)
from physics import charge_balance, edit_geometry, edit_policy


# ===========================================================
#                 Configuration and Constants
# ===========================================================
MAX_EDITS = 300


PAGE_SIZE = 24


# ===========================================================
#                        Expanded Menu
# ===========================================================
def expanded_menu(parent, node, formulas, seen, stats, *, charge=None):
    """展开父结构的候选编辑菜单。"""
    flags = edit_policy.active_flags()
    orbits = operators.orbits(parent)
    by_op = (
        operators.WyckoffOrbitSubstitutionOperator().actions(parent, orbits, TIER2),
        operators.CoSubstitutionOperator().actions(parent, orbits, TIER2),
        broad_menu.single_actions(parent, orbits, TIER2),
    )
    z = sum(site.specie.Z for site in parent) / len(parent)
    peers = LazyMenuAndBucketMatcher()
    spent = set(node["spent"])

    def legal_actions(source, allow_aliovalent=False):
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
            if charge is not None and not charge():
                return
            try:
                child = broad_menu.apply(
                    parent,
                    action,
                    orbits,
                    TIER2,
                    allow_aliovalent=allow_aliovalent,
                )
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
            if "p1" in flags:
                prescale = round(edit_geometry.compute_prescale(parent, child), 6)
                scaled = edit_geometry.scale_structure(child, prescale)
                screen_hash = (
                    structure_digest(scaled.as_dict())
                    if abs(prescale - 1.0) >= 1e-6
                    else key
                )
            else:
                prescale = 1.0
                screen_hash = key
            peers.add(key, child)
            yield dict(
                action=action,
                chem_features=features,
                chem_score=score,
                edited_hash=key,
                prescale=prescale,
                screen_hash=screen_hash,
            ), child

    if "p4" in flags:
        allowed_set = set(operators.get_tier(TIER2).allowed_elements)
        alio = charge_balance.aliovalent_co_actions(parent, orbits, allowed_set)
        qs = {
            "wyckoff_orbit": legal_actions(by_op[0]),
            "co_substitution": legal_actions(by_op[1]),
            "aliovalent_co": legal_actions(alio, allow_aliovalent=True),
            "single_site": legal_actions(by_op[2]),
        }
        return weighted_round_robin(
            qs,
            dict(wyckoff_orbit=14, co_substitution=10, aliovalent_co=4, single_site=8),
            MAX_EDITS,
        )
    qs = {
        k: legal_actions(source)
        for k, source in zip(broad_menu.QUOTA, by_op, strict=True)
    }
    return weighted_round_robin(
        qs, dict(wyckoff_orbit=15, co_substitution=12, single_site=9), MAX_EDITS
    )
