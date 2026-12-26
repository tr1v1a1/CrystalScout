"""Callable tools for Stage A crystal selection. Energies use eV/atom and moments use μB."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from inspect import signature

from agent import edit_menu as broad_menu
from agent import menus
from agent.batch_control import FastMenuController
from agent.menu_pages import expanded_menu
from memory.reservations import Reservations
from physics import charge_balance, edit_policy, operators
from physics import element_domain as tiers
from physics.assets import auxiliary, read
from physics.common import moments
from physics.diagnostics import condensed, odd
from physics.element_domain import BAN
from physics.evaluation.high_confidence import investment as grade_investment
from physics.physical_gates import (
    AnonymousFrameworkTracker,
    DynamicJointHull,
    reject_sibling,
)


# ===========================================================
#                 Configuration and Constants
# ===========================================================
TIER_CONTRACT = read(auxiliary("tier_update_task.json"))["element_tier_architecture"][
    "tiers"
]


ALLOWED = frozenset(TIER_CONTRACT[tiers.TIER2]["elements"]) - BAN


# ===========================================================
#                        Element Domain
# ===========================================================
def element_domain(cell):
    """Return the elements outside the registered 62-element domain."""
    return sorted(set(cell.symbol_set) - ALLOWED)


def edit(parent, action):
    """Apply a validated single-site, whole-orbit or paired-orbit substitution."""
    if element_domain(parent) or any(e["to"] not in ALLOWED for e in action["edits"]):
        raise ValueError("Substitution leaves the element domain")
    try:
        return broad_menu.apply(parent, action, element_tier=tiers.TIER2)
    except ValueError as exc:
        if (
            "p4" in edit_policy.active_flags()
            and action.get("operation") == "co_substitution"
            and str(exc) == "Forbidden substitution"
        ):
            groups = operators.orbits(parent)
            valid_alio = charge_balance.aliovalent_co_actions(parent, groups, set(ALLOWED))
            if action in valid_alio:
                return broad_menu.apply(
                    parent,
                    action,
                    groups,
                    element_tier=tiers.TIER2,
                    allow_aliovalent=True,
                )
        raise


def menu(parent, node, formulas, seen, stats, work, continuation=False):
    """Return ordered (action, structure) pairs, bounded to 36 or 300 proposals."""
    if element_domain(parent):
        raise ValueError("Parent outside the element domain")
    enumerate_actions = expanded_menu if continuation else menus.geometric_menu
    return enumerate_actions(parent, node, formulas, seen, stats)


def precedents(parent, menu, *, history=None, limit=4):
    """Use supplied current-run records in blind mode, including an empty history."""
    if history is not None:
        # Filter by operation first. Rank by system, then element overlap, newest first.
        system, elements = parent["crystal_system"], set(parent["elements"])

        def distance(row):
            """计算候选与目标元素集合之间的差异。"""
            shared = elements.intersection(row["elements"])
            similarity = len(shared) / max(1, len(elements.union(row["elements"])))
            return (
                system != "any" and row["system"] != system,
                -similarity,
                -row["wave"],
            )

        rows = sorted(
            (r for r in history if menu == "any" or r["operation"] == menu),
            key=distance,
        )
        selected = []
        for hit in (True, False):
            group = [r for r in rows if r["proxy_hit"] is hit]
            if group:
                selected.append(group[0])
        return (selected + [r for r in rows if r not in selected])[:limit]
    return []


def investment(entries, strict_ids, work):
    """Bind the installed scientific assets before predicting both crystal representations."""
    return grade_investment(entries, strict_ids)


def route(
    cell,
    *,
    tracker=None,
    depth=0,
    max_moment=None,
    label=None,
    mp_ed=None,
    joint_ed=None
):
    """Return the next admissible tool or the first gate that excludes the parent or candidate."""
    if element_domain(cell):
        return "outside_domain"
    if not condensed(cell):
        return "exploded_cell"
    if max_moment is not None and max_moment >= 0.10:
        return "magnetic"
    if label == "TI_or_TCI" and odd(cell):
        return "filling_inconsistent_TI"
    if joint_ed is not None and reject_sibling(mp_ed, joint_ed):
        return "sibling_competition"
    if tracker is not None and tracker.full(cell):
        return "framework_cap"
    if depth >= 3:
        return "depth_limit"
    return "menu"


# ===========================================================
#                        Tool Registry
# ===========================================================
class ToolRegistry:
    """Dispatch named scientific tools. Describe returns the callable signature and output meaning."""

    tools = {
        "route": (route, "Next action or exclusion reason"),
        "element_domain": (element_domain, "Excluded element symbols"),
        "moments": (
            moments,
            "CHGNet energy/moment prediction and maximum absolute moment",
        ),
        "condensed": (condensed, "Periodic graph connectivity and atomic volume pass"),
        "parity": (odd, "Odd primitive electron count"),
        "joint_hull": (
            DynamicJointHull,
            "MP phase index; add committed siblings, query distance",
        ),
        "frameworks": (
            AnonymousFrameworkTracker,
            "Frozen-order anonymous matching and counts",
        ),
        "reservations": (
            Reservations,
            "Inspect, reserve and refund quota across geometry views",
        ),
        "investment": (
            investment,
            "Per-candidate dual-cell topology and investment decisions",
        ),
        "edit": (edit, "Edited structure for the requested operator"),
        "menu": (menu, "Legal ordered proposals in the fast or continuation window"),
        "controller": (
            FastMenuController,
            "Select eligible frontier nodes and revisit deferred parents",
        ),
        "precedents": (
            precedents,
            "Operation-matched examples from supplied run history",
        ),
    }

    def describe(self):
        """列出各工具的调用参数和输出说明。"""
        return {
            name: dict(inputs=str(signature(fn)), output=description)
            for name, (fn, description) in self.tools.items()
        }

    def call(self, name, **inputs):
        """调用指定的结构处理工具。"""
        return self.tools[name][0](**inputs)
