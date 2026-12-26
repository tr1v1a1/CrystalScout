"""Configure optional search policies and enumerate permitted substitutions within each family."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
from importlib import import_module

from pymatgen.core import Structure

from physics import filling
from physics.filling import _primitive_filling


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


# ===========================================================
#                     Family Substitutions
# ===========================================================
def expanded_family_substitutions(
    allowed_elements: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Add one- and two-step neighbours along each filtered family chain."""
    from physics.element_domain import BAN, MAIN_FAMILIES, TRANSITION_2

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


# ===========================================================
#                   Legacy Policy Interfaces
# ===========================================================
def diagnostic_filling(cell: Structure) -> dict:
    """Use the original primitive-cell lookup when invoked through the old policy interface."""
    return filling.diagnostic_filling(cell, count=_primitive_filling)


def ti_filling_consistent(cell: Structure) -> bool:
    """Preserve the injectable primitive-cell lookup of the old insulating-channel check."""
    return filling.ti_filling_consistent(cell, count=_primitive_filling)


_MOVED = {
    "physics.filling": ("WATANABE_MULT",),
    "physics.edit_geometry": ("scale_structure", "compute_prescale"),
    "physics.charge_balance": (
        "_ANIONS", "_ion_data", "_unique_charges", "_ion_targets", "aliovalent_co_actions",
    ),
    "physics.relaxation": ("_post_relax_invalid_ti", "relax_candidate_vc"),
    "physics.physical_gates": ("clone_hull",),
    "agent.selection": (
        "_CORE_PAIRS", "_physics", "dynamic_slot_cap", "prioritize_unoccupied_framework_seeds",
        "candidate_utility", "prune_visible_menu",
    ),
}


def __getattr__(name):
    """Load moved helpers on demand without loading relaxation models during configuration."""
    for module, names in _MOVED.items():
        if name in names:
            return getattr(import_module(module), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
