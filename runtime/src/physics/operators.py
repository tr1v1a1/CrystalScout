"""完整对称轨道替换；生成的每一个结构经过与基线一致的周期几何检查。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from itertools import combinations, product

from pymatgen.core import Element, Species, Structure

from physics.assets import RULES
from physics.edit_geometry import editing_copy, resolve
from physics.element_domain import DEFAULT_TIER, get_tier
from physics.structures import validate_geometry


# ===========================================================
#                 Configuration and Constants
# ===========================================================
LIMITS = {**RULES["limits"], "max_atoms": 32}


GEOMETRY = {"covalent_radius_factor": 0.65}


# ===========================================================
#             Periodic Coordinates and Site Edits
# ===========================================================
def wrapped(cell):
    """将周期坐标映射至基本胞，保留物种、氧化态和附属属性。"""
    return Structure(
        cell.lattice,
        cell.species,
        cell.frac_coords,
        to_unit_cell=True,
        site_properties=cell.site_properties,
    )


def orbits(cell):
    """以输入胞的原始位点编号列出等价轨道。"""
    groups, _, symmetry = resolve(cell)
    if symmetry is None:
        raise ValueError("Unresolved parent symmetry")
    return groups


def legal(cell, element_tier=DEFAULT_TIER):
    """检查当前运行允许的元素、原子数、体积与周期像碰撞。"""
    limits = {**LIMITS, "allowed_elements": get_tier(element_tier).allowed_elements}
    return validate_geometry(cell, limits, GEOMETRY)["valid"]


def apply(
    parent, action, groups=None, element_tier=DEFAULT_TIER, *, allow_aliovalent=False
):
    """验证轨道、元素与对称性，再在独立副本实施替换。

    Args:
        parent: 有序的输入结构。
        action: 用源元素和全部位点编号绑定的一个或两个替换。
        groups: 同一父代的已缓存等价轨道。
    Returns:
        通过几何和空间群检查的子代。
    Raises:
        ValueError: 动作、元素或几何不合法。
    """
    tier = get_tier(element_tier)
    if not {s.specie.symbol for s in parent} <= set(tier.allowed_elements):
        raise ValueError("Parent outside element tier")
    kind = action["operation"]
    count = {"wyckoff_orbit": 1, "co_substitution": 2}.get(kind)
    edits = action["edits"]
    if count != len(edits):
        raise ValueError("Incorrect edit count")
    valid_groups = set(orbits(parent) if groups is None else groups)
    child = editing_copy(parent)
    used = set()
    charged = action.get("charge_mode") == "explicit"
    if charged and kind != "co_substitution":
        raise ValueError("Formal charge compensation requires two orbits")
    delta = 0
    for edit in edits:
        sites = tuple(edit["sites"])
        old, new = edit["from"], edit["to"]
        if sites not in valid_groups or used.intersection(sites) or old == new:
            raise ValueError("Incomplete orbit, overlap or forbidden substitution")
        if charged:
            valence = edit["target_oxidation_state"]
            if (
                new not in tier.allowed_elements
                or valence not in Element(new).common_oxidation_states
                or any(not hasattr(parent[i].specie, "oxi_state") for i in sites)
            ):
                raise ValueError("Unverified formal valence")
            delta += sum(valence - parent[i].specie.oxi_state for i in sites)
        elif allow_aliovalent:
            # 仅对经唯一形式价与电荷平衡预检的异价双轨道队列放行跨族目标，仍严守 62 元素白名单
            if kind != "co_substitution" or new not in tier.allowed_elements:
                raise ValueError("Forbidden aliovalent substitution")
        elif new not in tier.substitutions.get(old, ()):
            raise ValueError("Forbidden substitution")
        if any(parent[i].specie.symbol != old for i in sites):
            raise ValueError("Source species mismatch")
        used.update(sites)
        for i in sites:
            # 同族元素视为等价替位；若输入含显式形式价，转移原位点形式价。
            specie = parent[i].specie
            if charged or hasattr(specie, "oxi_state"):
                target = Species(new, valence if charged else specie.oxi_state)
            else:
                target = new
            child.replace(i, target, properties=child[i].properties)
    if abs(delta) > 1e-8:
        raise ValueError("Unbalanced formal charge")
    child = wrapped(child)
    if not legal(child, element_tier):
        raise ValueError("Invalid edit geometry")
    _, tol, original = resolve(parent)
    if original is None:
        raise ValueError("Unresolved parent symmetry")
    _, _, edited = resolve(child, tolerances=(tol,))
    if edited is None or original.number != edited.number:
        raise ValueError("Geometry or original space group changed")
    return child


# ===========================================================
#                  Wyckoff Orbit Substitution
# ===========================================================
class WyckoffOrbitSubstitutionOperator:
    """用白名单中的同族元素替换一整组等价原子。"""

    def actions(self, parent, groups, element_tier=DEFAULT_TIER):
        """列出完整轨道的同族替换。"""
        subs = get_tier(element_tier).substitutions
        for sites in groups:
            old = parent[sites[0]].specie.symbol
            for new in subs.get(old, ()):
                yield {
                    "operation": "wyckoff_orbit",
                    "edits": [{"sites": list(sites), "from": old, "to": new}],
                }


# ===========================================================
#                    Coupled Substitutions
# ===========================================================
class CoSubstitutionOperator:
    """两条不同轨道协同同族替换，保持显式形式电荷；缺失价态时只作同族假设。"""

    def __init__(self, charge_targets=None):
        """显式形式价模式接受源元素到（目标元素、目标价态）的候选表。"""
        self.charge_targets = charge_targets

    def actions(self, parent, groups, element_tier=DEFAULT_TIER):
        """按两轨道组合给出同时替换，不将几何通过解读为电中性实证。"""
        tier = get_tier(element_tier)
        subs = tier.substitutions
        for first, second in combinations(groups, 2):
            a, b = parent[first[0]].specie.symbol, parent[second[0]].specie.symbol
            if self.charge_targets is not None:
                for (x, vx), (y, vy) in product(
                    self.charge_targets.get(a, ()), self.charge_targets.get(b, ())
                ):
                    if x not in tier.allowed_elements or y not in tier.allowed_elements:
                        continue
                    old = [parent[i].specie for i in (*first, *second)]
                    if (
                        all(hasattr(s, "oxi_state") for s in old)
                        and abs(
                            vx * len(first)
                            + vy * len(second)
                            - sum(s.oxi_state for s in old)
                        )
                        < 1e-8
                    ):
                        yield {
                            "operation": "co_substitution",
                            "charge_mode": "explicit",
                            "edits": [
                                {
                                    "sites": list(first),
                                    "from": a,
                                    "to": x,
                                    "target_oxidation_state": vx,
                                },
                                {
                                    "sites": list(second),
                                    "from": b,
                                    "to": y,
                                    "target_oxidation_state": vy,
                                },
                            ],
                        }
                continue
            for x, y in product(subs.get(a, ()), subs.get(b, ())):
                yield {
                    "operation": "co_substitution",
                    "edits": [
                        {"sites": list(first), "from": a, "to": x},
                        {"sites": list(second), "from": b, "to": y},
                    ],
                }
