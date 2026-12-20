"""Validated, transferable edit recipes. Only registered chemistry supplies replacements."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import islice

import numpy as np
from ase.data import covalent_radii
from pymatgen.core import Composition

from structure_utils import fingerprint

from .. import broad_menu, operators
from ..assets import read, save
from ..campaign_state import stamp
from ..compiler_agent import sandbox
from ..compiler_agent.protocol import geometry
from ..edit_features import descriptor
from ..element_tiers import TIER2
from ..lazy_matcher import LazyMenuAndBucketMatcher
from ..physics.crystal_primitives import el_info, public_row
from ..physics.edit_geometry import (
    check_edit,
    editing_copy,
    inversion_sites,
    resolve,
    view,
)
from ..stage_a.oral_a import active_flags, aliovalent_co_actions, scale_structure
from .decision_protocol import PRESETS
from .goals import FinalGoal, validate_filters
from .library import DOMAIN


# ===========================================================
#                 Configuration and Constants
# ===========================================================
LEGACY_MODES = ("local", "orbit", "pair", "compensate", "ordered_2x")
ORDERED = ("ordered_2x", "ordered_2x_b", "ordered_2x_c", "ordered_2x_shortest")
MODES = (*LEGACY_MODES, *ORDERED[1:], "child_continue")
ROLES = ("any", "lock_network", "inversion", "heavy_inversion", "guest")
ALL = "def predicate(parent, action, child):\n    return True"
VERSION = "macro-v4-portfolio"


# ===========================================================
#                         Phase System
# ===========================================================
@lru_cache(maxsize=256)
def phase_system(formula):
    """Exclude a competing chemical subsystem regardless of the child's stoichiometry."""
    if not isinstance(formula, str) or not 1 <= len(formula) <= 100:
        raise ValueError(
            "avoid_phases expects formulas. Ca11Sb10 excludes every Ca+Sb subsystem."
        )
    try:
        symbols = frozenset(Composition(formula, strict=True).get_el_amt_dict())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "Use formulas in avoid_phases. Ca11Sb10 excludes all Ca+Sb ratios."
        ) from exc
    if not symbols or not symbols <= DOMAIN:
        raise ValueError("Phase outside the element domain")
    return symbols


# ===========================================================
#                            Recipe
# ===========================================================
@dataclass(frozen=True)
class Recipe:
    """保存一条搜索路线的编辑谓词和筛选约束。"""
    predicate: str = ALL
    role: str = "any"
    channel: str = "any"
    gap: float = 0.0
    avoid: tuple = ()
    avoid_phases: tuple = ()
    avoid_swaps: tuple = ()
    avoid_formulas: tuple = ()

    def __post_init__(self):
        """在数据对象建立后检查字段间的约束。"""
        if (
            not all(
                isinstance(seq, (tuple, list)) and all(isinstance(v, str) for v in seq)
                for seq in (
                    self.avoid,
                    self.avoid_phases,
                    self.avoid_swaps,
                    self.avoid_formulas,
                )
            )
            or self.role not in ROLES
            or self.channel not in ("any", "TI_or_TCI", "TSM")
            or type(self.gap) not in (float, int)
            or self.gap != 0
            or not set(self.avoid) <= DOMAIN
        ):
            raise ValueError("Invalid selector")
        for name in ("avoid", "avoid_phases", "avoid_swaps", "avoid_formulas"):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))
        for formula in self.avoid_phases:
            phase_system(formula)
        for pair in self.avoid_swaps:
            symbols = pair.split(">")
            if (
                len(symbols) != 2
                or len(set(symbols)) != 2
                or not set(symbols) <= DOMAIN
            ):
                raise ValueError("Use directed pairs like Ca>Sr in avoid_swaps")
        exact = set()
        for formula in self.avoid_formulas:
            phase_system(formula)
            exact.add(Composition(formula).reduced_formula)
        object.__setattr__(self, "avoid_formulas", tuple(sorted(exact)))
        sandbox.validate_code(self.predicate)

    def exclusion(self, symbols, action=None, formula=None):
        """说明编辑被配方排除的原因。"""
        if set(self.avoid).intersection(symbols):
            return "recipe_avoid"
        if any(phase_system(p).issubset(symbols) for p in self.avoid_phases):
            return "recipe_avoid_phase"
        if (
            self.avoid_swaps
            and action
            and any(
                f"{e['from']}>{e['to']}" in self.avoid_swaps for e in action["edits"]
            )
        ):
            return "recipe_avoid_swap"
        if formula in self.avoid_formulas:
            return "recipe_avoid_formula"
        return None

    @property
    def id(self):
        """返回当前配方的稳定标识。"""
        import ast

        fields = dict(vars(self), predicate=ast.dump(ast.parse(self.predicate)))
        for key in ("avoid_swaps", "avoid_formulas"):
            if not fields[key]:
                del fields[key]  # preserve existing cached recipe identities
        return "r" + stamp(fields)[:12]

    def accepts(self, score):
        """判断静态评估结果是否通过配方的筛选条件。"""
        return self.channel == "any" or score["xbert_class"] == self.channel


def matches_role(cell, action, role, inv):
    """判断当前编辑是否符合配方要求的作用类型。"""
    for edit in action["edits"]:
        if role == "lock_network" and el_info(edit["from"])["is_p_network"]:
            return False
        if role == "guest" and not el_info(edit["from"])["is_guest"]:
            return False
        if role in ("inversion", "heavy_inversion") and not all(
            inv[i] for i in edit["sites"]
        ):
            return False
        if role == "heavy_inversion" and el_info(edit["to"])["Z"] < 50:
            return False
        if edit["to"] not in DOMAIN or any(
            cell[i].specie.symbol != edit["from"] for i in edit["sites"]
        ):
            raise ValueError("Unbound action")
    return True


def axis_matrix(parent, mode):
    """为指定扩胞方向构造晶格变换矩阵。"""
    if mode not in ORDERED:
        raise ValueError("Unknown ordered expansion")
    axis = (
        int(np.argmin(parent.lattice.abc))
        if mode == "ordered_2x_shortest"
        else ORDERED.index(mode)
    )
    return [2 if i == axis else 1 for i in range(3)]


def expand(parent, mode):
    """根据路线的扩胞规则生成编辑晶胞。"""
    base = editing_copy(parent)
    if mode not in MODES:
        raise ValueError("Invalid operator")
    if mode not in ORDERED:
        return base, None
    if len(base) > 16:
        raise ValueError("ordered_2x requires at most 16 sites")
    mapping = [i for i in range(len(base)) for _ in range(2)]
    base.make_supercell(axis_matrix(parent, mode))
    lattice = base.lattice
    if (
        len(base) != len(mapping)
        or len(base) > 32
        or not base.is_ordered
        or not set(base.symbol_set) <= DOMAIN
        or not np.isfinite(base.frac_coords).all()
        or not np.isfinite(lattice.matrix).all()
        or max(lattice.abc) > 100
        or max(lattice.reciprocal_lattice_crystallographic.abc) > 5
        or not 3 <= base.volume / len(base) <= 150
        or len(base.get_neighbor_list(0.65 - 1e-8, exclude_self=False)[0]) > len(base)
    ):
        raise ValueError("Unsupported supercell geometry")
    return base, mapping


# ===========================================================
#              Edit Eligibility and Construction
# ===========================================================
def legal(cell):
    """判断编辑是否满足允许的替位条件。"""
    return check_edit(cell, DOMAIN)["valid"]


def prescale(parent, child):
    """Backtrack the radius estimate until the rounded scale passes all edit gates."""

    def proxy(cell):
        """提取用于预筛的配方参数。"""
        return sum(covalent_radii[s.specie.Z] ** 3 for s in cell)

    scale = float(np.clip((proxy(child) / proxy(parent)) ** (1 / 3), 0.94, 1.06))
    for _ in range(6):
        factor = round(scale, 6)
        if legal(scale_structure(child, factor)):
            return factor
        scale = (1 + scale) / 2
    if not legal(child):
        raise ValueError("No safe scale")
    return 1.0


def candidates(cell, groups, sg):
    """枚举符合配方约束的候选编辑。"""
    # Only the original four generators can supply edits. The last resort is single sites.
    yield "single_site", broad_menu.single_actions(cell, groups, TIER2)
    if sg is not None:
        yield "wyckoff_orbit", operators.WyckoffOrbitSubstitutionOperator().actions(
            cell, groups, TIER2
        )
        yield "co_substitution", operators.CoSubstitutionOperator().actions(
            cell, groups, TIER2
        )
        yield "aliovalent_co", aliovalent_co_actions(cell, groups, set(DOMAIN))


def queue_order(streams):
    """Lazy equivalent of Stage A first-page quotas followed by round-robin continuation."""
    caps = dict(wyckoff_orbit=14, co_substitution=10, aliovalent_co=4, single_site=8)
    order = [k for k in caps if k in streams]
    for i in range(max(caps.values())):
        for kind in order:
            if i < caps[kind]:
                yield from islice(streams[kind], 1)
    active = deque(streams[k] for k in order)
    while active:
        stream = active.popleft()
        pair = next(stream, None)
        if pair is not None:
            yield pair
            active.append(stream)


def construct(
    base, tol, sg, kind, action, score, features, recipe, excluded, seen, peers, stats
):
    """Shared physical gates. Keep exact checks even for plans filtered in advance."""
    child = base.copy()
    for edit in action["edits"]:
        for j in edit["sites"]:
            child.replace(j, edit["to"], properties=base[j].properties)
    child = operators.wrapped(child)
    stats["geometry_checked"] += 1
    check = check_edit(child, DOMAIN)
    for gate in (
        "volume_per_atom",
        "periodic_atoms_too_close",
        "element_dependent_periodic_collision",
    ):
        if (
            gate == "element_dependent_periodic_collision"
            and "collision_directed_pairs" not in check
        ):
            continue
        stats["tested_" + gate] += 1
        if gate in check["reasons"]:
            stats["blocked_" + gate] += 1
    if not check["valid"]:
        stats["reject_" + check["reasons"][0]] += 1
        return None
    if child.composition.reduced_formula in excluded:
        stats["reject_reference_composition"] += 1
        return None
    rejection = (
        recipe.exclusion(child.symbol_set, action, child.composition.reduced_formula)
        if recipe
        else None
    )
    if rejection:
        stats[rejection] += 1
        return None
    same = kind != "single_site"
    _, ct, cds = resolve(child, **({"tolerances": (tol,)} if same else {}))
    if cds is None or (same and cds.number != sg):
        stats["reject_changed_group"] += 1
        return None
    if seen.matches(child, sg=int(cds.number), first_only=True) or peers.matches(
        child, sg=int(cds.number), first_only=True
    ):
        stats["reject_seen_structure"] += 1
        return None
    factor = prescale(base, child) if "p1" in active_flags() else 1.0
    scaled = scale_structure(child, factor)
    peers.add((kind, stamp(action)), child, sg=int(cds.number))
    key = fingerprint(child)
    return (
        dict(
            action=action,
            chem_score=score,
            chem_features=features,
            family=kind,
            prescale=factor,
            edited_hash=key,
            symprec=ct,
            screen_hash=fingerprint(scaled) if abs(factor - 1.0) >= 1e-6 else key,
        ),
        child,
    )


# ===========================================================
#                       Candidate Pages
# ===========================================================
def page(
    parent,
    node,
    mode,
    recipe,
    excluded,
    seen,
    stats,
    charge,
    *,
    limit=36,
    inspect=False,
    single_only=False,
):
    """Use the expanded unedited parent for both the public row and the radius ratio."""
    if mode not in MODES:
        raise ValueError("Invalid operator")
    if mode == "child_continue":
        raise ValueError("Child continuation requires a validated live frontier")
    if mode in ORDERED and (node.get("expanded") or len(parent) > 16):
        stats["supercell_size_or_ancestry"] += 1
        return []
    try:
        base, mapping = expand(parent, mode)
    except ValueError:
        stats["builder_reject"] += 1
        return []
    groups, tol, ds = resolve(base)
    stats[f"parent_tol_{tol}"] += 1
    sg = None if ds is None else int(ds.number)
    if ds is None and (
        recipe and recipe.role != "any" or mode != "local" and mode not in ORDERED
    ):
        stats["missing_role_symmetry"] += 1
        return []
    inv = inversion_sites(base, ds, tol) if recipe and ds is not None else ()
    peers = LazyMenuAndBucketMatcher()
    spent = set(node["spent"]) | set(node.get("examined_local", ()))
    z = sum(base.atomic_numbers) / len(base)

    def actions(kind, source):
        """生成当前配方允许执行的晶体编辑。"""
        ranked = []
        for i, a in enumerate(source):
            if node["substitutions"] + len(a["edits"]) > 4:
                continue
            if mapping is not None:
                sites = a["edits"][0]["sites"]
                a = dict(
                    a,
                    matrix=axis_matrix(parent, mode),
                    source=[mapping[j] for j in sites],
                    images=sites,
                )
            if stamp(a) in spent or not matches_role(
                base, a, recipe.role if recipe else "any", inv
            ):
                continue
            score, features = descriptor(a, len(base), z)
            ranked.append((score, i, a, features))
        for score, _, action, features in sorted(ranked):
            if not charge():
                return
            pair = construct(
                base,
                tol,
                sg,
                kind,
                action,
                score,
                features,
                recipe,
                excluded,
                seen,
                peers,
                stats,
            )
            if pair is not None:
                yield pair

    allowed = {
        "orbit": "wyckoff_orbit",
        "pair": "co_substitution",
        "compensate": "aliovalent_co",
        **dict.fromkeys(ORDERED, "single_site"),
    }.get(mode)
    sources = candidates(base, groups, None if single_only else sg)
    streams = {
        kind: actions(kind, source)
        for kind, source in sources
        if not allowed or kind == allowed
    }
    pairs = list(islice(queue_order(streams), limit))
    if not recipe or not pairs or (recipe.predicate == ALL and not inspect):
        return pairs
    try:
        left = view(base)
        rows = [public_row(left, a["family"], view(c)) for a, c in pairs]
    except ValueError:
        stats["missing_public_geometry"] += len(pairs)
        return []
    if inspect:
        return rows
    flags = sandbox.run_many([recipe.predicate], rows)
    stats["recipe_excluded"] += sum(not v for v, in flags)
    return [pair for pair, (v,) in zip(pairs, flags, strict=True) if v]


# ===========================================================
#                      Recipe Compilation
# ===========================================================
def compile_recipe(spec, lib, ids, mode, excluded, charge, *, route=None, protect=()):
    """验证工具提交的配方并编译可复用谓词。"""
    recipe = Recipe(**spec)
    if mode not in MODES or not ids:
        raise ValueError("Empty or invalid route")
    if route is not None:
        if set(recipe.avoid).intersection(route.required) or any(
            phase_system(p).issubset(route.required) for p in recipe.avoid_phases
        ):
            raise ValueError(
                "Avoidance blocks required elements. avoid_phases excludes all ratios. Remove the conflict."
            )
        return route.compile(recipe, ids, mode, protect)
    rows = []
    seen = LazyMenuAndBucketMatcher()
    sample = ids[:: max(1, (len(ids) + 95) // 96)][:96]
    roots = set()
    for k in sample:
        part = page(
            lib.cell(k),
            dict(spent=[], substitutions=0),
            mode,
            recipe,
            excluded,
            seen,
            Counter(),
            charge,
            limit=2,
            inspect=True,
        )
        if part:
            roots.add(k)
            rows.extend(part)
    result = sandbox.run_many([recipe.predicate], rows)
    pos, neg = [], []
    for row, (ok,) in zip(rows, result, strict=True):
        (pos if ok else neg).append(row)
    reply = dict(
        inspected=len(rows),
        roots=len(roots),
        hits=len(pos),
        rate=round(len(pos) / len(rows), 4) if rows else None,
        positive=[geometry(x) for x in pos[:3]],
        negative=[geometry(x) for x in neg[:3]],
        electronic="pending",
    )
    if not pos:
        return None, dict(reply, status="empty")
    return recipe, dict(reply, status="ok", recipe_id=recipe.id)


# ===========================================================
#                         Recipe Cache
# ===========================================================
class RecipeCache:
    """Only reuse a validated opening and its independent terminal contract."""

    def __init__(self, path, goal, revision, *, ranked=False):
        """Initialize RecipeCache state and dependencies."""
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("A nonempty goal is required")
        self.key = dict(
            text=goal.strip(), revision=revision, schema=VERSION, ranked=ranked
        )
        if path.name.startswith("recipes_mp_"):
            self.key["scope"] = path.name
        self.path = path / (stamp(self.key)[:24] + ".json")
        self.status = "not checked"

    def store(self, filters, mode, recipe, final_goal, pool_id, *, preset="balanced", local_share=None, expansion=None):
        """将已验证的配方和冻结目标写入缓存。"""
        if mode not in MODES or not isinstance(final_goal, FinalGoal):
            raise ValueError(
                "An opening requires a frozen final goal and a known operator"
            )
        self.check_policy(mode, final_goal, preset, recipe)
        from .portfolio import Portfolio
        Portfolio(mode, local_share, expansion, 40)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        opening = dict(
            filters=validate_filters(filters, search=True),
            pool_id=pool_id,
            mode=mode,
            spec=asdict(recipe),
            recipe_id=recipe.id,
        )
        if local_share is not None or expansion is not None:
            opening.update(local_share=local_share, expansion=expansion)
        if self.key.get("scope", "").endswith("_tools") or self.key["ranked"]:
            opening["preset"] = preset
        save(
            self.path,
            dict(key=self.key, opening=opening, final_goal=asdict(final_goal)),
        )
        self.status = f"{self.status}. Stored validated opening and frozen goal"

    def check_policy(self, mode, goal, preset, recipe):
        """核对缓存配方是否符合当前搜索策略。"""
        scope = self.key.get("scope", "")
        if preset not in PRESETS or (
            not self.key["ranked"] and not scope.endswith("_tools")
            and (mode not in LEGACY_MODES or preset != "balanced")
        ):
            raise ValueError("Cached strategy is unavailable in this search")

    def inspect(self):
        """查看已有配方及其适用条件。"""
        try:
            data = read(self.path)
            if data["key"] != self.key:
                raise ValueError("goal text, revision or schema changed")
            goal = FinalGoal.from_tool(data["final_goal"])
            first = data["opening"]
            recipe = Recipe(**first["spec"])
            self.check_policy(first["mode"], goal, first.get("preset", "balanced"), recipe)
            if (
                first["mode"] not in MODES
                or recipe.id != first["recipe_id"]
                or not isinstance(first["pool_id"], str)
            ):
                raise ValueError("invalid opening identity")
            opening = dict(
                filters=validate_filters(first["filters"], search=True),
                mode=first["mode"],
                pool_id=first["pool_id"],
                recipe_id=recipe.id,
                spec=asdict(recipe),
            )
            if "local_share" in first or "expansion" in first:
                from .portfolio import Portfolio
                Portfolio(first["mode"], first["local_share"], first["expansion"], 40)
                opening.update(local_share=first["local_share"], expansion=first["expansion"])
            if "preset" in first:
                opening["preset"] = first["preset"]
        except FileNotFoundError:
            self.status = (
                "miss for this goal text, revision, schema and ranking setting"
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.status = f"invalid cache: {exc}"
        else:
            self.status = "record valid, pending pool and recipe check"
            return goal, opening
        return None

    def load(self, record, route):
        """读取并核对已有记录的适用条件。"""
        goal, opening = record
        lib = route.lib
        try:
            pool = lib.search_library(opening["filters"])
            if pool["pool_id"] != opening["pool_id"] or not pool["roots"]:
                raise ValueError("mother pool changed or empty")
            goal.check_example(lib.cell(lib.pools[pool["pool_id"]][0]))
            route.required = set(goal.elements)
            recipe, report = compile_recipe(
                opening["spec"],
                lib,
                lib.pools[pool["pool_id"]],
                opening["mode"],
                route.excluded,
                route.charge,
                route=route,
            )
            if recipe is None:
                raise ValueError(report["status"])
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
            self.status = f"revalidation failed: {exc}"
            route.required.clear()
            route.book = None
            return None
        self.status = "hit, revalidated"
        return dict(opening, reason="cached")
