"""Plan substitutions without constructing edited structures. Counts precede geometry."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from time import monotonic, time

import numpy as np
from ase.data import atomic_numbers
from pymatgen.core import Composition, Structure

from agent.menus import physical_protection
from memory.campaign_state import stamp
from memory.reservations import geometry_key
from memory.structure_index import LazyMenuAndBucketMatcher
from physics.assets import read
from physics.crystal_primitives import public_row
from physics.edit_features import descriptor
from physics.edit_geometry import inversion_sites, resolve, view
from physics.structures import structure_digest
from tools.compiler import sandbox
from tools.compiler.protocol import geometry
from tools.compiler.recipe import (
    ALL,
    ORDERED,
    axis_matrix,
    candidates,
    construct,
    expand,
    matches_role,
    queue_order,
)
from tools.compiler.recipe import page as recipe_page


# ===========================================================
#                 Configuration and Constants
# ===========================================================
KINDS = dict(
    orbit="wyckoff_orbit",
    pair="co_substitution",
    compensate="aliovalent_co",
    single="single_site",
    ordered_2x="single_site",
)
SCAN_LIMIT = 250_000
WIDTH = 36


# ===========================================================
#                Composition and Edit Planning
# ===========================================================
@lru_cache(maxsize=32768)
def formula(counts):
    """取晶胞的约化化学式。"""
    return Composition(dict(counts)).reduced_formula


def plan_row(left, kind, symbols, primitive=None):
    """组装派生编辑对应的公开谓词输入。"""
    z = [atomic_numbers[s] for s in symbols]
    child = dict(Z=z, symbols=symbols, num_sites=len(z))
    if primitive is not None and kind != "single_site":
        # A bijection on species preserves the entire equality partition, including
        # translations. Merely replacing an orbit does not guarantee this.
        pairs = set(zip(left["Z"], z, strict=True))
        if len(pairs) == len(set(left["Z"])) == len(set(z)):
            for key in (
                "space_group",
                "crystal_system",
                "point_group",
                "is_centrosymmetric",
                "watanabe_mult",
                "equivalent_atoms",
                "wyckoffs",
                "conv_multiplicities",
                "site_symmetries",
                "site_has_inversion",
            ):
                child[key] = left[key]
            child["primitive_electrons"] = sum(
                dict(zip(primitive, z, strict=True)).values()
            )
    return public_row(left, kind, child)


# ===========================================================
#                         Edit Records
# ===========================================================
@dataclass
class Edit:
    """保存编辑操作、作用位置和替位信息。"""
    mode: str
    action: dict
    key: str
    score: float
    features: list


# ===========================================================
#               Parent Structures and Prechecks
# ===========================================================
@dataclass
class Parent:
    """将母体晶胞与其用于编辑的几何信息关联。"""
    cell: Structure
    tol: float
    sg: int
    left: dict


def precheck(gates, base):
    """在展开完整编辑前应用可提前判定的门控条件。"""
    # Same wrapped geometry as construct(), without registering a ticket.
    key = geometry_key(base)
    prim = gates.raw.primitive(key, base)
    return key, gates.planning.precheck(key, prim)


# ===========================================================
#                           Frontier
# ===========================================================
class Frontier:
    """维护可编辑节点、待检操作与已消耗的路线供给。"""
    def __init__(self, route, recipe, mode="local", *, focused=False):
        """Initialize Frontier state and dependencies."""
        self.mode, self.focused = mode, focused
        self.scan_limit = SCAN_LIMIT
        self.defer_predicate = False
        self.expansion = mode if mode in ORDERED else "ordered_2x"
        self.route, self.rule = route, recipe
        self.stats = route.stats
        self.parents = {}
        self.by_node = defaultdict(lambda: defaultdict(list))
        self.scanned = set()
        self.cut = False
        self.closed = set(route.closed_by_rule.get(recipe.id, ()))
        self.windows = {}
        self.pending = []

    def _flush(self):
        """批量计算待处理谓词并更新可用编辑。"""
        if not self.pending:
            return
        rows = [row for _, _, row in self.pending]
        tick = monotonic()
        try:
            result = sandbox.run_many([self.rule.predicate], rows, partial=True)
        except sandbox.Rejected:
            # The complete isolated evaluator remains mandatory, including on timeout.
            self.stats["plan_fallback"] += len(rows)
            result = [[None]] * len(rows)
        self.stats["plan_processes"] += 1
        self.stats["plan_ms"] += round((monotonic() - tick) * 1000)
        self.stats["plan_rows"] += len(rows)
        for (node, edit, row), (flag,) in zip(self.pending, result, strict=True):
            if flag is False:
                self.stats["early_predicate"] += 1
                if self.route.decisions:
                    self.route.decisions.rejected_plan(node, edit.action, row)
            else:
                self.stats["plan_unknown"] += int(flag is None)
                self.by_node[node][edit.mode].append(edit)
        self.pending.clear()

    def extend(self, nodes):
        """将新发现的编辑补入当前前沿。"""
        for node in nodes:
            ident = node["id"]
            if (
                ident in self.scanned
                or node["depth"] >= 3
                or node["substitutions"] >= 4
            ):
                continue
            if self.cut or time() >= self.route.deadline:
                self.cut = True
                break
            self.scanned.add(ident)
            raw = read(node["path"])
            if self.mode == "child_continue" and (
                not node["depth"] or structure_digest(raw) != node.get("verified_final")
            ):
                raise ValueError("Child must match its admitted relaxed final")
            parent = Structure.from_dict(raw)
            if not self.focused or self.mode not in ORDERED:
                self._scan(node, parent, False)
            if self.mode != "child_continue" and (
                not self.focused or self.mode in ORDERED
            ):
                if node.get("expanded") or len(parent) > 16:
                    self.stats["supercell_size_or_ancestry"] += 1
                elif not self.cut:
                    self._scan(node, parent, True)
        self._flush()

    def _scan(self, node, parent, doubled):
        """扫描母体上尚未检查的编辑。"""
        ident = node["id"]
        try:
            base, mapping = expand(parent, self.expansion if doubled else "local")
        except ValueError:
            self.stats["plan_builder_reject"] += 1
            return
        groups, tol, ds = resolve(base)
        if ds is None and (
            self.rule.predicate != ALL
            or self.rule.role != "any"
            or self.mode == "child_continue"
            or doubled
        ):
            self.stats["plan_missing_symmetry"] += 1
            return
        sg = None if ds is None else int(ds.number)
        inv = () if ds is None else inversion_sites(base, ds, tol)
        primitive = None
        if (
            not doubled
            and tol == 0.10
            and np.array_equal(base.frac_coords, np.mod(base.frac_coords, 1.0))
        ):
            primitive = ds.mapping_to_primitive
        original = [s.specie.symbol for s in base]
        z = sum(base.atomic_numbers) / len(base)
        spent = set(node["spent"])
        record = Parent(base, tol, sg, None)
        for kind, source in candidates(base, groups, sg):
            if doubled and kind != "single_site":
                break
            mode = (
                "ordered_2x"
                if doubled
                else next(m for m, k in KINDS.items() if k == kind)
            )
            if (
                self.focused or self.mode == "child_continue"
            ) and mode not in modes_for(self.mode):
                continue
            for a in source:
                if (
                    self.stats["plan_scans"] >= self.scan_limit
                    or time() >= self.route.deadline
                ):
                    self.cut = True
                    return
                self.stats["plan_scans"] += 1
                if node["substitutions"] + len(a["edits"]) > 4:
                    self.stats["early_depth"] += 1
                    continue
                if doubled:
                    sites = a["edits"][0]["sites"]
                    a = dict(
                        a,
                        matrix=axis_matrix(parent, self.expansion),
                        source=[mapping[j] for j in sites],
                        images=sites,
                    )
                if not matches_role(base, a, self.rule.role, inv):
                    self.stats["early_role"] += 1
                    continue
                symbols = original.copy()
                for e in a["edits"]:
                    for j in e["sites"]:
                        symbols[j] = e["to"]
                amounts = Counter(symbols)
                if not self.route.required.issubset(amounts):
                    self.stats["early_required"] += 1
                    continue
                reduced = formula(tuple(sorted(amounts.items())))
                reason = self.rule.exclusion(amounts, a, reduced)
                if reason:
                    self.stats[reason] += 1
                    continue
                if reduced in self.route.excluded:
                    self.stats["early_reference"] += 1
                    continue
                key = stamp(a)
                if key in spent:
                    self.stats["early_spent"] += 1
                    continue
                self.parents[ident, doubled] = record
                edit = Edit(mode, a, key, *descriptor(a, len(base), z))
                if self.rule.predicate == ALL or self.defer_predicate:
                    self.by_node[ident][mode].append(edit)
                    continue
                if record.left is None:
                    record.left = view(base)
                row = plan_row(record.left, kind, symbols, primitive)
                self.pending.append((ident, edit, row))
                if len(self.pending) == 48:
                    self._flush()

    def available(self, node, mode):
        """判断当前前沿是否仍有候选可供派工。"""
        spent = set(node["spent"])
        ident = node["id"]
        return [
            e
            for e in self.by_node.get(ident, {}).get(mode, ())
            if e.key not in spent and (ident, mode, e.key) not in self.closed
        ]

    def identities(self, nodes, modes):
        """提取已登记编辑的身份键。"""
        # Only committed quotas can rule out an action for a whole wave. The
        # reservation ledger may still contain tickets from the preceding batch.
        gates = self.route.gates
        protected = physical_protection(self.route.state) if gates is not None else {}
        active = set()
        for node in nodes:
            ident = node["id"]
            if protected and not protected[node["root"]]["available"]:
                continue
            full = {}
            for mode in modes:
                edits = self.available(node, mode)
                if not edits:
                    continue
                doubled = mode == "ordered_2x"
                if gates is not None and doubled not in full:
                    base = self.parents[ident, doubled].cell
                    full[doubled] = any(
                        t.full(base) for t in (gates.raw, gates.input, gates.final)
                    )
                if not full.get(doubled):
                    active.update((ident, mode, e.key) for e in edits)
        return active

    def counts(self, nodes):
        """统计各类编辑的可用数量。"""
        counts = Counter(m for _, m, _ in self.identities(nodes, KINDS))
        data = {"N_" + m: counts[m] if not self.cut else None for m in KINDS}
        if self.focused:
            for m in KINDS.keys() - set(modes_for(self.mode)):
                data["N_" + m] = None
        if self.cut:
            data["scanned_only"] = dict(counts)
        return data

    def order(self, node, mode):
        """确定本轮访问候选的先后顺序。"""
        streams = {}
        for m in modes_for(mode):
            seq = sorted(self.available(node, m), key=lambda e: e.score)
            streams[KINDS[m]] = iter(seq)
        return queue_order(streams)

    def window(self, node, mode):
        """截取当前可供调度的候选窗口。"""
        ident = node["id"]
        if ident not in self.windows:
            self.windows[ident] = deque(self.order(node, mode))
        queue = self.windows[ident]
        if node["spent"]:
            spent = set(node["spent"])
            self.windows[ident] = queue = deque(e for e in queue if e.key not in spent)
        return queue

    def build(self, ident, edit, seen, peers, stats):
        """根据当前约束构建可用的编辑集合。"""
        p = self.parents[ident, edit.mode == "ordered_2x"]
        kind = KINDS[edit.mode]
        if self.route.required:
            symbols = [site.specie.symbol for site in p.cell]
            for e in edit.action["edits"]:
                for i in e["sites"]:
                    symbols[i] = e["to"]
            absent = not self.route.required.issubset(symbols)
            self.stats["irrelevant_constructed"] += int(absent)
            if absent:
                raise AssertionError("Invalid planned composition")
        result = construct(
            p.cell,
            p.tol,
            p.sg,
            kind,
            edit.action,
            edit.score,
            edit.features,
            self.rule,
            self.route.excluded,
            seen,
            peers,
            stats,
        )
        if result and not self.route.required.issubset(result[1].symbol_set):
            raise AssertionError("Edited composition disagrees with plan")
        return result

    def take(self, node, mode, seen):
        """从前沿取出尚未耗用的编辑。"""
        ident = node["id"]
        window = self.window(node, mode)
        peers = LazyMenuAndBucketMatcher()
        pairs = []
        checked = 0
        while window and checked < WIDTH and self.route.charge():
            # 先扣除枚举预算再推进游标，预算耗尽时保留下一项。
            edit = window.popleft()
            checked += 1
            self.closed.add((ident, edit.mode, edit.key))
            result = self.build(ident, edit, seen, peers, self.stats)
            if result:
                pairs.append((edit, result))
        self.stats["pages"] += 1
        if pairs and self.rule.predicate != ALL:
            parent = self.parents[ident, mode in ORDERED].left
            rows = [public_row(parent, a["family"], view(c)) for _, (a, c) in pairs]
            flags = sandbox.run_many([self.rule.predicate], rows)
            self.stats["final_processes"] += 1
            self.stats["recipe_excluded"] += sum(not v for v, in flags)
            if self.route.decisions:
                for (_, (item, cell)), (flag,) in zip(pairs, flags, strict=True):
                    if not flag:
                        self.route.decisions.blocked(node, "predicate", item, cell)
            pairs = [p for p, (v,) in zip(pairs, flags, strict=True) if v]
        self.stats["passed_predicate"] += len(pairs)
        if not pairs and window:
            self.stats["empty_with_next"] += 1
        return [p for _, p in pairs]

    def restore(self, node, mode, catalog):
        """从已记录的候选目录恢复该节点的前沿。"""
        # 仅重开未派工的编辑，清除分页缓存后按原顺序继续，已用动作保持关闭。
        ident = node["id"]
        keep = {stamp(a["action"]) for a, _ in catalog}
        for m in modes_for(mode):
            for e in self.by_node[ident][m]:
                if e.key in keep:
                    self.closed.discard((ident, m, e.key))
        self.windows.pop(ident, None)


# ===========================================================
#                Route Modes and Eligible Nodes
# ===========================================================
def modes_for(mode):
    """将路线模式展开为允许的编辑通道。"""
    if mode in ORDERED:
        return ("ordered_2x",)
    if mode == "child_continue":
        return ("orbit", "pair", "compensate")
    return ("orbit", "pair", "compensate", "single") if mode == "local" else (mode,)


def eligible_nodes(state, roots, mode):
    """筛出未耗尽预算且可以继续派生的节点。"""
    nodes = [n for n in state["nodes"] if n["root"] in roots]
    if mode != "child_continue":
        return nodes
    admitted = {r["id"]: r for r in state["healthy"]}
    labels = {r["candidate_id"]: r for r in state["target_rows"]}
    children = []
    for node in nodes:
        item = admitted.get(node["id"])
        label = labels.get(node["id"])
        if (
            item
            and label
            and 0 < node["depth"] < 3
            and node["substitutions"] < 4
            and not node.get("retired")
            and item["root"] == node["root"] == label["root_id"]
            and node["path"] == item["input_path"]
            and item.get("final_sha256")
            and label.get("quality_passed") is True
            and label["Ed"] <= 0.05
            and label["topology"]["predicted_class"] in ("TI_or_TCI", "TSM")
        ):
            # Share the spent-action list, but never overwrite the immutable input path.
            children.append(
                dict(node, path=item["final_path"], verified_final=item["final_sha256"])
            )
    return children


def inspect_recipe(route, recipe, ids, mode, protect):
    """Compile against the actual wave state, never treat a sample miss as exhaustion."""
    book = Frontier(route, recipe, mode, focused=getattr(route, "focused", False))
    selected, comparison = set(ids), set(protect)
    nodes = eligible_nodes(route.state, selected | comparison, mode)
    book.extend(nodes)
    current = [n for n in nodes if n["root"] in selected]
    choices = modes_for(mode)
    active = book.identities(current, choices)
    reply = book.counts(current)
    reply["plan_upper"] = None if book.cut else len(active)
    if comparison and book.cut and selected < comparison:
        return None, dict(reply, status="unknown_supply")
    if comparison and not book.cut:
        old = book.identities([n for n in nodes if n["root"] in comparison], choices)
        if active < old:
            return None, dict(reply, status="narrowed", lost_actions=len(old - active))
    if not active and not book.cut:
        return None, dict(reply, status="empty", hits=0)
    # Probe at most two actions per live node. All construction is debited.
    rows = []
    stats = Counter()
    probed = 0
    active_nodes = {ident for ident, _, _ in active}
    for n in current:
        if probed >= 96 or route.used >= route.cap:
            break
        if n["id"] not in active_nodes:
            continue
        peers = LazyMenuAndBucketMatcher()
        count = 0
        for edit in islice(book.order(n, mode), 2):
            if not route.charge():
                break
            count += 1
            pair = book.build(n["id"], edit, route.seen, peers, stats)
            if pair:
                a, c = pair
                p = book.parents[n["id"], mode in ORDERED]
                rows.append(public_row(p.left or view(p.cell), a["family"], view(c)))
        probed += int(count > 0)
    route.stats["compile_constructed"] += stats["geometry_checked"]
    route.stats["compile_rows"] += len(rows)
    flags = sandbox.run_many([recipe.predicate], rows) if rows else []
    pos = [row for row, (v,) in zip(rows, flags, strict=True) if v]
    route.stats["compile_hits"] += len(pos)
    route.book = book
    return recipe, dict(
        reply,
        status="ok" if pos else "sample_empty",
        roots=probed,
        inspected=len(rows),
        hits=len(pos),
        recipe_id=recipe.id,
        positive=[geometry(r) for r in pos[:2]],
        electronic="pending",
    )


def page(
    parent, node, excluded, seen, stats, charge, *, limit=WIDTH, single_only=False
):
    """取当前路线的一页可执行编辑。"""
    return recipe_page(
        parent,
        node,
        "local",
        None,
        excluded,
        seen,
        stats,
        charge,
        limit=limit,
        single_only=single_only,
    )


# ===========================================================
#                     Legacy Route Access
# ===========================================================
def __getattr__(name):
    """Resolve the former route classes without importing the dispatcher at startup."""
    if name in ("Route", "Companion"):
        from agent import routes

        return getattr(routes, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
