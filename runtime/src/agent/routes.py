"""Coordinate per-wave route plans and shared physical budgets."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from time import time

from agent import menus, selection
from agent.portfolio import Portfolio, deep_first
from memory import frontier
from memory.campaign_state import stamp
from memory.frontier import WIDTH, Frontier, eligible_nodes, inspect_recipe, precheck
from memory.reservations import geometry_key
from tools.compiler.recipe import ORDERED


# ===========================================================
#                       Companion Routes
# ===========================================================
@dataclass
class Companion:
    """Only the cursor and edit book differ. Both routes share all physical budgets."""

    mode: str
    book: Frontier
    queue: deque
    pending: dict = field(default_factory=dict)
    waiting: set = field(default_factory=set)


# ===========================================================
#                 Route Planning and Dispatch
# ===========================================================
class Route:
    """One wave. Persistent gates and the static cache are owned by the campaign."""

    baseline = False

    def __init__(self, lib, deadline, raw, static, cache, *, ablation=None, rng=None):
        """Initialize Route state and dependencies."""
        self.ablation = ablation
        self.rng = rng
        self.lib = lib
        self.deadline = deadline
        self.used = 0
        self.cap = raw
        self.static_start = len(cache)
        self.static_end = len(cache) + static
        self.static_used = 0
        self.stats = Counter()
        self.failures = []
        self.queue = deque()
        self.examined = set()
        self.pending = {}
        self.checked = set()
        self.waiting = set()
        self.full = set()
        self.identity = ["default", "local", "original"]
        self.preferred = set()
        self.ledger_bytes = 300
        self.book = None
        self.mode = "local"
        self.partner = None
        self.portfolio = None
        self.required = set()
        self.initial_counts = {}
        self.closed_by_rule = {}
        self.gates = None
        self.decisions = None
        self.focused = False

    def context(self, state, seen, excluded, goal, previous=None, gates=None):
        """组装当前路线执行所需的上下文。"""
        self.state, self.seen, self.excluded = state, seen, excluded
        self.required = set(goal.elements) if goal else set()
        self.gates = gates
        self.previous_rule = previous.recipe if previous and previous.book else None
        if previous and previous.book:
            self.closed_by_rule = previous.closed_by_rule.copy()
            # Deferred static inputs have not been judged. They are still candidates
            # if a new operator draws on the same queue via local.
            closed = self.closed_by_rule.setdefault(previous.recipe.id, set()).copy()
            for lane in previous.lanes().values():
                pending = {(i, stamp(a["action"])) for i, pairs in lane.pending.items() for a, _ in pairs}
                closed.update((i, m, key) for i, m, key in lane.book.closed if (i, key) not in pending)
            self.closed_by_rule[previous.recipe.id] = closed

    def lanes(self):
        """列出本轮参与调度的编辑通道。"""
        result = {self.mode: self}
        if self.partner:
            result[self.partner.mode] = self.partner
        return result

    def start_wave(self, seats):
        """为新的搜索波次重置计数和临时状态。"""
        if not self.book:
            return
        self.portfolio = Portfolio(self.mode, *self.split, seats)
        secondary = next((m for m, n in self.portfolio.target.items() if n and m != self.mode), None)
        if secondary is None:
            self.partner = None
        elif not self.partner or self.partner.mode != secondary:
            # The second book only scans parents on demand, not the full pool again.
            ids = deque(self.lib.rotation(self.members, Counter(), {}, directed=True))
            ids.extend(n["id"] for n in self.active_nodes() if n["depth"])
            self.partner = Companion(secondary, Frontier(self, self.recipe, secondary, focused=True), ids)
        else:
            self.partner.book.route, self.partner.book.stats = self, self.stats

    def compile(self, recipe, ids, mode, protect=()):
        """将配方和母体选择编译为可派工的路线。"""
        return inspect_recipe(self, recipe, ids, mode, protect)

    def active_nodes(self):
        """筛出当前可以继续搜索的前沿节点。"""
        return eligible_nodes(self.state, self.members, self.mode)

    def refresh(self):
        """根据最新结果刷新实际可用的编辑供给。"""
        nodes = self.active_nodes()
        self.book.extend(nodes)
        return nodes

    def reach(self):
        """评估当前路线能够覆盖的候选范围。"""
        nodes = self.refresh()
        remaining = self.book.counts(nodes)
        pending = sum(map(len, self.pending.values()))
        return dict(remaining, pending=pending, truncated=self.book.cut)

    def planned_page(self, n, gates, seen, lane=None):
        """取得满足当前派工约束的一页计划。"""
        lane = lane or self
        if lane is not self:
            lane.book.extend([n])
        ident = n["id"]
        window = lane.book.window(n, lane.mode)
        queued = len(lane.pending.get(ident, ()))
        if not window and not queued:
            return [], None
        base = lane.book.parents[ident, lane.mode in ORDERED].cell
        key, status = precheck(gates, base)
        if ident in lane.waiting:
            self.stats["retry_" + status] += 1
            lane.waiting.remove(ident)
        if status != "open":
            self.stats[status + "_pages"] += 1
            if self.decisions:
                self.decisions.blocked(n, "quota")
            self.stats[status + "_actions"] += len(window) + queued
            # 预留可在本批归还，暂满时保留游标。已提交的骨架占满后才关闭剩余编辑。
            if status == "temporary":
                lane.waiting.add(ident)
            else:
                lane.pending.pop(ident, None)
                lane.book.closed.update((ident, e.mode, e.key) for e in window)
                window.clear()
            return [], status
        raw = lane.pending.pop(ident, [])
        if not raw:
            raw = lane.book.take(n, lane.mode, seen)
        if raw and any(geometry_key(c) != key for _, c in raw):
            raise ValueError("Prechecked geometry disagrees with ticket")
        return raw, "open"

    def bind_goal(self, choice, recipe, previous):
        """记录用于统一终检的目标条件。"""
        pid = choice["pool_id"]
        self.mode = choice["mode"]
        self.split = (choice.get("local_share"), choice.get("expansion"))
        self.identity = [pid, self.mode, recipe.id]
        self.recipe = recipe
        self.members = set(self.lib.pools[pid])
        self.preferred = {k for k in self.members if self.lib.positive(k)}
        if previous and previous.identity == self.identity:
            self.examined = previous.examined
            self.pending = previous.pending
            self.waiting = previous.waiting
            self.queue = previous.queue
            self.book = previous.book
            self.partner = previous.partner
            self.book.route, self.book.stats = self, self.stats
        else:
            if (
                self.book is None
                or self.book.rule.id != recipe.id
                or self.book.mode != self.mode
            ):
                self.book = Frontier(self, recipe, self.mode, focused=self.focused)
            self.queue = (
                deque()
                if self.mode == "child_continue"
                else deque(
                    self.lib.rotation(self.members, Counter(), {}, directed=True)
                )
            )
            self.queue.extend(n["id"] for n in self.active_nodes() if n["depth"])
        self.initial_counts = self.book.counts(self.refresh())

    def preferred_exhausted(self):
        """判断优先通道的可行编辑是否已经用尽。"""
        return bool(self.preferred) and self.preferred <= self.examined

    def supply(self):
        """汇总当前路线可派工的剩余供给。"""
        return [
            len(self.queue),
            sum(len(x) for x in self.pending.values()),
            len(self.preferred - self.examined),
        ]

    def bind(self, ids, state, history, previous):
        """绑定当前路线的节点、搜索状态和历史信息。"""
        self.members = set(ids)
        if previous:
            self.examined = previous.examined
            self.pending = previous.pending
            self.waiting = previous.waiting
            self.full = previous.full
        occupied = Counter(self.lib.clusters[r["root"]] for r in state["healthy"])
        roots = list(self.lib.rotation(ids, occupied, {}))
        self.queue = deque(
            k for k in roots if k not in self.examined and k not in self.full
        )
        self.queue.extend(k for k in roots if k in self.examined and k not in self.full)
        self.queue.extend(
            n["id"]
            for n in state["nodes"]
            if n["depth"] and n["root"] in self.members and n["id"] not in self.full
        )
        if self.waiting:
            # Recheck deferred nodes first, preserving their relative rotation order.
            self.queue = deque(sorted(self.queue, key=lambda k: k not in self.waiting))

    def charge(self):
        """检查时间和次数上限并扣减一次搜索额度。"""
        if self.used >= self.cap or time() >= self.deadline:
            return False
        self.used += 1
        return True

    def exhausted(self, cache):
        """判断是否已无可用候选或剩余预算。"""
        return (
            self.used >= self.cap
            or len(cache) >= self.static_end
            or time() >= self.deadline
        )

    def reserve_static(self, plans, cache):
        """在静态评估前预留本轮所需的预算。"""
        allowed = set()
        for p in plans.values():
            kept = []
            for rec, c in p["raw"]:
                key = rec["screen_hash"]
                if key not in cache and key not in allowed:
                    if len(cache) + len(allowed) >= self.static_end:
                        self.stats["static_deferred"] += 1
                        lane = self.lanes()[p.get("operator_mode", self.mode)]
                        lane.pending.setdefault(p["node"]["id"], []).append((rec, c))
                        continue
                    allowed.add(key)
                kept.append((rec, c))
            p["raw"] = kept
        self.checked.update(allowed)

    def observe(self, plans, cache):
        """统计本轮消耗的静态评估配额。"""
        self.static_used = len(cache) - self.static_start
        if self.static_used > self.static_end - self.static_start:
            raise ValueError("Static budget exceeded")
        for p in plans.values():
            for rec, c in p["raw"]:
                key = rec["screen_hash"]
                if self.decisions:
                    self.decisions.observe(p["node"], rec, c, cache[key])
                if key in self.checked:
                    self.checked.remove(key)
                    if cache[key]["status"] == "reject_static_energy":
                        self.failures.append(
                            (
                                "static",
                                key,
                                c.composition.reduced_formula,
                                cache[key]["static_energy_per_atom"],
                            )
                        )

    def expanded(self, cid, rows, ctl):
        """建立扩胞路线对应的编辑候选。"""
        r = next(r for r in rows if r["candidate_id"] == cid)
        parent = next(n for n in ctl.by_root[r["root_id"]] if n["id"] == r["parent_id"])
        for lane in self.lanes().values():
            lane.queue.append(cid)
        return bool(parent.get("expanded") or r["action"].get("matrix"))

    def plan(self, ctl, cache, pool, limits, capacity):
        """根据剩余预算与可用供给分配下一批席位。"""
        state, gates = ctl.g, ctl.gates
        single_only = self.ablation in ("single_only", "single_no_topo_gate")
        topology = self.ablation not in ("no_topo_gate", "single_no_topo_gate")
        room = limits.formal_limit - state["formal"]
        nodes = {n["id"]: n for n in state["nodes"]}
        plans, roots = {}, set()
        if self.book:
            active = self.refresh()
            if self.mode == "child_continue":
                nodes = {n["id"]: n for n in active}
                self.queue = deque(i for i in self.queue if i in nodes)
        lanes = self.lanes()
        if self.decisions:
            for lane in lanes.values():
                lane.queue = self.decisions.prioritize(lane.queue, nodes)
        remaining = {m: len(lane.queue) for m, lane in lanes.items()}
        held = Counter()
        deferred = defaultdict(list)

        def available():
            """判断当前前沿是否仍有候选可供派工。"""
            if not self.portfolio:
                return (self.mode, room) if remaining[self.mode] else (None, 0)
            active = {m for m, n in remaining.items() if n}
            exhausted = {
                m for m, lane in lanes.items()
                if not lane.queue and not deferred[m] and not lane.pending and not held[m]
                and not lane.book.cut
            }
            return self.portfolio.next(active, exhausted, held)

        while len(plans) < capacity and room > 0 and not self.exhausted(cache):
            provisional = {}
            while len(plans) + len(provisional) < capacity and room > 0 and not self.exhausted(cache):
                mode, budget = available()
                if not mode:
                    break
                lane = lanes[mode]
                ident = lane.queue.popleft()
                remaining[mode] -= 1
                node = nodes[ident]
                k = node["root"]
                if node["depth"] >= 3 or k not in self.members or ident in self.full:
                    continue
                if k in roots:
                    lane.queue.append(ident)
                    continue
                root = dict(root_id=k)
                if not ctl.allowance(root, 1):
                    continue
                if self.book:
                    raw, status = self.planned_page(node, gates, ctl.seen, lane)
                    if status == "temporary":
                        deferred[mode].append(ident)
                        continue
                    self.examined.add(ident)
                    if not raw:
                        if status == "open" and lane.book.window(node, mode):
                            lane.queue.append(ident)
                            remaining[mode] += 1
                        continue
                    key = geometry_key(raw[0][1])
                    prim = gates.raw.primitive(key, raw[0][1])
                else:
                    # All four local operators preserve the anonymous, unscaled geometry.
                    key, prim, parent = gates.parent(node)
                    status = gates.planning.precheck(key, prim)
                    self.stats["quota_checks"] += 1
                    if ident in self.waiting:
                        self.waiting.remove(ident)
                        self.stats["retry_" + status] += 1
                    if status == "permanent":
                        self.full.add(ident)
                        self.pending.pop(ident, None)
                        self.stats["permanent_pages"] += 1
                        continue
                    if status == "temporary":
                        self.waiting.add(ident)
                        deferred[mode].append(ident)
                        self.stats["temporary_pages"] += 1
                        continue
                    raw = self.pending.pop(ident, []) or frontier.page(
                        parent,
                        node,
                        ctl.formulas,
                        ctl.seen,
                        self.stats,
                        self.charge,
                        single_only=single_only,
                    )
                    self.examined.add(ident)
                    if not raw:
                        if self.exhausted(cache):
                            self.queue.appendleft(ident)
                        continue
                if any(geometry_key(c) != key for _, c in raw):
                    raise ValueError("Prechecked geometry disagrees with ticket")
                _, free, _ = gates.planning.inspect(key, prim)
                seats = min(free, ctl.allowance(root, 4), room, budget)
                ticket = gates.planning.reserve(key, prim, seats)
                roots.add(k)
                room -= seats
                held[mode] += seats
                provisional[len(plans) + len(provisional)] = dict(
                    root=root,
                    node=node,
                    raw=raw,
                    rule="macro",
                    room=seats,
                    ticket=ticket,
                    operator_mode=mode,
                )
            if not provisional:
                break
            self.reserve_static(provisional, cache)
            menus.prefilter(
                provisional,
                cache,
                pool,
                ctl.stats,
                gates,
                known_formulas=ctl.known_formulas,
                online_ed_shift=ctl.online_ed_shift,
                topology=topology,
                rng=self.rng,
            )
            self.observe(provisional, cache)
            for plan in provisional.values():
                mode = plan["operator_mode"]
                lane = lanes[mode]
                node = plan["node"]
                ident = node["id"]
                catalog = plan["catalog"]
                if self.book:
                    plan["catalog"] = [
                        (a, cell)
                        for a, cell in catalog
                        if self.recipe.accepts(a["physics"])
                    ]
                    self.stats["recipe_electronic"] += len(catalog) - len(
                        plan["catalog"]
                    )
                    catalog = plan["catalog"]
                    catalog.sort(
                        key=lambda pair: pair[0]["physics"]["xbert_class"]
                        != "TI_or_TCI"
                    )
                if self.decisions:
                    self.decisions.rank(catalog, ctl.known_formulas)
                if self.portfolio and mode == "local" and len(lanes) > 1:
                    catalog.sort(key=deep_first)
                if self.decisions:
                    self.decisions.remember_supply(node, catalog)
                stats = selection.menu_stats(
                    catalog,
                    ctl.known_formulas,
                    ctl.online_ed_shift,
                    topology=topology,
                )
                plan["menu_stats"] = stats
                count = min(len(catalog), selection.capacity(plan["room"], stats))
                if count:
                    plan["count"] = count
                    plans[len(plans)] = plan
                elif not self.book:
                    node.setdefault("examined_local", []).extend(
                        stamp(a["action"]) for a, _ in plan["raw"]
                    )
                if self.book:
                    if count:
                        lane.book.restore(node, mode, plan["raw"])
                    else:
                        roots.discard(node["root"])
                    if lane.book.window(node, mode) or ident in lane.pending:
                        lane.queue.append(ident)
                        if not count:
                            remaining[mode] += 1
                elif count or len(plan["raw"]) >= WIDTH or ident in lane.pending:
                    lane.queue.append(ident)
                gates.planning.refund(plan["ticket"], plan["room"] - count)
                room += plan["room"] - count
                held[mode] -= plan["room"] - count
            if not plans:
                # No ticket survived. Retry deferred roots after refunds.
                for mode, ids in deferred.items():
                    lanes[mode].queue.extendleft(reversed(ids))
                    remaining[mode] += len(ids)
                deferred.clear()
        for mode, ids in deferred.items():
            lanes[mode].queue.extendleft(reversed(ids))
        return plans
