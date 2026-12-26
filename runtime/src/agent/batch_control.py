"""Allocate the registered frontier and settle ordered, quota-bound candidate batches."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from pymatgen.core import Structure

from agent import menus, selection
from agent.dispatch import allocate
from agent.menu_pages import PAGE_SIZE, expanded_menu
from agent.menus import physical_protection
from llm.ballots import (
    COUNTERS,
    RESERVE,
    Budget,
    prepare_ballot,
    scheduling_calls,
    submit_batch,
)
from memory import campaign_state as state_io
from memory.campaign_state import LateBloomerGuard, investment_priority
from memory.retry import recover_memory
from physics import edit_policy
from physics.assets import read, save
from physics.evaluation.high_confidence import warm_investment
from physics.structures import fingerprint, structure_digest


# ===========================================================
#                     Fast Menu Controller
# ===========================================================
class FastMenuController:
    """管理快速菜单的翻页和派工额度。"""
    def __init__(self, state, seeds, seen, formulas, gates, *, route=None):
        """Initialize FastMenuController state and dependencies."""
        self.route = route
        self.g = state
        self.fast = selection.flags()
        self.profiles = {
            s["id"]: dict(s, substitutable_orbits=s["orbits"]) for s in seeds
        }
        self.scheduler = SimpleNamespace(
            invest_hits={r["candidate_id"]: r["invest"] for r in state["target_rows"]}
        )
        self.guard = LateBloomerGuard()
        self.probes = Counter(state["probes"])
        self.seen = seen
        self.protection = physical_protection(state)
        self.reserved = Counter()

        self.formulas = formulas
        self.busy = set()
        self.stats = Counter()
        self.gates = gates
        self.expanded = {}
        self.by_root = {}
        for node in state["nodes"]:
            self.by_root.setdefault(node["root"], []).append(node)
        self.known_formulas = (
            gates.formulas
            if "speed" in self.fast
            else {
                Structure.from_dict(read(Path(e["final"]))).composition.reduced_formula
                for e in state.get("waterfree_entries", ())
            }
        )
        shifts = state.get("online_ed_shifts") or ()
        if "p3" in edit_policy.active_flags() and len(shifts) >= 8:
            recent = sorted(shifts[-64:])
            med = float(recent[len(recent) // 2])
            self.online_ed_shift = min(0.015, max(-0.025, med))
        else:
            self.online_ed_shift = 0.0

    def allowance(self, state, requested):
        """查询剩余的可用额度。"""
        root = state["root_id"]
        return max(
            0, min(requested, self.protection[root]["available"] - self.reserved[root])
        )

    def fair_choose(self, states, cursor, archive, events, scores, kind):
        """给未命中且有潜力的根一次续探，其余机会沿公平/已发布收益排序。"""
        hits = self.g["joint_hits"]
        positive = {self.profiles[k]["prototype"] for k, v in hits.items() if v}
        unknown = {
            r["root_id"] for r in self.g["target_rows"] if r["target_hit"] is None
        }
        released = {
            d["root_id"]
            for batch in self.g["outer_rounds"]
            for d in batch["allocation"]
            if d["initialization"] and d["attempts"] > 0
        }
        rotated = states[cursor % len(states) :] + states[: cursor % len(states)]

        def needs_probe(k):
            """判断是否需要继续探查前沿。"""
            return bool(
                k in released
                and k not in unknown
                and self.guard.remaining(
                    self.profiles[k], hits[k], self.probes[k], positive
                )
            )

        def priority(state):
            """只读已结算反馈与初始化前可见特征。"""
            k = state["root_id"]
            guarded = needs_probe(k)
            score = scores[
                (
                    "same_state_joint"
                    if hits[k] and kind != "fair_rotation"
                    else "ordinary_sun"
                )
            ][k]
            if "priority" in self.fast:
                # Explore untested parents with stronger prospective margins.
                live = [
                    n
                    for n in self.by_root[k]
                    if n["depth"] < 3
                    and not n["retired"]
                    and n["id"] not in self.busy
                    and not n.get("fast_menu_exhausted")
                ]
                best = min((selection.priority(n) for n in live), default=0.200)
                return (
                    min(0.2, best) - 0.008 * bool(guarded),
                    self.g["book"][k]["attempts"],
                )
            return (-int(bool(guarded)), 0 if kind == "fair_rotation" else -score)

        for state in sorted(rotated, key=priority):
            # A favorable energy may also be negative for unguarded parents.
            guarded = needs_probe(state["root_id"])
            chosen, _ = self.select_frontier(
                [state], 0, archive, events, prefer_descendant=guarded
            )
            if chosen:
                if guarded:
                    self.probes[state["root_id"]] += 1
                return (
                    chosen,
                    states.index(state) + 1,
                    dict(
                        selection_rule="v2_late_probe" if guarded else "v2_" + kind,
                        fair_counterfactual_root=None,
                    ),
                )
        return (
            None,
            cursor,
            dict(selection_rule="v2_exhausted", fair_counterfactual_root=None),
        )

    def choose(self, states, cursor, archive, events, scores, kind):
        """根据当前输入和已有反馈确定下一次选择。"""
        batches = self.g["outer_rounds"]
        published = {
            a["root_id"] for b in batches for a in b["allocation"] if a["candidate_ids"]
        }
        if not published:
            return None, cursor, dict(selection_rule="no_published_root")
        # Preserve the full-pool cursor while rotating within eligible published roots.
        rotated = states[cursor % len(states) :] + states[: cursor % len(states)]
        active = [s for s in rotated if s["root_id"] in published]
        if kind == "fair_rotation" and self.g.get("tier2_fair_slot", True):
            choice, _, why = self.fair_choose(active, 0, archive, events, scores, kind)
            return choice, states.index(choice[0]) + 1 if choice else cursor, why
        book = batches[-1]["book_after"]
        inv = Counter()
        ti = Counter()
        released_ids = {
            k: a["root_id"]
            for b in batches
            for a in b["allocation"]
            for k in a["candidate_ids"]
        }
        for r in self.g["target_rows"]:
            key = r["candidate_id"]
            root = r["root_id"]
            if key not in released_ids:
                continue
            if released_ids[key] != root:
                raise ValueError("Released outcome/root mismatch")
            inv[root] += int(self.scheduler.invest_hits.get(key) is True)
            ti[root] += int(
                r["target_hit"] is True
                and (r.get("topology") or {}).get("predicted_class") == "TI_or_TCI"
            )
        values = {
            k: investment_priority(book[k]["attempts"], inv[k], ti[k])
            for k in published
        }
        if "priority" in self.fast:
            # Use only published outcomes and prior unclaimed offers, never labels of this batch.
            for k in values:
                viable = [
                    n
                    for n in self.by_root[k]
                    if n["depth"] < 3
                    and not n["retired"]
                    and n["id"] not in self.busy
                    and not n.get("fast_menu_exhausted")
                ]
                if viable:
                    cost = min(selection.priority(n) for n in viable)
                    values[k] -= 3.5 * max(-0.080, min(0.080, cost))
        for s in sorted(active, key=lambda s: -values[s["root_id"]]):
            choice, _ = self.select_frontier([s], 0, archive, events)
            if choice:
                return (
                    choice,
                    states.index(s) + 1,
                    dict(
                        selection_rule="released_investment",
                        fair_counterfactual_root=None,
                        attempts_released=book[s["root_id"]]["attempts"],
                        invest_released=inv[s["root_id"]],
                        ti_released=ti[s["root_id"]],
                    ),
                )
        return None, cursor, dict(selection_rule="tier2_exhausted")

    def select_frontier(self, states, cursor, archive, events, prefer_descendant=False):
        """从前沿选择本批次的候选。"""
        for root in states:
            if not self.allowance(root, 1):
                continue
            nodes = [
                n
                for n in self.by_root[root["root_id"]]
                if n["depth"] < 3 and not n["retired"] and n["id"] not in self.busy
            ]
            nodes.sort(
                key=lambda n: (
                    prefer_descendant and n["depth"] == 0,
                    selection.priority(n) if "priority" in self.fast else n["energy"],
                    len(n["spent"]),
                    n["ordinal"],
                )
            )
            for node in nodes:
                key, prim, parent = self.gates.parent(node)
                status = self.gates.planning.precheck(key, prim)
                if status == "permanent":
                    node["retired"] = True
                    self.gates.stats["retired_parent_framework_full"] += 1
                    continue
                if self.gates.retire_relaxed(node["id"]):
                    if not node.get("relaxed_deferred"):
                        node["relaxed_deferred"] = True
                        self.gates.stats["deferred_relaxed_parent"] += 1
                    continue
                if node.get("fast_menu_exhausted"):
                    continue
                if status == "temporary":
                    self.gates.stats["deferred_same_batch_framework_full"] += 1
                    pending = self.g.setdefault("pending_intake", [])
                    order = self.g.get("intake_order")
                    just_intaken = (
                        order is not None
                        and 0 < self.g["intake"] <= len(order)
                        and node["id"] == order[self.g["intake"] - 1]
                    ) or (order is None and node["ordinal"] == self.g["intake"] - 1)
                    if (
                        node["depth"] == 0
                        and just_intaken
                        and node["root"] not in pending
                    ):
                        pending.append(node["root"])
                    continue
                menu = menus.geometric_menu(
                    parent,
                    node,
                    self.formulas,
                    self.seen,
                    self.stats,
                    **({"charge": self.route.charge} if self.route else {}),
                )
                if menu:
                    return (root, node, menu), cursor + 1
                node["retired"] = True
                self.stats["retired_geometry_empty"] += 1
        return None, cursor

    def revisit(self):
        """判断是否需要再次访问已有候选。"""
        # Root intake, root protection, depth, and committed/reserved quotas still apply.
        ordered = sorted(
            self.g["nodes"],
            key=lambda n: (
                selection.priority(n) if "priority" in self.fast else 0,
                n.get("last_revisit_batch", -1),
                n["ordinal"],
            ),
        )
        for node in ordered:
            ident = node["id"]
            if node["retired"] or ident in self.busy or node["depth"] >= 3:
                continue
            if not (node.get("relaxed_deferred") or node.get("fast_menu_exhausted")):
                continue
            root = {"root_id": node["root"]}
            if not self.allowance(root, 1):
                continue
            key, prim, parent = self.gates.parent(node)
            status = self.gates.planning.precheck(key, prim)
            if status == "permanent":
                node["retired"] = True
                self.gates.stats["retired_parent_framework_full"] += 1
                continue
            if status == "temporary":
                continue
            if ident not in self.expanded:
                self.expanded[ident] = expanded_menu(
                    parent,
                    node,
                    self.formulas,
                    self.seen,
                    self.stats,
                    **({"charge": self.route.charge} if self.route else {}),
                )
            seen = set(node.get("screened_hashes", ()))
            pending = set(node.get("pending_hashes", ()))
            raw = self.expanded[ident]
            page = [pair for pair in raw if pair[0]["edited_hash"] not in seen][
                :PAGE_SIZE
            ]
            if not page:
                page = [pair for pair in raw if pair[0]["edited_hash"] in pending][
                    :PAGE_SIZE
                ]
            if page:
                return (root, node, page), "frontier_revisit"
            node["retired"] = True
            self.stats["retired_after_continuation"] += 1
        return None, "exhausted"

    def record_page(self, plan):
        """记录菜单页的供给和进度。"""
        node = plan["node"]
        hashes = {a["edited_hash"] for a, _ in plan["raw"]}
        seen = set(node.get("screened_hashes", ()))
        node["screened_hashes"] = sorted(seen | hashes)
        pending = set(node.get("pending_hashes", ())) - hashes
        pending.update(a["edited_hash"] for a, _ in plan["catalog"])
        node["pending_hashes"] = sorted(pending)
        if plan["rule"] == "frontier_revisit":
            node["last_revisit_batch"] = self.g["batch"] + 1
        else:
            node["fast_menu_exhausted"] = True


# ===========================================================
#                        Batch Planning
# ===========================================================
def plan_slots(s, seeds, ctl, cache, pool, limits, capacity):
    """规划当前批次的席位。"""
    missing = list(range(capacity))
    plans = {}
    raw_room = min(limits.raw_limit - s["raw"], limits.formal_limit - s["formal"])
    revisit = False
    while missing and raw_room > 0:
        if ctl.route and ctl.route.exhausted(cache):
            break
        provisional = {}
        for slot in missing:
            choice, rule = (
                ctl.revisit() if revisit else state_io.choose_slot(s, seeds, ctl, slot)
            )
            if not choice:
                continue
            root, node, raw = choice
            key, prim, _ = ctl.gates.parent(node)
            _, available, _ = ctl.gates.planning.inspect(key, prim)
            if "p2" in edit_policy.active_flags():
                obs = ctl.gates.observations.get(node["id"]) or {}
                pacing_calls_limit = max(
                    1, round(limits.calls * limits.target_exports / 1000.0)
                )
                p2_cap = selection.dynamic_slot_cap(
                    len(s["healthy"]),
                    limits.target_exports,
                    scheduling_calls(s),
                    pacing_calls_limit,
                    s["formal"],
                    limits.formal_limit,
                    available,
                    obs.get("cap_rejections", 0),
                )
                if "quota" in ctl.fast:
                    p2_cap = 1 if obs.get("cap_rejections", 0) else 4
                room = min(
                    1 if revisit and "quota" not in ctl.fast else p2_cap,
                    ctl.allowance(root, 4),
                    raw_room,
                    available,
                )
            else:
                room = min(
                    1 if revisit else 4, ctl.allowance(root, 4), raw_room, available
                )
            if not room:
                break
            ctl.reserved[node["root"]] += room
            ticket = ctl.gates.planning.reserve(key, prim, room)
            raw_room -= room
            ctl.busy.add(node["id"])
            provisional[slot] = dict(
                root=root, node=node, raw=raw, rule=rule, room=room, ticket=ticket
            )
        if not provisional:
            if not plans and not revisit:
                revisit = True
                continue
            break
        if ctl.route:
            ctl.route.reserve_static(provisional, cache)
        menus.prefilter(
            provisional,
            cache,
            pool,
            ctl.stats,
            ctl.gates,
            known_formulas=ctl.known_formulas,
            online_ed_shift=ctl.online_ed_shift,
        )
        if ctl.route:
            ctl.route.observe(provisional, cache)
        refill = []
        for slot, p in provisional.items():
            n = min(p["room"], len(p["catalog"]))
            if ctl.fast:
                p["menu_stats"] = selection.menu_stats(
                    p["catalog"], ctl.known_formulas, ctl.online_ed_shift
                )
                if "quota" in ctl.fast:
                    n = selection.capacity(n, p["menu_stats"])
            if revisit or not n:
                ctl.record_page(p)
            if n:
                p["count"] = n
                plans[slot] = p
            else:
                ctl.busy.discard(p["node"]["id"])
                ctl.stats[
                    "empty_continuation_page" if revisit else "empty_fast_page"
                ] += 1
                refill.append(slot)
            released = p["room"] - n
            ctl.reserved[p["node"]["root"]] -= released
            ctl.gates.planning.refund(p["ticket"], released)
            raw_room += released
        missing = sorted(set(refill) | {i for i in missing if i not in provisional})
    return plans


def paired_capacity(capacity, remaining, formal_room, portfolio=None):
    """Allow one parent per remaining seat when the wave itself caps exports."""
    if portfolio and sum(n > 0 for n in portfolio.target.values()) > 1 and formal_room <= remaining:
        # One-seat menus are common. The old average of 1.5 seats per parent can
        # leave one expansion waiting for a second pool call after a mixed batch.
        return min(2 * capacity, formal_room)
    return min(2 * capacity, max(1, (2 * remaining + 2) // 3))


# ===========================================================
#                       Batch Execution
# ===========================================================
def run_batch(
    run,
    s,
    seeds,
    bank,
    cache,
    formulas,
    seen,
    pool,
    limits,
    key,
    config,
    gates,
    ballot,
    *,
    route=None,
):
    """执行一批候选的筛选与派工。"""
    gates.begin(run, s)
    batch = s["batch"] + 1
    folder = run / f"batch_{batch:04d}"
    folder.mkdir(exist_ok=True)
    tick = time.monotonic()
    ctl = FastMenuController(s, seeds, seen, formulas, gates, route=route)
    custom = route is not None and not route.baseline
    if "p2" in edit_policy.active_flags() and not custom:
        # 每批开始时重排未消费的根队列，优先覆盖未占座骨架簇
        seed_map = {x["id"]: x for x in seeds}
        root_nodes = {n["id"]: n for n in s["nodes"] if n["depth"] == 0}
        cur_order = s.get("intake_order") or [x["id"] for x in seeds]
        reordered = selection.prioritize_unoccupied_framework_seeds(
            [seed_map[k] for k in cur_order],
            s["intake"],
            lambda sd: gates.planning.inspect(*gates.parent(root_nodes[sd["id"]])[:2]),
        )
        s["intake_order"] = [x["id"] for x in reordered]
    capacity = min(
        limits.batch_decisions,
        limits.calls - scheduling_calls(s),
        (limits.tokens - s["token_upper"]) // RESERVE,
    )
    paired = "pair" in ctl.fast and limits.batch_decisions > 1
    # Up to eight paid decisions, each with one or two independent parent rankings.
    if paired:
        capacity = paired_capacity(
            capacity,
            limits.target_exports - len(s["healthy"]),
            limits.formal_limit - s["formal"],
            getattr(route, "portfolio", None) if custom else None,
        )
    previous_keys = set(cache)
    if custom:
        s.setdefault("pending_intake", [])
        plans = route.plan(ctl, cache, pool, limits, capacity)
    else:
        plans = plan_slots(s, seeds, ctl, cache, pool, limits, capacity)
    if route:
        route.stats.update(ctl.stats)
    if not plans:
        save(
            folder / "unissued_frontier.json",
            dict(menu_prescreen_stats=dict(ctl.stats), calls=0),
        )
        if route:
            save(
                folder / "menu_prescreen.json",
                dict(
                    stats=dict(ctl.stats),
                    scores={k: cache[k] for k in sorted(cache.keys() - previous_keys)},
                ),
            )
        return False

    s["menu_prescreen_stats"] = dict(
        Counter(s.get("menu_prescreen_stats", {})) + ctl.stats
    )
    save(
        folder / "menu_prescreen.json",
        dict(
            stats=dict(ctl.stats),
            scores={k: cache[k] for k in sorted(cache.keys() - previous_keys)},
        ),
    )
    menu_sec = time.monotonic() - tick
    ballots = {}
    budget = Budget(s, limits, folder)
    slots = sorted(plans)
    groups = [
        slots[i : i + (2 if paired else 1)]
        for i in range(0, len(slots), 2 if paired else 1)
    ]
    for request, group in enumerate(groups):
        slot = request if paired else group[0]
        p = plans[group[0]]
        for k in group:
            plans[k]["request"] = slot
        destination = folder / f"decision_{slot:02d}"
        if "compact" in ctl.fast:
            body, ids, rank = selection.prepare_group(group, plans, s, destination, config)
        else:
            prompt, rank = menus.prompt_for(p, bank, s)
            body, ids = prepare_ballot(destination, prompt, p["catalog"], rank, config)
        ballots[slot] = (body, ids, rank, destination, config, key, budget)
    tick = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as threads:
        pending = submit_batch(
            threads, ballot, ballots.values(),
            first_post=budget.first_post if not s["calls"] and key else None,
        )
        replies = {slot: f.result() for slot, f in zip(ballots, pending, strict=True)}
    http_sec = time.monotonic() - tick
    if "ballot_posts" in config:
        config["ballot_posts"].extend(budget.posts)
    calls_before = scheduling_calls(s)
    if config.get("api_provider_mode") == "catalog_control":
        if any(r["status"] != "catalog_order" or r["calls"] for r in replies.values()):
            raise ValueError("Mixed local and online ballots")
        s["local_rankings"] = s.get("local_rankings", 0) + len(replies)
    if paired:
        replies = {
            k: v
            for i, g in enumerate(groups)
            for k, v in selection.split_reply(replies[i], g, plans).items()
        }
    allocation, jobs = [], []
    # Custom routes require the same ticket and sibling checks even on older physics.
    use_p2 = custom or "p2" in edit_policy.active_flags()
    if use_p2:
        # 严格按 wave -> slot 顺序完成去重与票据认领，成功后再写入影子凸包与派工队列
        pacing_calls_limit = max(
            1, round(limits.calls * limits.target_exports / 1000.0)
        )
        req_rate = max(1, limits.target_exports - len(s["healthy"])) / max(
            1, pacing_calls_limit - calls_before
        )
        guard = getattr(route, "slate_guard", None) if custom else None
        swaps = {}
        expected = None
        if guard is not None:
            start = time.monotonic()
            plans, replies, swaps, expected = guard.review(
                folder, batch, plans, replies, ctl, req_rate
            )
            http_sec += time.monotonic() - start
        ids_by_slot = {k: [] for k in replies}
        for reply in replies.values():
            for k in COUNTERS:
                s[k] += reply[k]
            s["transport_retries"] = s.get("transport_retries", 0) + reply["retries"]
        dispatch = allocate(
            plans, replies, gates, seen, ctl.known_formulas, req_rate, s["raw"]
        )
        if expected is not None and dispatch.keys() != expected:
            raise ValueError("Preflight and formal dispatch disagree")
        cursors, collisions_map = dispatch.cursors, dispatch.collisions
        for slot, rank, a, cell in dispatch.choices:
            p = plans[slot]
            n = p["node"]
            label = a["action_id"]
            cid = f"D{s['raw']+1:06d}"
            s["raw"] += 1
            s["formal"] += 1
            s["book"][n["root"]]["attempts"] += 1
            ids_by_slot[slot].append(cid)
            work = folder / cid
            work.mkdir(exist_ok=True)
            parent = Structure.from_dict(read(Path(n["path"])))
            screen_doc = dict(a["physics"], id=cid, remember=True)
            row = dict(
                candidate_id=cid,
                root_id=n["root"],
                parent_id=n["id"],
                parent_hash=fingerprint(parent),
                depth=n["depth"] + 1,
                action_id=label,
                action=a["action"],
                formal=True,
                decision=slot,
                request_slot=p["request"],
                rank_idx=rank,
                batch=batch,
                edited_sha256=fingerprint(cell),
                menu_structure_sha256=a["edited_hash"],
                prescale=float(a.get("prescale", 1.0)),
                raw_path=str(work / "raw.json"),
                substitutions=n["substitutions"] + len(a["action"]["edits"]),
                entered_prescreen=True,
                prescreen=screen_doc,
            )
            if (slot, label) in swaps:
                row["slate_swap"] = swaps[slot, label]
            if custom and s.get("mp_blind"):
                row.update(
                    operator_mode=p.get("operator_mode", route.mode),
                    edit_family=a["family"],
                    strategy=route.decisions.preset if route.decisions else "balanced",
                )
            if custom and getattr(route, "portfolio", None):
                route.portfolio.spent[row["operator_mode"]] += 1
            save(work / "raw.json", cell.as_dict())
            save(work / "prescreen.json", screen_doc)
            jobs.append(dict(row=row, folder=str(work)))

        for slot in sorted(replies):
            reply = replies[slot]
            p = plans[slot]
            n = p["node"]
            ids = ids_by_slot[slot]
            if "priority" in ctl.fast:
                selection.remember(p, reply["ids"][: cursors[slot]])
            if (
                not ids
                and p["rule"] == "root_intake"
                and n["root"] not in s["pending_intake"]
            ):
                s["pending_intake"].append(n["root"])
            allocation.append(
                dict(
                    root_id=n["root"],
                    parent=n["id"],
                    decision=slot,
                    rule=p["rule"],
                    initialization=p["rule"] == "root_intake",
                    attempts=len(ids),
                    candidate_ids=ids,
                    formal_ids=ids,
                    requested=p["count"],
                    returned=len(reply["ids"]),
                    same_batch_collisions=collisions_map[slot],
                    request_slot=p["request"],
                    menu_stats=p.get("menu_stats"),
                    ballot_status=reply["status"],
                )
            )
    else:
        for slot, reply in replies.items():
            p = plans[slot]
            n = p["node"]
            for k in COUNTERS:
                s[k] += reply[k]
            s["transport_retries"] = s.get("transport_retries", 0) + reply["retries"]
            catalog = {a["action_id"]: (a, c) for a, c in p["catalog"]}
            ids, collisions = [], []
            for rank, label in enumerate(reply["ids"]):
                if len(ids) >= p["count"]:
                    break
                a, cell = catalog[label]
                action_stamp = state_io.stamp(a["action"])
                if action_stamp in n["spent"]:
                    raise ValueError("Repeated attempted action")
                n["spent"].append(action_stamp)
                if a["edited_hash"] in n.get("pending_hashes", ()):
                    n["pending_hashes"].remove(a["edited_hash"])
                if seen.matches(cell, first_only=True):
                    collisions.append(label)
                    continue
                if not gates.claim(cell, p["ticket"]):
                    continue
                cid = f"D{s['raw']+1:06d}"
                s["raw"] += 1
                s["formal"] += 1
                s["book"][n["root"]]["attempts"] += 1
                ids.append(cid)
                seen.add(cid, cell)
                work = folder / cid
                work.mkdir(exist_ok=True)
                parent = Structure.from_dict(read(Path(n["path"])))
                screen = dict(a["physics"], id=cid, remember=True)
                row = dict(
                    candidate_id=cid,
                    root_id=n["root"],
                    parent_id=n["id"],
                    parent_hash=fingerprint(parent),
                    depth=n["depth"] + 1,
                    action_id=label,
                    action=a["action"],
                    formal=True,
                    decision=slot,
                    rank_idx=rank,
                    batch=batch,
                    edited_sha256=fingerprint(cell),
                    menu_structure_sha256=a["edited_hash"],
                    prescale=float(a.get("prescale", 1.0)),
                    raw_path=str(work / "raw.json"),
                    substitutions=n["substitutions"] + len(a["action"]["edits"]),
                    entered_prescreen=True,
                    prescreen=screen,
                )
                save(work / "raw.json", cell.as_dict())
                save(work / "prescreen.json", screen)
                jobs.append(dict(row=row, folder=str(work)))
            if (
                not ids
                and p["rule"] == "root_intake"
                and n["root"] not in s["pending_intake"]
            ):
                s["pending_intake"].append(n["root"])
            allocation.append(
                dict(
                    root_id=n["root"],
                    parent=n["id"],
                    decision=slot,
                    rule=p["rule"],
                    initialization=p["rule"] == "root_intake",
                    attempts=len(ids),
                    candidate_ids=ids,
                    formal_ids=ids,
                    requested=p["count"],
                    returned=len(reply["ids"]),
                    same_batch_collisions=collisions,
                    ballot_status=reply["status"],
                )
            )
    if (
        s["calls"] != budget.calls
        or s["token_upper"] != budget.upper
        or s["calls"] > limits.calls
        or s["token_upper"] > limits.tokens
        or s["formal"] > limits.formal_limit
        or s["raw"] > limits.raw_limit
    ):
        raise ValueError("Concurrent budget or ordered formal reservations disagree")
    tick = time.monotonic()
    rows = []
    retry_memory = "p1" in edit_policy.active_flags()
    for job, out in zip(jobs, pool.map("candidate", jobs), strict=True):
        if retry_memory:
            out = recover_memory(job, out, pool)
        if "failure" in out:
            folder_c = Path(out.get("retry_folder", job["folder"]))
            official = folder_c / "official"
            is_v5 = official.is_dir()
            out = dict(
                job["row"],
                raw_path=str(folder_c / "raw.json"),
                status="resource_quarantined",
                failure_stage=out.get("retry_stage", "v5" if is_v5 else "generation"),
                reason=out["failure"],
            )
            if is_v5:
                receipt = dict(
                    status="resource_quarantined",
                    reason=out["reason"],
                    official_timeout=out["reason"] == "wall",
                )
                save(official / "outcome.json", receipt)
                out.update(
                    official_path=str(official / "outcome.json"),
                    input_path=str(folder_c / "input.json"),
                    input_sha256=structure_digest(read(folder_c / "input.json")),
                )
            save(folder_c / "process.json", out)
        rows.append(out)
    physical_sec = time.monotonic() - tick
    first_new = len(s["nodes"])
    gates.current_parents = {r["candidate_id"]: r["parent_id"] for r in rows}
    first_new_target = len(s["target_rows"])
    state_io.settle(
        s,
        rows,
        limits.target_exports,
        folder,
        gates.gate_class(s)(s["healthy"]),
        warm_investment,
    )
    final_eds = {
        r["candidate_id"]: r["Ed"] for r in s["target_rows"][first_new_target:]
    }
    if use_p2 and guard is not None:
        guard.observe(rows, final_eds)
    shifts = s.setdefault("online_ed_shifts", [])
    for r in rows:
        cid = r.get("candidate_id")
        mp_static = (r.get("prescreen") or {}).get("MP_Ed_eV")
        if cid in final_eds and mp_static is not None:
            shifts.append(round(float(final_eds[cid]) - float(mp_static), 6))
    failed = {r["candidate_id"] for r in rows if r.get("v5_failure")}
    for a in allocation:
        a["v5_failures"] = [k for k in a["formal_ids"] if k in failed]
    for node in s["nodes"][first_new:]:
        if custom:
            node["expanded"] = route.expanded(node["id"], rows, ctl)
        seen.add(node["id"], Structure.from_dict(read(Path(node["path"]))))
    row_file = folder / "candidates.json"
    save(row_file, rows)
    s["records"].append(str(row_file))
    s["outer_rounds"].append(
        dict(
            allocation=allocation, book_after={k: dict(v) for k, v in s["book"].items()}
        )
    )
    timing = dict(
        menu_prescreen_wall_s=menu_sec,
        http_batch_wall_s=http_sec,
        parallel_relax_v5_wall_s=physical_sec,
    )
    save(folder / "timing.json", timing)
    for k, v in timing.items():
        s.setdefault("timing", {})[k] = s.get("timing", {}).get(k, 0) + v
    s.update(probes=dict(ctl.probes), batch=batch)
    s["waterfree_stats"] = dict(Counter(s.get("waterfree_stats", {})) + gates.stats)
    save(
        folder / "waterfree.json",
        dict(
            stats=dict(gates.stats),
            hull_seconds=gates.hull_seconds,
            committed_siblings=len(s["waterfree_entries"]),
        ),
    )
    state_io.commit(run, s)
    gates.materialize(run, s)
    if any(r["fatal"] for r in replies.values()):
        raise RuntimeError("Service rejected the requested contract; costs committed")
    return True
