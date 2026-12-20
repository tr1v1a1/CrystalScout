"""Select within a single, already screened R4 sub-batch. Only final claims mutate search."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import random
from collections import Counter, defaultdict
from copy import copy
from itertools import chain

from ..assets import save
from ..campaign_state import stamp
from ..stage_a.dispatch import allocate
from ..stage_a.framework_plan import Reservations
from ..stage_a.oral_a import scale_structure, ti_filling_consistent
from .frontier import modes_for
from .slate_features import Drift, ancestor, encode, features


# ===========================================================
#                Static Screening and Priority
# ===========================================================
def valid_static(item, cell, excluded):
    """检查静态物理结果是否可用。"""
    s = item["physics"]
    if (
        s["status"] != "ready_for_relaxation"
        or not s["max_site_muB"] < 0.10
        or not s["MP_Ed_eV"] <= 0.20
        or not s["live_joint_Ed_eV"] <= 0.20
        or s["xbert_class"] not in ("TSM", "TI_or_TCI")
        or not 0 <= s["nontrivial_probability"] <= 1
        or cell.composition.reduced_formula in excluded
    ):
        return False
    # 绝缘体候选须同时通过原胞电子数奇偶性和填充一致性检查。
    if s["xbert_class"] == "TI_or_TCI":
        scale = item.get("prescale", 1.0)
        raw = scale_structure(cell, scale) if abs(scale - 1.0) >= 1e-6 else cell
        try:
            return not s["odd_primitive"] and ti_filling_consistent(raw)
        except (ValueError, RuntimeError):
            return False
    return True


def priority(pair):
    """构造当前调度策略的优先级键。"""
    item, cell = pair
    score = item["physics"]
    # Favor deep and reliable, then chemically richer orbit and paired edits.
    return (
        score["MP_Ed_eV"]
        + 0.03 * max(0, 0.90 - score["nontrivial_probability"])
        + 0.004 * (item["family"] not in ("co_substitution", "wyckoff_orbit"))
        + 0.003 * (len(cell.symbol_set) < 3),
        item["edited_hash"],
    )


def validate(indices, groups):
    """确认每组互斥选项恰好选中一个合法编号。"""
    if (
        not isinstance(indices, list)
        or len(indices) != len(groups)
        or any(type(i) is not int for i in indices)
        or any(not 0 <= i < len(groups) * 2 for i in indices)
        or any(len(set(indices).intersection(g)) != 1 for g in groups)
    ):
        raise ValueError("Choose exactly one index per mutually exclusive ticket")
    return set(indices)


# ===========================================================
#                      Framework Matching
# ===========================================================
class _FrameworkMatches:
    """Only for repeated previews on the same immutable primitive objects."""

    def __init__(self, matcher):
        """Initialize _FrameworkMatches state and dependencies."""
        self.matcher = matcher
        self.results = {}

    def fit(self, first, second):
        """判断两个骨架是否匹配。"""
        key = id(first), id(second)
        if key not in self.results:
            self.results[key] = (first, second, self.matcher.fit(first, second))
        return self.results[key][2]


# ===========================================================
#            Batch Constraints and Exchange Options
# ===========================================================
class Board:
    """One exact R4 preview. Re-run the same claims for any proposed reassignment."""

    def __init__(self, plans, replies, ctl, rate):
        """Initialize Board state and dependencies."""
        self.plans, self.replies, self.ctl, self.rate = plans, replies, ctl, rate
        self.catalog = {
            (k, a["action_id"]): (a, c)
            for k, p in plans.items()
            for a, c in p["catalog"]
        }
        self.matcher = _FrameworkMatches(ctl.gates.raw.matcher)
        self.raw = ctl.gates.raw.fork()
        self.raw.matcher = self.matcher
        self.baseline = self.preview(plans, replies)
        self.by_slot = defaultdict(list)
        for key in self.baseline:
            self.by_slot[key[0]].append(key)
        self.claimed = {
            self.catalog[k][1].composition.reduced_formula for k in self.baseline
        }
        self.open = {k for k, p in plans.items() if len(self.by_slot[k]) == p["count"]}
        # Rank the complete R4 batch before checking which exchanges are possible.
        # Missing alternatives must never pull a deeper seat into the review pool.
        ranked = sorted(self.baseline, key=lambda i: (-self.score(i)["MP_Ed_eV"], i))
        # 先按整批静态分解能划出最高的三成，再筛选正能量且可替换的末席。
        boundary = ranked[: 3 * len(ranked) // 10]
        self.risk = [
            i
            for i in boundary
            if self.score(i)["MP_Ed_eV"] > 0
            and i[0] in self.open
            and self.by_slot[i[0]][-1] == i
        ]
        # 其余席位保持锁定，缺少备选时也不扩大复核范围。
        self.core = set(ranked).difference(self.risk)
        self.unused = sorted(
            (
                i
                for i, (a, c) in self.catalog.items()
                if i[0] in self.open
                and i not in self.by_slot[i[0]]
                and c.composition.reduced_formula not in self.claimed
                and c.composition.reduced_formula not in ctl.known_formulas
            ),
            key=lambda i: priority(self.catalog[i]),
        )
        self.checked = {}
        self.spares = set()
        for k in sorted(self.open):
            p = plans[k]
            if ctl.allowance(p["root"], 4) <= p["count"]:
                continue
            key = p["ticket"].parent_key
            gates = ctl.gates
            prim = gates.raw.primitive(key, p["catalog"][0][1])
            if gates.planning.inspect(key, prim)[1] > 0:
                self.spares.add(k)

    def score(self, i):
        """读取候选的物理评分。"""
        return self.catalog[i][0]["physics"]

    def route(self, i):
        """确定候选所属的路线。"""
        return self.plans[i[0]]["operator_mode"]

    def preview(self, plans, replies):
        """预演基线派工，确定待复核的候选。"""
        c = self.ctl
        return allocate(
            plans,
            replies,
            c.gates,
            c.seen,
            c.known_formulas,
            self.rate,
            c.g["raw"],
            preview=True,
            matcher=self.matcher,
        ).keys()

    def eligible(self, i):
        """判断当前候选能否参加下一步筛选。"""
        if i not in self.checked:
            self.checked[i] = valid_static(*self.catalog[i], self.ctl.formulas)
        return self.checked[i]

    def trial(self, moves):
        """Rebook all roots on an independent reservation ledger before committing any edit."""
        plans = dict(self.plans)
        replies = dict(self.replies)
        removed = {old for old, _ in moves}
        added = {new for _, new in moves}
        if len(removed) != len(moves) or len(added) != len(moves):
            return None
        counts = Counter()
        for old, new in moves:
            if (
                old not in self.risk
                or new not in self.unused
                or self.route(old) != self.route(new)
                or not self.eligible(new)
            ):
                return None
            counts[old[0]] -= 1
            counts[new[0]] += 1
        gates = self.ctl.gates
        booking = Reservations((self.raw, gates.input, gates.final))
        for k, p in self.plans.items():
            count = p["count"] + counts[k]
            if count < 0 or count > self.ctl.allowance(p["root"], 4):
                return None
            key = p["ticket"].parent_key
            prim = gates.raw.primitive(key, p["catalog"][0][1])
            if count > booking.inspect(key, prim)[1]:
                return None
            if count:
                ticket = booking.reserve(key, prim, count)
            else:
                ticket = copy(p["ticket"])
                ticket.remaining = 0
            plans[k] = dict(p, ticket=ticket, count=count)
            if k in counts:
                keep = [i[1] for i in self.by_slot[k] if i not in removed]
                keep.extend(i[1] for _, i in moves if i[0] == k)
                replies[k] = dict(replies[k], ids=keep)
        actual = self.preview(plans, replies)
        if (
            len(actual) != len(self.baseline)
            or set(actual) != (set(self.baseline) - removed) | added
        ):
            return None
        return plans, replies, booking, actual

    def options(self):
        """列出可通过约束的换席方案。"""
        # One alternative per distinct recipient. A cross-parent sibling must have
        # spare quota, the same lane and pass the entire tentative hull again.
        pairs = []
        used = set()
        formulas = set()
        limit = 3 * len(self.baseline) // 10
        if min(len(self.risk), len(self.unused), limit) < 2:
            return []
        for old in self.risk:
            if len(pairs) >= limit:
                break
            if old[0] in used or not self.eligible(old):
                continue
            for new in self.unused:
                if new[0] in used or self.route(new) != self.route(old):
                    continue
                if new[0] != old[0] and (
                    new[0] not in self.spares
                    or (
                        self.rate <= 1.05
                        and self.score(new)["live_joint_Ed_eV"] > 0.005
                    )
                ):
                    continue
                formula = self.catalog[new][1].composition.reduced_formula
                if formula in formulas or not self.eligible(new):
                    continue
                # Prove the replacement both in isolation and alongside previous reserves.
                if self.trial([(old, new)]) is None or (
                    pairs and self.trial(pairs + [(old, new)]) is None
                ):
                    continue
                pairs.append((old, new))
                formulas.add(formula)
                used.update((old[0], new[0]))
                break
        return pairs

    def describe(self, i):
        """汇总候选的可见属性。"""
        item, cell = self.catalog[i]
        p = self.plans[i[0]]
        return dict(
            slot=i[0],
            label=i[1],
            root=p["node"]["root"],
            parent=p["node"]["id"],
            raw=item["edited_hash"],
            formula=cell.composition.reduced_formula,
            route=self.route(i),
            action=item["action"],
            static=self.score(i)["MP_Ed_eV"],
        )


# ===========================================================
#                       Option Ordering
# ===========================================================
def shuffle(options, wave, batch):
    """生成候选项的随机次序。"""
    rng = random.Random(f"7/slate/{wave}/{batch}")
    options = options.copy()
    rng.shuffle(options)
    pool = list(chain.from_iterable(options))
    rng.shuffle(pool)
    groups = [sorted((pool.index(old), pool.index(new))) for old, new in options]
    return pool, groups


# ===========================================================
#                Wave Review and Exchange Audit
# ===========================================================
class SlateGuard:
    """保护低能席位并复核批内换席。"""
    def __init__(self, channel, *, after_wave=0):
        """Initialize SlateGuard state and dependencies."""
        self.channel = channel
        self.after_wave = after_wave
        self.call_limit = channel.call_limit
        self.sent = 0
        self.formulas = {}
        self.drift = Drift()
        self.prototypes = None

    def start_wave(self, wave):
        """为新的搜索波次重置计数和临时状态。"""
        self.wave = wave

    def review(self, folder, batch, plans, replies, ctl, req_rate):
        """复核风险席位并原子地应用整组交换。"""
        if self.prototypes is None:
            self.prototypes = {k: ancestor(v) for k, v in ctl.profiles.items()}
        self.batch_formulas = {
            a["edited_hash"]: c.composition.reduced_formula
            for p in plans.values()
            for a, c in p["catalog"]
        }
        if self.wave <= self.after_wave:
            return plans, replies, {}, None
        board = Board(plans, replies, ctl, req_rate)
        pairs = board.options()
        audit = dict(
            wave=self.wave,
            batch=batch,
            F=len(board.baseline),
            risk=len(board.risk),
            protected=len(board.core),
            visible_unused=len(board.catalog) - len(board.baseline),
            fresh=len(board.unused),
            spare_slots=sorted(board.spares),
            M=len(pairs),
            posted=False,
            swaps=[],
            baseline=[board.describe(i) for i in board.baseline],
        )
        path = folder / "slate.json"

        def unchanged(reason):
            """保留原派工并记录未换席的原因。"""
            save(path, dict(audit, status=reason))
            return plans, replies, {}, board.baseline

        if len(pairs) < 2 or self.sent >= self.call_limit:
            return unchanged("no_quorum" if len(pairs) < 2 else "call_limit")
        pool, groups = shuffle(pairs, self.wave, batch)
        rows = [
            features(*board.catalog[i], self.prototypes[plans[i[0]]["node"]["root"]])
            for i in pool
        ]
        payload = dict(
            wave=self.wave,
            batch=batch,
            groups=groups,
            candidates=[encode(f) for f in rows],
            drift=self.drift.summary(self.wave, self.formulas, opening=self.sent == 0),
        )
        audit.update(
            pool=[board.describe(i) for i in pool],
            features=rows,
            payload=payload,
            alternatives=[[pool.index(i), pool.index(j)] for i, j in pairs],
        )
        self.sent += 1
        audit.update(request=self.sent, posted=True)
        try:
            chosen = validate(self.channel.choose(payload), groups)
        except (OSError, ValueError, RuntimeError, TimeoutError, TypeError) as exc:
            return unchanged(type(exc).__name__)
        audit["chosen"] = sorted(chosen)
        moves = [(a, b) for a, b in pairs if pool.index(b) in chosen]
        if not moves:
            return unchanged("retained")
        # 整组换席须重新通过联合约束，任一冲突都保留原批次。
        result = board.trial(moves)
        if result is None:
            return unchanged("collision")
        revised, ranking, booking, actual = result
        swaps = {}
        for old, new in moves:
            previous, chosen = board.describe(old), board.describe(new)
            name = f"B{batch:04d}_{pool.index(new):02d}"
            swaps[new] = name
            audit["swaps"].append(dict(key=name, before=previous, after=chosen))
            # Preserve the exact counterfactual input, never evaluate it during search.
            item, cell = board.catalog[old]
            save(
                folder / f"{name}.json",
                dict(
                    raw=cell.as_dict(),
                    item=item,
                    parent=previous["parent"],
                    root=previous["root"],
                    route=previous["route"],
                ),
            )
        save(path, dict(audit, status="changed"))
        booking.trackers = (ctl.gates.raw, ctl.gates.input, ctl.gates.final)
        ctl.gates.planning = booking
        # Declined edits leave the current frontier, without a fictitious paid attempt.
        for old, _ in moves:
            p = plans[old[0]]
            ident = p["node"]["id"]
            mode = p["operator_mode"]
            book = ctl.route.lanes()[mode].book
            key = stamp(board.catalog[old][0]["action"])
            book.closed.update((ident, m, key) for m in modes_for(mode))
            book.windows.pop(ident, None)
        return revised, ranking, swaps, actual

    def observe(self, rows, final_eds):
        """把已完成的结果纳入后续决策所用的统计量。"""
        self.formulas.update(
            {r["candidate_id"]: self.batch_formulas[r["edited_sha256"]] for r in rows}
        )
        self.drift.observe(self.wave, rows, final_eds, self.prototypes)

    def usage(self):
        """汇总请求次数、令牌及未能确认的用量。"""
        return self.channel.usage()

    def finish(self):
        """汇总换席会话结果。"""
        return self.channel.finish()
