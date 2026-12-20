"""管理搜索状态、批次提交与断点恢复。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pymatgen.core import Structure

from arch_v2.assets import RUNTIME, auxiliary, csv_rows
from arch_v2.assets import digest as sha
from structure_utils import make_matcher, structure_digest

from .assets import digest, read, save


# ===========================================================
#                  Run Records and Timestamps
# ===========================================================
def now():
    """读取当前时间，供调度与计时使用。"""
    return datetime.now(timezone.utc).isoformat()


def append(path, item):
    """追加一条记录，不改动既有顺序。"""
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(item, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def atomic_lines(path, rows):
    """先写临时文件，再整体替换逐行记录。"""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def stamp(value):
    """为记录生成可比较的标识。"""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


# ===========================================================
#                         Healthy Gate
# ===========================================================
class HealthyGate:
    """Check input and final geometries against both versions of every accepted structure."""

    def __init__(self, previous=()):
        """Initialize HealthyGate state and dependencies."""
        self.seen = defaultdict(list)
        self.matcher = make_matcher(
            read(RUNTIME / "configs/structure_rules.json")["matcher"]
        )
        for row in previous:
            self.register(row)

    def register(self, item):
        """按约化配方登记输入和末态，供后续匹配。"""
        for path in (item["input_path"], item["final_path"]):
            cell = Structure.from_dict(read(Path(path)))
            self.seen[cell.composition.reduced_formula].append((item["id"], cell))

    def decide(self, outcome, item, remaining):
        """按当前准入条件给出候选的判定结果。"""
        if outcome.get("official_timeout"):
            return "official_timeout"
        if (
            outcome["status"] not in ("pass", "physical_miss")
            or (outcome.get("entry") or {}).get("official_valid") is not True
        ):
            return outcome["status"]
        for path in (item["input_path"], item["final_path"]):
            cell = Structure.from_dict(read(Path(path)))
            for accepted, other in self.seen[cell.composition.reduced_formula]:
                if self.matcher.fit(cell, other):
                    return "duplicate:" + accepted
        if remaining <= 0:
            return "healthy_over_quota"
        self.register(item)
        return "accepted"


# ===========================================================
#                        Relaxed Policy
# ===========================================================
@dataclass(frozen=True)
class RelaxedPolicy:
    """Only released labels influence per-root limits. All counts refer to the current arm."""

    window: int
    base_exports: int
    productive_exports: int
    high_rate: float

    def root_limit(self, released):
        """根据母体的搜索记录确定继续扩展的上限。"""
        recent = released[-self.window :]
        if len(recent) < self.window or None in recent:
            return self.base_exports
        hits = sum(recent)
        if not hits:
            return 0
        return (
            self.productive_exports
            if hits / len(recent) >= self.high_rate
            else self.base_exports
        )


# ===========================================================
#                      Late Bloomer Guard
# ===========================================================
@dataclass(frozen=True)
class LateBloomerGuard:
    """每颗符合先验条件的未命中根保留有限的第二次探针。"""

    probe_slots: int = 1
    margin_eV_per_atom: float = -0.05

    def remaining(
        self, row, first_generation_hits, probes_used, positive_prototypes=()
    ):
        """首代已结算后计算可用探针；正信号只能取自已发布批次。"""
        if first_generation_hits != 0 or row["e_hull_distance"] is None:
            return 0
        promising = (
            row["e_hull_distance"] <= self.margin_eV_per_atom
            or row["substitutable_orbits"] >= 3
            or row["prototype"] in positive_prototypes
        )
        return max(0, self.probe_slots - probes_used) if promising else 0


def investment_priority(n, invest, ti):
    """Fixed conservative beta prior per published raw attempt and a bounded subtype bonus."""
    if not 0 <= invest <= n or not 0 <= ti <= n:
        raise ValueError("Invalid released investment evidence")
    return (1 + invest) / (10 + n) + 0.15 * ti / (10 + n)


def intake_slot(outer, slot, n_seen, size):
    """判断当前派工位置是否允许引入新母体。"""
    return n_seen < size and (outer == 1 or slot % 2 == 0)


def root_protection(state):
    """Count only published raw decisions. Missing labels on a healthy export stay unknown."""
    params = read(auxiliary("policy.json"))["root_protection"]
    policy = RelaxedPolicy(
        **{
            k: params[k]
            for k in ("window", "base_exports", "productive_exports", "high_rate")
        }
    )
    admitted = {row["id"] for row in state["healthy"]}
    labels = {r["candidate_id"]: r["target_hit"] for r in state["target_rows"]}
    released = defaultdict(list)
    accepted, failures = Counter(), Counter()
    for batch in state["outer_rounds"]:
        for decision in batch["allocation"]:
            root = decision["root_id"]
            failures[root] += len(decision.get("v5_failures", ()))
            for cid in decision["candidate_ids"]:
                is_exported = cid in admitted
                accepted[root] += is_exported
                released[root].append(labels.get(cid) if is_exported else False)
    report = {}
    for root in state["book"]:
        window = released[root][-policy.window :]
        cap = policy.root_limit(window)
        disabled = failures[root] >= params["collapse_limit"]
        quota = cap > 0 and accepted[root] >= cap
        report[root] = dict(
            attempts=len(released[root]),
            recent=window,
            exports=accepted[root],
            cap=cap,
            v5_failures=failures[root],
            yield_stopped=cap == 0,
            collapse_disabled=disabled,
            quota_full=quota,
            available=0 if disabled else max(0, cap - accepted[root]),
        )
    return report


def stop_counts(roots):
    """按停止原因统计母体数量。"""
    return {
        key: sum(row[key] for row in roots.values())
        for key in ("yield_stopped", "collapse_disabled", "quota_full")
    }


def selected_parent(state, seeds, controller, slot):
    """按前沿策略和剩余名额选择下一母体。"""
    states = [{"root_id": s["id"]} for s in seeds]
    batch = state["batch"] + 1

    def intake():
        """选择允许进入当前搜索阶段的母体。"""
        order = state.get("intake_order")
        while state["intake"] < len(states):
            idx = state["intake"]
            state["intake"] += 1
            s_item = {"root_id": order[idx]} if order else states[idx]
            choice, _ = controller.select_frontier([s_item], 0, None, None)
            if choice:
                return choice, "root_intake"
        return None, "exhausted"

    if intake_slot(batch, slot, state["intake"], len(states)):
        choice, rule = intake()
        if choice:
            return choice, rule
    if not state["outer_rounds"]:
        return None, "exhausted"
    state["tier2_fair_slot"] = slot in (0, 4)
    scores = {
        k: {
            root: state["joint_hits"][root] / max(1, b["attempts"])
            for root, b in state["book"].items()
        }
        for k in ("same_state_joint", "ordinary_sun")
    }
    choice, state["cursor"], why = controller.choose(
        states,
        state["cursor"],
        {},
        [],
        scores,
        "fair_rotation" if state["tier2_fair_slot"] else "investment",
    )
    return (choice, why["selection_rule"]) if choice else intake()


# ===========================================================
#                        Initial State
# ===========================================================
def initial_state(run, seeds):
    """用首批种子建立调度节点和运行账本。"""
    nodes = []
    seed_dir = run / "roots"
    seed_dir.mkdir(exist_ok=True)
    for i, s in enumerate(seeds):
        path = seed_dir / f"{i:03d}.json"
        save(path, s["structure"])
        nodes.append(
            dict(
                id=s["id"],
                root=s["id"],
                path=str(path),
                depth=0,
                energy=s["e_hull_distance"],
                ordinal=i,
                substitutions=0,
                spent=[],
                retired=False,
            )
        )
    return dict(
        batch=0,
        raw=0,
        formal=0,
        calls=0,
        tokens=0,
        token_upper=0,
        unknown_usage=0,
        intake=0,
        cursor=0,
        nodes=nodes,
        records=[],
        healthy=[],
        target_rows=[],
        outer_rounds=[],
        probes={},
        joint_hits={s["id"]: 0 for s in seeds},
        book={s["id"]: dict(attempts=0, hits=0) for s in seeds},
    )


def settle(state, rows, target, folder, gate, investment):
    """将已完成候选的终态及判定结果写回运行状态。"""
    from aligned_quality import target_eligibility

    measured = []
    for row in rows:
        row["admission"] = row["status"]
        if "official_path" not in row:
            continue
        outcome = read(Path(row["official_path"]))
        entry = outcome.get("entry") or {}
        row["v5_failure"] = bool(
            row.get("formal")
            and (
                outcome.get("official_timeout")
                or outcome["status"] in ("official_invalid", "resource_quarantined")
                or entry.get("official_valid") is False
            )
        )
        item = dict(
            id=row["candidate_id"],
            root=row["root_id"],
            input_path=row["input_path"],
            input_sha256=row["input_sha256"],
            final_path=(entry.get("final") or {}).get("json"),
        )
        row["admission"] = gate.decide(outcome, item, target - len(state["healthy"]))
        if row["admission"] == "accepted":
            item["final_sha256"] = entry["final"]["sha256"]
            state["healthy"].append(item)
            if entry.get("search_proxy_only"):
                if not state.get("mp_blind") or not (
                    entry["science"]["structure_sha256"]
                    == entry["topology"]["structure_sha256"]
                    == item["final_sha256"]
                ):
                    raise ValueError("Unbound blind-search feedback")
                eligible = (
                    entry["mp_stable"]
                    and entry["quality_passed"]
                    and entry["topology"]["predicted_class"] in ("TI_or_TCI", "TSM")
                )
            else:
                if state.get("mp_blind"):
                    raise ValueError("Blind search received reference feedback")
                eligible, _ = target_eligibility(entry)
            if eligible is None:
                raise ValueError("Healthy candidate has incomplete target evidence")
            entry["target_hit"] = bool(eligible)
            measured.append(entry)
            # A reserve can be exported, but cannot seed second-order edits.
            if row["substitutions"] < 4 and not row.get("slate_swap"):
                state["nodes"].append(
                    dict(
                        id=item["id"],
                        root=item["root"],
                        path=item["input_path"],
                        depth=row["depth"],
                        energy=entry["official_hull_eV_per_atom"],
                        ordinal=len(state["nodes"]),
                        substitutions=row["substitutions"],
                        spent=[],
                        retired=False,
                    )
                )
    inv = investment(measured, [r["candidate_id"] for r in measured if r["target_hit"]])
    if inv["unknown"]:
        raise ValueError("Unresolved investment feedback")
    if state.get("mp_blind"):
        inv["search_proxy_only"] = True
    save(folder / "invest_batch.json", inv)
    for r, i in zip(measured, inv["rows"], strict=True):
        k = r["root_id"]
        state["joint_hits"][k] += int(r["target_hit"])
        state["book"][k]["hits"] += int(r.get("mp_stable", r["official_hit"]))
        state["target_rows"].append(
            dict(
                candidate_id=r["candidate_id"],
                root_id=k,
                target_hit=r["target_hit"],
                topology=r["topology"],
                invest=i["invest"],
                Ed=r["official_hull_eV_per_atom"],
                **(
                    dict(search_proxy_only=True, quality_passed=r["quality_passed"])
                    if state.get("mp_blind")
                    else {}
                ),
            )
        )
    return rows


# ===========================================================
#                         Materialize
# ===========================================================
def materialize(run, state):
    """从当前状态生成可供检查的运行记录。"""
    rows = []
    for path in state["records"]:
        rows.extend(read(Path(path)))
    if len(rows) != state["raw"]:
        raise ValueError("Attempt ledger disagrees with committed batches")
    atomic_lines(run / "candidates.jsonl", rows)
    costs = {
        key: state[key]
        for key in (
            "batch",
            "raw",
            "formal",
            "calls",
            "tokens",
            "token_upper",
            "unknown_usage",
        )
    }
    ledger = dict(
        **costs,
        healthy=len(state["healthy"]),
        automatic_arm_retries=0,
        dispositions=dict(Counter(r["admission"] for r in rows)),
        candidates=[
            {
                k: r.get(k)
                for k in (
                    "candidate_id",
                    "root_id",
                    "formal",
                    "status",
                    "admission",
                    "official_path",
                )
            }
            for r in rows
        ],
    )
    save(run / "resource_ledger.json", ledger)
    save(run / "healthy_exports.json", state["healthy"])


def commit(run, state):
    """保存已完成批次并更新断点位置。"""
    # Immutable batch.state plus an atomic pointer is the only restart authority.
    path = run / f"batch_{state['batch']:04d}" / "state.json"
    path.parent.mkdir(exist_ok=True)
    save(path, state)
    save(
        run / "checkpoint.json",
        dict(batch=state["batch"], path=str(path), sha256=digest(path)),
    )
    materialize(run, state)


def restore(run):
    """核验断点所属目录、内容和批次后恢复运行。"""
    pointer = read(run / "checkpoint.json")
    path = Path(pointer["path"])
    if path.parent.parent != run or digest(path) != pointer["sha256"]:
        raise ValueError("Checkpoint identity mismatch")
    state = read(path)
    if state["batch"] != pointer["batch"]:
        raise ValueError("Checkpoint batch mismatch")
    materialize(run, state)
    return state


def choose_slot(s, seeds, ctl, slot):
    """为当前席位选择新母体或已有前沿节点。"""
    pending = s.setdefault("pending_intake", [])
    if pending and (s["batch"] == 0 or slot % 2 == 0):
        for root in pending[:]:
            choice, _ = ctl.select_frontier([dict(root_id=root)], 0, None, None)
            if choice:
                pending.remove(root)
                return choice, "root_intake"
    return selected_parent(s, seeds, ctl, slot)


# ===========================================================
#                      Intake Validation
# ===========================================================
def checked_intake(prepared, source, reference=None):
    """在使用预制种子前核对来源、结构及健康检查记录。"""
    doc = read(prepared / "seeds.json")
    if doc["contract"]["seed_sha256"] != sha(source) or (
        reference is not None and doc["contract"]["reference_sha256"] != sha(reference)
    ):
        raise ValueError("Source or reference digest differs")
    rows = csv_rows(source)
    seeds = doc["seeds"]
    if len({s["id"] for s in seeds}) != len(seeds) or len(seeds) != 400:
        raise ValueError("Expected 400 distinct roots")
    for seed in seeds:
        row = rows[seed["source_row_index"]]
        health = seed["health"]
        Structure.from_dict(seed["structure"])
        if (
            row["mbid"] != seed["id"]
            or hashlib.sha256(row["structure"].encode()).hexdigest()
            != seed["source_sha256"]
            or structure_digest(seed["structure"]) != seed["structure_sha256"]
            or health["status"] not in ("pass", "physical_miss")
            or health["valid"] is not True
            or health["final_sha256"] != seed["structure_sha256"]
        ):
            raise ValueError("Invalid root receipt: " + seed["id"])
        seed.pop("stratum", None)
        seed.pop("gap pbe", None)
    return seeds
