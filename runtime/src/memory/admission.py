"""Committed siblings and framework quotas, with speculative reservations isolated to one synchronous batch."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter
from pathlib import Path

from pymatgen.core import Structure

from agent import selection
from memory.campaign_state import HealthyGate
from memory.reservations import IndexedTracker, Reservations, geometry_key
from physics.assets import read
from physics.assets import save as write
from physics.physical_gates import FRAMEWORK_CAP, DynamicJointHull, composition_key


# ===========================================================
#                         Batch Gates
# ===========================================================
class BatchGates:
    """汇总批次内生效的去重和物理约束。"""
    def __init__(self):
        """Initialize BatchGates state and dependencies."""
        primitives = {}
        self.parents = {}
        self.formulas = set()
        self.admitted = None
        self.observations = {}
        self.current_parents = {}
        self.observed_keys = {}
        self.raw, self.input, self.final = (
            IndexedTracker(primitives) for _ in range(3)
        )
        self.hull = DynamicJointHull()
        self.n = 0

    def begin(self, run, state):
        """初始化当前批次的门控状态。"""
        entries = state.setdefault("waterfree_entries", [])
        assert len(entries) == len(state["healthy"])
        if self.n != len(entries):
            assert self.n == 0
            for r in entries:
                self.record(r)
        self.observations = state.setdefault("relaxed_children", {})
        self.materialize(run, state)
        self.stats = Counter()
        self.planning = Reservations((self.raw, self.input, self.final))
        self.reserved = self.raw.fork()
        self.hull_seconds = []

    def materialize(self, run, state):
        """从当前状态生成可供检查的运行记录。"""
        write(
            run / "dynamic_hull_entries.json",
            dict(batch=state["batch"], entries=state["waterfree_entries"]),
        )

    def parent(self, node):
        """获取父结构的门控信息。"""
        ident = node["id"]
        if ident not in self.parents:
            cell = Structure.from_dict(read(Path(node["path"])))
            key = geometry_key(cell)
            self.parents[ident] = (key, self.raw.primitive(key, cell), cell)
        return self.parents[ident]

    def claim(self, cell, ticket=None):
        """为候选占用可用名额。"""
        if ticket is not None:
            if ticket.remaining <= 0 or geometry_key(cell) != ticket.parent_key:
                raise ValueError(
                    "Dispatch does not belong to the reserved parent geometry"
                )
            ticket.remaining -= 1
        if self.reserved.full(cell) or self.final.full(cell) or self.input.full(cell):
            self.stats["reject_framework_cap"] += 1
            self.stats["allocation_framework_cap"] += 1
            return False
        self.reserved.add(cell)
        return True

    def record(self, r):
        """更新原始结构和输入结构的跟踪器。"""
        for tracker, field in (
            (self.raw, "raw"),
            (self.input, "input"),
            (self.final, "final"),
        ):
            cell = Structure.from_dict(read(r[field]))
            if field == "final":
                self.formulas.add(cell.composition.reduced_formula)
            ident = tracker.add(cell)
            if tracker.counts[ident] > FRAMEWORK_CAP:
                raise ValueError("Framework admission exceeded quota")
        self.hull.add(r["composition"], r["energy_eV_per_atom"])
        self.n += 1

    def append(self, state, r):
        """记录当前结果并同步门控状态。"""
        self.record(r)
        state["waterfree_entries"].append(r)

    def observe(self, parent, loc, rejected):
        """把已完成的结果纳入后续决策所用的统计量。"""
        group = self.observations.setdefault(
            parent, {"n": 0, "cap_rejections": 0, "pairs": []}
        )
        group["n"] += 1
        group["cap_rejections"] += int(rejected)
        pair = [loc["input"], loc["final"]]
        group["pairs"].append(pair)

    def retire_relaxed(self, parent):
        """登记已弛豫的候选。"""
        group = self.observations.get(parent)
        if not group or group["n"] < 2 or group["cap_rejections"] < 2:
            return False

        def saturated(tracker, path):
            """检查容量是否已耗尽。"""
            if path not in self.observed_keys:
                cell = Structure.from_dict(read(path))
                key = geometry_key(cell)
                self.observed_keys[path] = (key, tracker.primitive(key, cell))
            key, prim = self.observed_keys[path]
            return tracker.counts[tracker.lookup(key, prim)] >= FRAMEWORK_CAP

        return any(
            all(saturated(tracker, pair[i]) for pair in group["pairs"])
            for i, tracker in enumerate((self.input, self.final))
        )

    def gate_class(self, state):
        """确定候选对应的门控类别。"""
        gates = self

        class Gate(HealthyGate):
            """保存单个候选的门控判定。"""
            def __init__(self, previous):
                """Initialize Gate state and dependencies."""
                # In a single live run, super().decide already registers admitted pairs.
                if "speed" not in selection.flags():
                    super().__init__(previous)
                    return
                if gates.admitted is None:
                    gates.admitted = HealthyGate(previous)
                self.matcher = gates.admitted.matcher
                self.seen = gates.admitted.seen

            def decide(self, outcome, item, remaining):
                """按当前准入条件给出候选的判定结果。"""
                entry = outcome.get("entry") or {}
                loc = None
                if entry.get("official_valid"):
                    if not item.get("input_path") or not item.get("final_path"):
                        raise ValueError("Valid evaluation lacks geometry")
                    input_path = Path(item["input_path"])
                    raw_path = input_path.with_name("raw.json")
                    loc = dict(
                        raw=str(raw_path),
                        input=item["input_path"],
                        final=item["final_path"],
                    )
                    from physics.diagnostics import condensed

                    if not all(
                        condensed(Structure.from_dict(read(loc[f])))
                        for f in ("input", "final")
                    ):
                        gates.observe(gates.current_parents[item["id"]], loc, False)
                        gates.stats["reject_exploded_cell"] += 1
                        return "reject_exploded_cell"
                    blocked = any(
                        tracker.full(Structure.from_dict(read(loc[field])))
                        for tracker, field in (
                            (gates.raw, "raw"),
                            (gates.input, "input"),
                            (gates.final, "final"),
                        )
                    )
                    gates.observe(gates.current_parents[item["id"]], loc, blocked)
                    if blocked:
                        gates.stats["reject_framework_cap"] += 1
                        gates.stats["final_framework_cap"] += 1
                        return "reject_framework_cap"
                decision = super().decide(outcome, item, remaining)
                if decision == "accepted":
                    if loc is None:
                        raise ValueError("Missing admission geometry")
                    cell = Structure.from_dict(read(loc["final"]))
                    energy = float(entry["original_energy_eV_per_atom"])
                    gates.append(
                        state,
                        dict(
                            id=item["id"],
                            batch=state["batch"] + 1,
                            root=item["root"],
                            composition=composition_key(cell),
                            final_sha256=entry["final"]["sha256"],
                            energy_eV_per_atom=energy,
                            total_energy_eV=energy * len(cell),
                            **loc
                        ),
                    )
                return decision

        return Gate
