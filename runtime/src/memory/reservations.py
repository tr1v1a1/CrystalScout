"""First-fit committed indexes and a separate ledger for pre-request framework reservations."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Structure

from physics.assets import analyzer
from physics.physical_gates import FRAMEWORK_CAP, AnonymousFrameworkTracker


# ===========================================================
#                         Geometry Key
# ===========================================================
def geometry_key(cell):
    """构建用于比较几何结构的键。"""
    digest = hashlib.sha256()
    digest.update(cell.lattice.matrix.astype("<f8").tobytes())
    digest.update(np.mod(cell.frac_coords, 1.0).astype("<f8").tobytes())
    return digest.digest()


# ===========================================================
#                       Indexed Tracker
# ===========================================================
class IndexedTracker(AnonymousFrameworkTracker):
    """按索引跟踪已见骨架。"""
    def __init__(self, primitives):
        """Initialize IndexedTracker state and dependencies."""
        super().__init__()
        self.structures = primitives
        self.checked = {}

    def primitive(self, key, cell):
        """提取原胞用于骨架比较。"""
        if key not in self.structures:
            erased = Structure(
                cell.lattice, ["Si"] * len(cell), cell.frac_coords, to_unit_cell=True
            )
            prim = analyzer(erased).get_primitive_standard_structure()
            try:
                prim = prim.get_reduced_structure("niggli")
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                prim = prim.copy()
            self.structures[key] = prim
        return self.structures[key]

    def lookup(self, key, prim, insert=False):
        """从索引查找匹配的骨架。"""
        if key in self.membership:
            return self.membership[key]
        bucket = self.reps[len(prim)]
        for ident, other in bucket[self.checked.get(key, 0) :]:
            if self.matcher.fit(prim, other):
                self.membership[key] = ident
                return ident
        self.checked[key] = len(bucket)
        if insert:
            bucket.append((key, prim))
            self.membership[key] = key
            return key

    def identify(self, cell, insert=False):
        """识别结构对应的骨架。"""
        key = geometry_key(cell)
        return self.lookup(key, self.primitive(key, cell), insert)

    def fork(self):
        """创建隔离的跟踪状态用于试算。"""
        copy = IndexedTracker(self.structures)
        copy.reps = defaultdict(list, {n: rows.copy() for n, rows in self.reps.items()})
        copy.membership = self.membership.copy()
        copy.checked = self.checked.copy()
        copy.counts = self.counts.copy()
        return copy


# ===========================================================
#                            Ticket
# ===========================================================
@dataclass
class Ticket:
    """表示一次骨架容量预留。"""
    parent_key: bytes
    groups: tuple
    remaining: int


# ===========================================================
#                         Reservations
# ===========================================================
class Reservations:
    """维护跨批次的骨架名额。"""
    def __init__(self, trackers):
        """Initialize Reservations state and dependencies."""
        self.trackers = trackers
        self.counts = Counter()
        self.temporary = {}
        self.temp_lookup = {}

    def inspect(self, key, prim):
        """比较已提交和预留的骨架，检查可用名额。"""
        committed_ids = [t.lookup(key, prim) for t in self.trackers]
        groups = [(i, k) for i, k in enumerate(committed_ids) if k is not None]
        # 原始结构、输入结构与弛豫末态分别计数。取占用最大值，避免同一候选被相加三次。
        committed = max((self.trackers[i].counts[k] for i, k in groups), default=0)
        if committed >= FRAMEWORK_CAP:
            return committed, 0, tuple(groups)
        if committed_ids[0] is None:
            if key not in self.temp_lookup:
                self.temp_lookup[key] = next(
                    (
                        k
                        for k, p in self.temporary.items()
                        if len(p) == len(prim)
                        and (k == key or self.trackers[0].matcher.fit(prim, p))
                    ),
                    key,
                )
            groups.insert(0, (0, self.temp_lookup[key]))
        used = max(self.trackers[i].counts[k] + self.counts[i, k] for i, k in groups)
        return committed, FRAMEWORK_CAP - used, tuple(groups)

    def precheck(self, key, prim):
        """Only committed occupancy can rule out a geometry across batches."""
        committed, available, _ = self.inspect(key, prim)
        if committed >= FRAMEWORK_CAP:
            return "permanent"
        return "open" if available > 0 else "temporary"

    def reserve(self, key, prim, room):
        """在已有骨架和试算结果的约束下预留名额。"""
        committed, available, groups = self.inspect(key, prim)
        if not 0 < room <= available:
            raise ValueError("Reservation exceeds available quota")
        if self.trackers[0].lookup(key, prim) is None and groups[0][1] == key:
            if key not in self.temporary:
                self.temporary[key] = prim
                self.temp_lookup.clear()
        for g in groups:
            self.counts[g] += room
        return Ticket(key, groups, room)

    def refund(self, ticket, n):
        """归还未使用的骨架名额。"""
        if not 0 <= n <= ticket.remaining or any(
            self.counts[g] < n for g in ticket.groups
        ):
            raise ValueError("Refund exceeds ticket or group allocation")
        # 只退还本次预留。最后一个临时名额释放后，失效的代表结构及匹配缓存一并移除。
        ticket.remaining -= n
        for group in ticket.groups:
            self.counts[group] -= n
            if self.counts[group] == 0 and group[0] == 0:
                if self.temporary.pop(group[1], None) is not None:
                    self.temp_lookup.clear()
