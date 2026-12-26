"""Read-only planning queries. No physics pool, model, dispatch or persistent ticket."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import copy

from agent.menus import physical_protection
from memory.frontier import Frontier, eligible_nodes, modes_for
from memory.reservations import Reservations, geometry_key
from memory.structure_index import LazyMenuAndBucketMatcher
from physics.crystal_primitives import public_row
from physics.edit_geometry import view
from physics.physical_gates import FRAMEWORK_CAP
from tools.compiler import sandbox
from tools.compiler.recipe import MODES, ORDERED, Recipe, phase_system


# ===========================================================
#                Frontier Snapshots and Supply
# ===========================================================
def snapshot(route):
    """记录当前前沿的供给快照。"""
    dry = copy(route)
    dry.stats, dry.decisions = Counter(), None
    gates = dry.gates = copy(route.gates)
    committed = (gates.raw, gates.input, gates.final)
    for name, tracker in zip(("raw", "input", "final"), committed, strict=True):
        fork = tracker.fork()
        fork.structures = tracker.structures.copy()
        setattr(gates, name, fork)
    current = getattr(route.gates, "planning", None)
    ledger = gates.planning = Reservations((gates.raw, gates.input, gates.final))
    if current:
        ledger.temporary = current.temporary.copy()
        ledger.counts = current.counts.copy()
    return dry


def seats(gates, cell):
    """汇总可派工的席位。"""
    key = geometry_key(cell)
    prim = gates.raw.primitive(key, cell)
    committed, room, _ = gates.planning.inspect(key, prim)
    return key, prim, committed, room


def action_summary(action):
    """提取编辑动作的摘要。"""
    return [f"{e['from']}>{e['to']}@{','.join(map(str, e['sites']))}" for e in action["edits"]]


def probe_route(route, pool_id, operator_mode, recipe, sample_limit):
    """探查指定路线的可用候选。"""
    if operator_mode not in MODES or type(sample_limit) is not int or not 1 <= sample_limit <= 64:
        raise ValueError("Invalid probe mode or sample bound")
    rule = Recipe(**recipe)
    if set(rule.avoid) & route.required or any(
        phase_system(p) <= route.required for p in rule.avoid_phases
    ):
        raise ValueError("Recipe excludes required elements")
    dry = snapshot(route)
    if pool_id not in route.lib.pools or not route.lib.pools[pool_id]:
        raise ValueError("Select a nonempty pool")
    roots = set(route.lib.pools[pool_id])
    active = eligible_nodes(route.state, roots, operator_mode)
    allowed = physical_protection(route.state)
    nodes = [
        n
        for n in active
        if allowed[n["root"]]["available"] and n["depth"] < 3 and n["substitutions"] < 4
    ]
    dry.stats["inactive_parents"] = len(active) - len(nodes)
    # Disperse the sample over parents. A sample miss never certifies exhaustion.
    take = min(len(nodes), sample_limit, 16)
    selected = [nodes[i * len(nodes) // take] for i in range(take)]
    book = Frontier(dry, rule, operator_mode, focused=True)
    book.scan_limit = 8192
    book.defer_predicate = True
    book.extend(selected)
    pending = deque((node, deque(book.order(node, operator_mode))) for node in selected)
    rows, candidates = [], []
    peers = LazyMenuAndBucketMatcher()
    while pending and dry.stats["geometry_checked"] < sample_limit:
        node, edits = pending.popleft()
        if not edits:
            continue
        edit = edits.popleft()
        if edits:
            pending.append((node, edits))
        ident = node["id"]
        pair = book.build(ident, edit, route.seen, peers, dry.stats)
        if pair:
            item, cell = pair
            parent = book.parents[ident, operator_mode in ORDERED].cell
            row = public_row(view(parent), item["family"], view(cell))
            rows.append(row)
            candidates.append((node, item, cell, row["child"]["space_group"]))
    flags = sandbox.run_many([rule.predicate], rows)
    parents, frameworks, examples = set(), Counter(), []
    used = Counter()
    for (node, item, cell, sg), (ok,) in zip(candidates, flags, strict=True):
        if not ok:
            dry.stats["predicate"] += 1
            continue
        root = node["root"]
        key, prim, _, room = seats(dry.gates, cell)
        if not room or used[root] >= allowed[root]["available"]:
            dry.stats["quota"] += 1
            continue
        dry.gates.planning.reserve(key, prim, 1)
        used[root] += 1
        parents.add(node["id"])
        family = dry.lib.clusters[root]
        frameworks[family] += 1
        if len(examples) < 3:
            examples.append(
                dict(
                    parent=node["id"],
                    op=item["family"],
                    edit=action_summary(item["action"]),
                    formula=cell.composition.reduced_formula,
                    sg=sg,
                    family=family,
                )
            )
    feasible = sum(used.values())
    truncated = book.cut or len(nodes) > take or any(edits for _, edits in pending)
    return dict(
        status="ok" if feasible else "sample_empty" if truncated else "empty",
        recipe_id=rule.id,
        examined_parents=take,
        checked=dry.stats["geometry_checked"],
        geometry_valid=len(rows),
        feasible=feasible,
        parents=len(parents),
        root_families=len(frameworks),
        distribution=frameworks.most_common(5),
        blocked={
            k: v
            for k, v in dry.stats.items()
            if v and not k.startswith("tested_") and k not in ("geometry_checked", "plan_scans")
        },
        plan_scans=dry.stats["plan_scans"],
        samples=examples,
        truncated=truncated,
        physics="not run",
    )


# ===========================================================
#                       Frontier Queries
# ===========================================================
def inspect_frontier(route, pool_id, sort, limit):
    """查询当前前沿的供给信息。"""
    if sort not in ("crowded", "room") or type(limit) is not int or not 1 <= limit <= 6:
        raise ValueError("Invalid frontier sort or limit")
    dry = snapshot(route)
    lib = dry.lib
    groups = defaultdict(list)
    for k in lib.pools[pool_id]:
        groups[lib.clusters[k]].append(k)
    view_rows = []
    protected = physical_protection(route.state)
    for family, roots in groups.items():
        key, prim, occupied, room = seats(dry.gates, lib.cell(roots[0]))
        ledger = dry.gates.planning
        in_flight = max((ledger.counts[group] for group in ledger.inspect(key, prim)[2]), default=0)
        view_rows.append(
            dict(
                family=family,
                roots=len(roots),
                example=roots[0],
                committed=occupied,
                in_flight=in_flight,
                room=room,
            )
        )
    view_rows.sort(
        key=lambda row: (
            row["room"] if sort == "crowded" else -row["room"],
            -row["roots"],
            row["family"],
        )
    )
    rule = getattr(route, "previous_rule", None) or Recipe()
    for row in view_rows[:limit]:
        roots = [k for k in groups[row["family"]] if protected[k]["available"]]
        selected = set(roots[:8])
        row["sampled_roots"] = len(selected)
        row["truncated"] = len(selected) < len(roots)
        amounts = {}
        for mode in ("local", *ORDERED, "child_continue"):
            nodes = eligible_nodes(dry.state, selected, mode)
            if mode != "child_continue":
                nodes = [n for n in nodes if n["depth"] == 0]
            if not row["room"] and mode == "local":
                nodes = []
            book = Frontier(dry, rule, mode, focused=True)
            dry.stats = book.stats = Counter()
            book.scan_limit = 4096
            book.defer_predicate = True
            book.extend(nodes)
            counts = Counter()
            for n in nodes:
                ident = n["id"]
                parent = book.parents.get((ident, mode in ORDERED))
                if parent and seats(dry.gates, parent.cell)[3]:
                    for m in modes_for(mode):
                        counts[m] += len(book.available(n, m))
            row["truncated"] |= book.cut
            amounts[mode] = sum(counts.values())
            if mode == "local":
                amounts.update({m: counts[m] for m in modes_for(mode)})
        row["plans"] = amounts
    return dict(
        families=len(groups),
        cap=FRAMEWORK_CAP,
        rows=view_rows[:limit],
        scope="Anonymous parent families. Unspent plans before predicate, geometry and physics, grouped by root. Counts overlap.",
    )
