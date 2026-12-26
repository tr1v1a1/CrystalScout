"""Wave measurements and final audit against settled structure versions."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from ase.data import covalent_radii
from pymatgen.core import Composition, Structure
from scipy.optimize import linprog

from memory.library import TI
from memory.paths import data_file
from physics.assets import CSV, read, save
from physics.edit_geometry import inversion_sites, resolve
from physics.evaluation.settlement import audit_nonempty
from physics.evaluation.terminal import verify_terminal
from physics.periodic import periodic_ranks
from tools.compiler.goals import FinalGoal
from tools.compiler.protocol import compact


# ===========================================================
#             Phase Index and Competing Structures
# ===========================================================
@lru_cache(None)
def index(source):
    """建立候选记录的查找表。"""
    table = defaultdict(list)
    with source.open() as stream:
        for counts, energy, formula, ident in map(json.loads, stream):
            table[tuple(sorted(counts))].append((counts, energy, formula, ident))
    if sum(map(len, table.values())) != 154718:
        raise ValueError("Incomplete phase catalogue")
    return table


def decompose(counts, phases):
    """Solve in numbers of formula units, so coefficients balance a reduced product."""
    names = sorted(counts)
    mat = np.array([[r[0].get(k, 0) for r in phases] for k in names], dtype=float)
    rhs = np.array([counts[k] for k in names])
    energy = np.array([e * sum(c.values()) for c, e, _, _ in phases])
    result = linprog(energy, A_eq=mat, b_eq=rhs, bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError("Unsupported chemical system")
    residual = float(np.max(np.abs(mat @ result.x - rhs)))
    if residual > 1e-7:
        raise ArithmeticError("Unbalanced decomposition")
    mixture = [
        dict(id=row[3], formula=row[2], coefficient=float(v))
        for row, v in zip(phases, result.x)
        if v > 1e-10
    ]
    return dict(
        floor_eV_atom=float(result.fun / rhs.sum()), phases=mixture, residual=residual
    )


@lru_cache(1024)
def floor(formula, source):
    """查询目标配比对应的参考能量下界。"""
    counts = Composition(formula).get_el_amt_dict()
    rows = [
        r
        for n in range(1, len(counts) + 1)
        for group in combinations(sorted(counts), n)
        for r in index(source).get(group, ())
    ]
    return decompose(counts, rows)


def read_cell(path):
    """从已保存的结构记录恢复晶胞。"""
    return Structure.from_dict(read(Path(path)))


def symmetry_info(cell, tolerances=(0.10,)):
    """在给定容差下提取晶体对称性信息。"""
    _, tol, ds = resolve(cell, tolerances=tolerances)
    if ds is None:
        return None, None, None
    rotations = np.unique(ds.rotations, axis=0)
    return (
        int(ds.number),
        bool(np.any(np.all(rotations == -np.eye(3), axis=(1, 2)))),
        len(rotations),
    )


def symmetry(cell, tolerances=(0.10,)):
    """汇总晶体的空间群及相关对称性特征。"""
    return symmetry_info(cell, tolerances)[:2]


def competitors(failures, *, mp=None):
    """收集与候选配比相关的竞争相记录。"""
    counts = Counter()
    details = []
    for kind, key, formula, energy in failures:
        row = dict(stage=kind, id=key, formula=formula)
        try:
            ref = (
                mp.floor(formula, live=False)
                if mp is not None
                else floor(formula, data_file("phases.jsonl"))
            )
            phases = ref["phases"]
            total = Composition(formula).num_atoms
            mixture = [
                dict(
                    p,
                    atom_share=p["coefficient"]
                    * Composition(p["formula"]).num_atoms
                    / total,
                )
                for p in phases
            ]
            row.update(meV_atom=1000 * (energy - ref["floor_eV_atom"]), mixture=mixture)
            counts.update(sorted({p["formula"] for p in phases}))
        except (ArithmeticError, ValueError, RuntimeError, KeyError):
            row["unknown"] = True
        details.append(row)
    return counts.most_common(3), details


def internal_rms(before, after):
    """Periodic internal displacement in the final lattice, in angstroms."""
    if before.atomic_numbers != after.atomic_numbers:
        return None
    distances = [
        after.lattice.get_distance_and_image(a, b)[0]
        for a, b in zip(before.frac_coords, after.frac_coords, strict=True)
    ]
    return float(np.sqrt(np.mean(np.square(distances))))


TM = {*range(21, 30), *range(39, 48), *range(72, 80)}


def corner_network(adj):
    """检查角共享连接形成的局域网络。"""
    def relative(a, b):
        """计算相对当前参照量的变化。"""
        return (b[0], *(y - x for x, y in zip(a[1:], b[1:])))

    arms = {}
    for site, neighbors in adj.items():
        if len(neighbors) < 4:
            continue
        links = [
            (a, b)
            for a, b in combinations(neighbors, 2)
            if relative(a, b) in adj.get(a[0], ())
        ]
        counts = Counter(p for link in links for p in link)
        isolated = {frozenset((a, b)) for a, b in links if counts[a] == counts[b] == 1}
        if len(isolated) >= 2:
            arms[site] = isolated
    for i, pairs in arms.items():
        for a, b in pairs:
            if all(
                frozenset((relative(p, (i, 0, 0, 0)), relative(p, q)))
                in arms.get(p[0], ())
                for p, q in ((a, b), (b, a))
            ):
                return True
    return False


# ===========================================================
#           Structure Networks and Goal Diagnostics
# ===========================================================
def network(cell):
    """汇总候选晶胞的周期连接特征。"""
    z = np.asarray(cell.atomic_numbers)
    rad = covalent_radii[z]
    cutoff = max(4.5, 2.7 * rad.max()) + 1e-8
    i, j, images, d = cell.get_neighbor_list(cutoff)
    if not len(d):
        # Sparse structures may have only distant periodic self-neighbours.
        i, j, images, d = cell.get_neighbor_list(min(cell.lattice.abc) + 1e-6)
    ratio = d / (rad[i] + rad[j])
    bonded = ratio <= 1.35 + 1e-9
    edges = np.column_stack((i, j, images)).round().astype(int)
    ranks = periodic_ranks(range(len(cell)), edges[bonded].tolist())
    tm = np.isin(z, list(TM))
    mask = tm[i] & tm[j]
    nearest = np.full(len(cell), np.inf)
    np.minimum.at(nearest, i[mask], d[mask])
    links = mask & bonded & (d <= 1.18 * np.minimum(nearest[i], nearest[j]) + 1e-9)
    adj = defaultdict(set)
    for a, b, x, y, zz in edges[links].tolist():
        adj[a].add((b, x, y, zz))
    return dict(
        periodic_rank=max(row["rank"] for row in ranks),
        has_tm_corner_sharing_triangles=corner_network(adj),
    )


def target(cell, dual, goal: FinalGoal | None, *, errors=None):
    """计算当前目标所需的诊断量。"""
    if goal is None:
        return None
    final = goal
    goal = final.record()
    if goal.get("min_gap") is not None:
        raise ValueError("min_gap is unsupported. Leave it null.")
    labels = [
        dual.get(v, {}).get("predicted_class") for v in ("primitive", "conventional")
    ]
    if any(v not in (TI, "TSM", "trivial") for v in labels):
        return None
    channel = goal.get("channel", TI)
    try:
        if not final.evaluate(cell):
            return False
    except ValueError as exc:
        # Keep a data-dependent predicate failure separate from a negative verdict.
        if errors is not None:
            errors.append(str(exc))
        return None
    if channel != "any" and any(v != channel for v in labels):
        return False
    sg, centro = symmetry(cell)
    if sg is None:
        return None
    geom = network(cell)
    rank = geom["periodic_rank"]
    if (
        "triangle" in goal
        and goal["triangle"] != geom["has_tm_corner_sharing_triangles"]
    ):
        return False
    if "local_inversion" in goal:
        _, tol, ds = resolve(cell, tolerances=(0.10,))
        if any(inversion_sites(cell, ds, tol)) != goal["local_inversion"]:
            return False
    syms = set(cell.symbol_set)
    return (
        centro == goal.get("centro", centro)
        and rank >= goal.get("rank_min", 0)
        and rank == goal.get("rank", rank)
        and ("heavy" not in goal or (max(cell.atomic_numbers) >= 50) == goal["heavy"])
        and (
            not goal.get("any_elements")
            or bool(syms.intersection(goal["any_elements"]))
        )
        and syms.issuperset(goal.get("elements", ()))
        and ("sg" not in goal or goal["sg"][0] <= sg <= goal["sg"][1])
    )


def hard_events(counts, last, top, pressure, alerts, stop, seats):
    """Use settled denominators. Merely visiting preferred roots never triggers a call."""
    events = []
    if counts["F"] < seats and stop in (
        "screen_or_edit_cap",
        "no_dispatchable_page",
        "no_progress",
        "scan_cap",
        "route_exhausted",
    ):
        events.append("supply")
    if pressure >= 10 and top and 2 * top[0][1] >= pressure:
        events.append("phase")
    for name, pairs, loss in (
        ("inversion", "inv_pairs", "inv_loss"),
        ("symmetry", "sg_pairs", "sym_loss"),
    ):
        if counts[pairs] >= 10 and 2 * counts[loss] >= counts[pairs]:
            events.append(name)
    if alerts:
        events.append("geometry")
    if last and counts["G"] is not None and last["G"] is not None:
        if counts["G"] == last["G"] == 0:
            events.append("switch_required")
        # A drop of at least 25 percentage points on two comparable waves.
        m, n = last["F"], counts["F"]
        if min(m, n) >= 10 and 4 * (last["G"] * n - counts["G"] * m) >= m * n:
            events.append("yield_drop")
    return events


def bound_ledger(ledger, limit):
    """Bound only the planner view. Route enforcement uses the complete wave list."""
    if len(compact(ledger).encode()) > limit:
        ledger["tried"] = [row[-2:] for row in ledger["tried"]]
    if len(compact(ledger).encode()) > limit:
        ledger.pop("avoid", None)
    while len(compact(ledger).encode()) > limit and len(ledger["tried"]) > 1:
        ledger["tried"].pop(0)
        ledger["earlier_waves"] = ledger.get("earlier_waves", 0) + 1
    if len(compact(ledger).encode()) > limit:
        raise ValueError("Oversize ledger")


# ===========================================================
#                         Wave Summary
# ===========================================================
def wave_summary(route, rows, state, prior, goal, remaining, *, stop=None, seats=40):
    """汇总一个波次的供给、命中和失败情况。"""
    result = Counter()
    labels = {r["candidate_id"]: r for r in state["target_rows"]}
    failures = list(route.failures)
    outcomes = []
    for r in rows:
        cid = r["candidate_id"]
        admitted = r["admission"] == "accepted"
        result["F"] += 1
        result["N"] += admitted
        out = read(r["official_path"]) if r.get("official_path") else {}
        entry = out.get("entry") or {}
        strict = admitted and labels[cid]["target_hit"]
        sun = admitted and entry.get("mp_stable", entry.get("official_hit")) is True
        if getattr(route, "decisions", None):
            route.decisions.settle(r, entry, strict)
        result["SUN"] += sun
        result["T"] += strict
        hit = None
        if entry.get("official_valid") and entry.get("dual"):
            c = read_cell(entry["final"]["json"])
            before = read_cell(r["raw_path"])
            old, inv, order = symmetry_info(before)
            new, after, final_order = symmetry_info(c)
            if old and new:
                result["sg_pairs"] += 1
                result["sg_change"] += old != new
                result["sym_loss"] += final_order < order
                result["inv_pairs"] += inv
                result["inv_loss"] += inv and not after
            if r["prescreen"].get("xbert_class"):
                result["label_pairs"] += 1
                result["flips"] += (
                    entry["dual"]["conventional"]["predicted_class"]
                    != r["prescreen"]["xbert_class"]
                )
            if strict and goal:
                hit = target(c, entry["dual"], goal)
                result["G"] += hit is True
                result["unknown"] += hit is None
            ed = entry["official_hull_eV_per_atom"]
            if ed >= 0:
                failures.append(
                    (
                        "final",
                        cid,
                        c.composition.reduced_formula,
                        entry["original_energy_eV_per_atom"],
                    )
                )
                result["near"] += bool(
                    ed <= 0.005
                    and entry.get("quality_passed")
                    and entry["topology"]["predicted_class"] in (TI, "TSM")
                    and (
                        state.get("mp_blind")
                        or all(
                            entry["reference_novelty"].get(k)
                            for k in ("composition_novel", "structure_novel")
                        )
                    )
                )
        outcomes.append(
            dict(
                id=cid,
                root=r["root_id"],
                admission=r["admission"],
                status=r["status"],
                sun=sun,
                strict=strict,
                goal=hit,
                action=r["action"],
            )
        )
    if state.get("mp_blind"):
        top, decomp = competitors(failures, mp=route.excluded)
    else:
        top, decomp = competitors(failures)
    if goal is None:
        # Default campaigns do not build compiler observations or carry a tool ledger.
        return dict(
            counts={k: result[k] for k in ("F", "N", "SUN", "T")} | dict(result),
            outcomes=outcomes,
            stats=dict(route.stats),
            admission=dict(Counter(r["admission"] for r in rows)),
            dossier=dict(raw=route.used, static=route.static_used),
            competitors=top,
            decomposition=decomp,
        )
    flags = []
    if route.preferred_exhausted():
        flags.append("priority_spent")
    stats = route.stats
    n = stats["geometry_checked"]
    alerts = {}
    for k in (
        "atom_count",
        "periodic_atoms_too_close",
        "element_dependent_periodic_collision",
        "volume_per_atom",
    ):
        tests = stats.get("tested_" + k, n)
        rejects = stats.get("blocked_" + k, stats["reject_" + k])
        if tests and rejects > 0.8 * tests:
            alerts[k] = [rejects, tests]
    counts = {
        k: result[k]
        for k in (
            "F",
            "N",
            "SUN",
            "T",
            "G",
            "near",
            "unknown",
            "sg_change",
            "sg_pairs",
            "inv_loss",
            "inv_pairs",
            "flips",
            "label_pairs",
            "sym_loss",
        )
    }
    events = hard_events(
        counts,
        prior[-1]["counts"] if prior else None,
        top,
        len(failures),
        alerts,
        stop,
        seats,
    )
    flags.extend(events)

    def slope(key):
        """从已有序列估计随搜索进程变化的趋势。"""
        if not prior or not result["F"] or not prior[-1]["counts"]["F"]:
            return None
        last = prior[-1]["counts"]
        return round(100 * (result[key] / result["F"] - last[key] / last["F"]), 2)

    trends = {k: slope(k) for k in ("SUN", "T", "G")}
    # Compact arrays have a fixed legend in the immutable tool manual.
    gate = [
        stats[k]
        for k in (
            "geometry_checked",
            "reject_periodic_atoms_too_close",
            "reject_volume_per_atom",
            "reject_element_dependent_periodic_collision",
            "reject_reference_composition",
            "reject_seen_structure",
            "reject_magnetic_moment",
            "reject_static_energy",
            "reject_trivial",
            "reject_dynamic_sibling_hull",
            "reject_framework_cap",
            "recipe_excluded",
            "recipe_electronic",
            "recipe_avoid",
            "recipe_avoid_phase",
        )
    ]
    dossier = dict(
        y=list(counts.values()),
        delta=trends,
        gates=gate,
        top=top,
        pressure=len(failures),
        flags=flags,
        alerts=alerts,
        raw=route.used,
        static=route.static_used,
        supply=route.supply(),
    )
    if route.book:
        dossier.update(
            stop=stop,
            reachable=route.final_counts,
            scans=stats["plan_scans"],
            compile=stats["compile_constructed"],
            passed=stats["passed_predicate"],
            quota=[stats[k + "_actions"] for k in ("permanent", "temporary")],
        )
    if decomp:
        dossier["example"] = next(
            (
                [
                    r["formula"],
                    [[p["formula"], round(p["coefficient"], 3)] for p in r["mixture"]],
                ]
                for r in decomp
                if "mixture" in r
            ),
            None,
        )
    for key in ("example", "delta", "top"):
        if len(compact(dossier).encode()) > (980 if route.book else 600):
            dossier.pop(key, None)
    ledger = dict(
        left=remaining,
        tried=[w["route"] + [w["counts"]["G"]] for w in prior]
        + [route.identity + [counts["G"]]],
        avoid=[k for k, n in top if n >= 3],
    )
    bound_ledger(ledger, route.ledger_bytes)
    if len(compact(dossier).encode()) > (980 if route.book else 600):
        raise ValueError("Oversize observation")
    return dict(
        route=route.identity,
        counts=counts,
        stats=dict(stats),
        **(dict(initial_reach=route.initial_counts) if route.book else {}),
        flags=flags,
        hard_events=events,
        changes_pp=trends,
        outcomes=outcomes,
        competitors=top,
        decomposition=decomp,
        top=top,
        dossier=dossier,
        ledger=ledger,
        admission=dict(Counter(r["admission"].split(":")[0] for r in rows)),
    )


# ===========================================================
#                   Final Results and Audit
# ===========================================================
def finish_and_audit(run, state, limits, started, reason, goal, rep7):
    """冻结派工结果并完成独立终检和诊断。"""
    if goal and goal.min_gap is not None:
        raise ValueError("min_gap is unsupported. Leave it null.")
    t = time.monotonic()
    result = verify_terminal(run, state, limits, CSV, started, reason)
    save(run / "result.json", result)
    t1 = time.monotonic()
    records = [r for path in state["records"] for r in read(path)]
    by_id = {r["candidate_id"]: r for r in records}
    finals = []
    if result["total_structures"]:
        if state.get("mp_blind"):
            audit_nonempty(run, CSV, result, mp_blind=True)
        else:
            audit_nonempty(run, CSV, result)
        term = run / "terminal_batch"
        entries = {
            e["candidate_id"]: e for e in read(term / "target_metrics.json")["entries"]
        }
        for row, dual in zip(
            read(run / "waterfree_candidate_audit.json"),
            read(term / "dual_cells.json"),
            strict=True,
        ):
            cid = row["id"]
            if cid != dual["id"]:
                raise ValueError("Unbound cell")
            r = by_id[cid]
            # Labels, geometry and scores below always refer to the terminal pass.
            saved = entries[cid]["final"]
            if not (saved["sha256"] == dual["final_sha256"] == row["final_sha256"]):
                raise ValueError(
                    "Terminal audit received mismatched structure versions"
                )
            final = read_cell(saved["json"])
            before = read_cell(r["raw_path"])

            rms = internal_rms(before, final)
            views = [dual[v] for v in ("primitive", "conventional")]
            labels = [v["predicted_class"] for v in views]
            errors = []
            match = target(final, dual, goal, errors=errors) if goal else None
            grade = (
                "consistent"
                if row["invest"] and labels[0] == labels[1]
                else ("strict" if row["strict"] else "other")
            )
            finals.append(
                dict(
                    id=cid,
                    root=row["root"],
                    formula=row["formula"],
                    framework=row["framework"],
                    SUN=row["ordinary"],
                    T=row["strict"],
                    G=(match if row["strict"] else False) if goal else None,
                    **({"goal_match": match} if goal else {}),
                    **({"goal_error": errors[0]} if errors else {}),
                    grade=grade,
                    dual=labels,
                    probability=[v["probabilities"] for v in views],
                    **(
                        dict(reference_only=row["reference_only"])
                        if state.get("mp_blind")
                        else {}
                    ),
                    final_filling=row.get("final_filling"),
                    final_sha256=row["final_sha256"],
                    margin_meV=-1000 * row["mp_Ed"],
                    rms_A=rms,
                    sg=symmetry(final)[0],
                    over30=before.volume / len(before) > 30,
                    new_root=row["root"] not in rep7,
                )
            )

    def subset(name):
        """在指定的候选子集内重算统计量。"""
        if name == "over30":

            def include(r):
                """判断记录是否属于本次统计范围。"""
                raw = read_cell(r["raw_path"])
                return raw.volume / len(raw) > 30

        else:

            def include(r):
                """判断记录是否属于本次统计范围。"""
                return r["root_id"] not in rep7

        group = [r for r in finals if r[name]]
        return dict(
            F=sum(include(r) for r in records),
            N=len(group),
            T=sum(r["T"] for r in group),
            SUN=sum(r["SUN"] for r in group),
            clusters=len({r["framework"] for r in group}),
        )

    save(run / "finals.json", finals)
    gate = read(run / "terminal_framework_gate.json")
    return dict(
        F=state["formal"],
        N=len(finals),
        SUN=result["Y_S"],
        T=result["Y_T"],
        I=result["Y_T_invest"],
        G=sum(r["G"] is True for r in finals) if goal else None,
        unknown_goal=sum(r["goal_match"] is None for r in finals) if goal else 0,
        settled=result["settled"],
        release_eligible=result["release_eligible"],
        over30=subset("over30"),
        new_root=subset("new_root"),
        clusters=gate["clusters"],
        maximum=gate["max_exports"],
        T_clusters=len({r["framework"] for r in finals if r["T"]}),
        final_filling=dict(
            Counter((r["final_filling"] or {}).get("status", "unknown") for r in finals)
        ),
        levels=dict(Counter(r["grade"] for r in finals)),
        terminal_ok=gate["terminal_within_online_cap"]
        and not gate["odd_ids"]
        and not gate["exploded_ids"],
        completed=result["completed"],
        stop=reason,
        terminal_s=t1 - t,
        audit_s=time.monotonic() - t1,
    )
