"""Check the published fold table or match saved finals with --records.

Run from the repository root with .venv/bin/python -B scripts/audit_macroreact_folds.py.
No inference, screening, or relaxation is performed.
"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pymatgen.core import Structure

import _runtime as _runtime
from arch_v2.assets import RULES, read
from arch_v2.stage_a.physical_gates import AnonymousFrameworkTracker
from macroreact_folds import BASE, NAMES, ROOT, SEEDS, SIZES, split_check
from structure_utils import make_matcher, structure_digest


# ===========================================================
#                 Configuration and Constants
# ===========================================================
POS = {"TI_or_TCI", "TSM"}


# ===========================================================
#                Fold Records and Worker Audits
# ===========================================================
def lines(path):
    """逐行读取记录。"""
    return [json.loads(line) for line in path.read_text().splitlines()]


UNRESOLVED = {
    "interrupted_formal",
    "resource_quarantined",
    "official_timeout",
    "unresolved_science",
}


def unresolved(row):
    """查找未解决的任务。"""
    status = row.get("status")
    if status == "resource_quarantined" and row.get("official_path"):
        outcome = read(row["official_path"])
        if (
            outcome.get("status") == status
            and outcome.get("reason") == "collapse"
            and outcome.get("official_timeout") is False
        ):
            return False
    return status in UNRESOLVED or row.get("admission") in UNRESOLVED


def check_workers(folder, formal, phase):
    """核对工作进程记录。"""
    (events,) = (folder / "physics_pool").glob("*/events.jsonl")
    log = lines(events)
    assert Counter(r["event"] for r in log) == {"started": 7, "closed": 7}
    workers = []
    for slot in range(7):
        a, b = [r for r in log if r["slot"] == slot]
        ready = read(events.parent / f"worker_{slot+1:04d}/ready.json")
        assert (
            a["event"] == "started" and b["event"] == "closed" and a["time"] < b["time"]
        )
        assert a["pid"] == b["pid"] == ready["pid"] and ready["cpu_threads"] == 1
        assert (
            ready["reference_rows"] == 5000
            and ready["phase_sha256"] == phase["restricted_sha256"]
        )
        workers.append(
            dict(pid=b["pid"], code=b["returncode"], tasks=b["formal_tasks"])
        )
    assert (
        len({r["pid"] for r in workers}) == 7
        and sum(r["tasks"] for r in workers) == formal
    )
    return workers


def audit_fold(fold, rev):
    """审核单折实验结果。"""
    name = fold["name"]
    folder = BASE / name
    c = read(folder / "contract.json")
    assert c["fold"] == fold and c["seed"] == fold["seed"] and c["shuffle_strata"]
    assert c["profile"] == "1000" and not c["use_ranking"]
    assert not any(c["online_budget"].values())
    return audit_records(
        name,
        folder,
        rev,
        read(BASE / f"{name}_wall.json"),
        BASE / f"{name}.log",
        set(fold["root_ids"]),
        fold["clusters"],
        fold_pool=True,
    )


def audit_records(
    name, folder, rev, wall, log_path, roots, clusters, *, fold_pool=False
):
    """Shared receipt, terminal, usage, worker and quota checks for offline searches."""
    term = folder / "terminal_batch"
    c = read(folder / "contract.json")
    r = read(folder / "result.json")
    s = read(folder / "summary.json")
    assert (
        rev == c["revision"] == s["revision"] == wall["revision"]
        and wall["returncode"] == 0
    )
    assert c["arm"] == s["arm"] == "default"
    assert (
        c["workers"] == 7
        and c["index"]["hit"]
        and not c.get("use_ranking")
        and "ranking" not in c
    )
    assert (
        not c["live"]
        and c["requests"] == 0
        and not any(c.get("online_budget", {}).values())
    )
    limits = c["limits"]
    assert limits["target_exports"] == 1000 and limits["formal_limit"] == 2000
    assert (limits["generation_seconds"], limits["wall_seconds"]) == (5400, 7200)
    assert (
        s["edit_checks"] <= c["edit_limit"] == 240000
        and s["static"] <= c["static_limit"] == 60000
    )
    assert s["usage"] == read(folder / "api_usage.json") and not any(
        s["usage"].values()
    )
    assert [row["id"] for row in read(folder / "seeds.json")] == sorted(roots)
    pool = read(folder / "initial_pool.json")
    assert (
        pool.get("roots", pool.get("editable")) == len(roots)
        and pool["frameworks"] == clusters
    )
    ledger = read(folder / "resource_ledger.json")
    attempts = lines(folder / "candidates.jsonl")
    finals = read(folder / "finals.json")
    f, n = s["F"], s["N"]
    assert (
        f
        == len(attempts)
        == ledger["formal"]
        == ledger["raw"]
        == r["formal"]
        == r["raw"]
        <= 2000
    )
    assert (
        n
        == len(finals)
        == ledger["healthy"]
        == r["total_structures"]
        == len(read(folder / "input.json"))
    )
    assert r["settled"] and r["completed"] == s["completed"] == (n == 1000)
    assert r["stop_reason"] == s["stop"] and (s["stop"] == "healthy_target") == (
        n == 1000
    )
    assert ledger["automatic_arm_retries"] == 0
    assert {x["root_id"] for x in attempts} <= roots and len(
        {x["candidate_id"] for x in attempts}
    ) == f
    assert {x["candidate_id"] for x in attempts if x["admission"] == "accepted"} == {
        x["id"] for x in finals
    }
    for record in (r, ledger):
        assert not any(
            record[k] for k in ("calls", "tokens", "token_upper", "unknown_usage")
        )
    for row, receipt in zip(attempts, ledger["candidates"], strict=True):
        assert (
            row["formal"]
            and row["admission"]
            and all(row.get(k) == v for k, v in receipt.items())
        )
        for field in ("MP_Ed_eV", "live_joint_Ed_eV", "static_energy_per_atom"):
            assert math.isfinite(row["prescreen"][field])
        work = Path(row["raw_path"]).resolve().parent
        assert work.is_relative_to(folder)
        assert (
            read(work / "formal_started.json")["edited_sha256"] == row["edited_sha256"]
        )
        assert read(work / "process.json")["candidate_id"] == row["candidate_id"]
    waves = [read(p) for p in sorted(folder.glob("wave_*.json"))]
    assert 1 <= len(waves) <= c["wave_limit"] == 50
    assert all(
        w["wave"] == index
        and (not fold_pool or w["choice"]["pool_id"] == pool["pool_id"])
        and 0 <= w["counts"]["N"] <= w["counts"]["F"] <= c["wave_formal"] == 40
        and not any(w["usage"].values())
        for index, w in enumerate(waves, 1)
    )
    assert all(sum(w["counts"][k] for w in waves) == s[k] for k in ("F", "N"))
    assert sum(w["dossier"]["raw"] for w in waves) == s["edit_checks"]
    assert sum(w["dossier"]["static"] for w in waves) == s["static"]
    assert (
        sum(
            read(p)["stats"]["new_static_inputs"]
            for p in folder.glob("batch_*/menu_prescreen.json")
        )
        == s["static"]
    )

    phase = read(term / "phase_verification.json")
    assert (
        phase["full_entries"] == 154718 and phase["count"] == r["full_hull_count"] == n
    )
    assert (
        phase["max_abs_difference_eV_per_atom"]
        == r["full_hull_max_abs_eV_per_atom"]
        < 1e-6
    )
    water = read(folder / "waterfree_summary.json")
    gate = read(folder / "terminal_framework_gate.json")
    assert gate == water["terminal_gate"] and gate["n"] == r["dual_cell_count"] == n
    assert (
        r["release_eligible"] == gate["release_eligible"] == water["release_eligible"]
    )
    comp = read(term / "comparison.json")
    xb = read(term / "xbert/cost.json")
    assert (
        comp["relaxation_inputs"]
        == comp["static_checks"]
        == xb["inputs"]
        == comp["official"]["read"]
        == n
    )
    assert xb["returncode"] == 0
    metrics = read(term / "target_metrics.json")
    invest = read(term / "investment_report.json")
    assert (
        r["unknown"]
        == metrics["totals"]["unknown"]
        == invest["unknown"]
        == comp["official"]["unknown"]
        == xb["unknown"]
    )
    rows = read(folder / "waterfree_candidate_audit.json")
    dual = read(term / "dual_cells.json")
    hull = read(folder / "dynamic_hull_entries.json")["entries"]
    exports = read(folder / "healthy_exports.json")
    items = []
    for x, e, a, i, d, h, b, p in zip(
        finals,
        metrics["entries"],
        rows,
        invest["rows"],
        dual,
        hull,
        exports,
        phase["entries"],
        strict=True,
    ):
        assert (
            x["id"]
            == e["candidate_id"]
            == a["id"]
            == i["id"]
            == d["id"]
            == h["id"]
            == b["id"]
            == p["id"]
        )
        assert x["root"] == e["root_id"] == a["root"] == h["root"] == b["root"] in roots
        path = Path(e["final"]["json"]).resolve()
        assert path.is_relative_to(folder)
        raw = read(path)
        assert (
            structure_digest(raw)
            == e["final"]["sha256"]
            == a["final_sha256"]
            == d["final_sha256"]
            == i["final_sha256"]
            == b["final_sha256"]
            == h["final_sha256"]
        )
        cell = Structure.from_dict(raw)
        assert cell.composition.reduced_formula == x["formula"] == a["formula"]
        assert (
            x["SUN"] == a["ordinary"] == e["official_hit"]
            and x["T"] == a["strict"] == i["strict"] == e["target_hit"]
        )
        assert x["dual"] == [
            d[v]["predicted_class"] for v in ("primitive", "conventional")
        ]
        assert set(x["dual"]) | {e["topology"]["predicted_class"]} <= POS | {"trivial"}
        assert (
            e["official_hull_eV_per_atom"] == i["Ed"] == p["official"]
            and i["Fmax"] == e["science"]["atomic_fmax_eV_per_A"]
        )
        high = (
            x["T"]
            and i["Ed"] <= -0.025
            and i["Fmax"] <= 0.05
            and set(x["dual"]) <= POS
            and 1 - d["conventional"]["probabilities"]["trivial"] >= 0.8
        )
        assert high == a["invest"] == i["invest"]
        assert (x["grade"] == "consistent") == (high and len(set(x["dual"])) == 1)
        assert x["framework"] == a["framework"]
        items.append((name, x["id"], cell, x["T"]))
    assert (
        sum(x["SUN"] for x in finals)
        == s["SUN"]
        == r["Y_S"]
        == comp["official"]["hits"]
    )
    assert sum(x["T"] for x in finals) == s["T"] == r["Y_T"] == invest["Y_T"]
    assert sum(x["invest"] for x in rows) == r["Y_T_invest"] == invest["Y_T_invest"]
    dist = Counter(x["framework"] for x in finals)
    assert (
        len(dist)
        == s["clusters"]
        == gate["clusters"]
        == water["frameworks"]["frozen"]["clusters"]
    )
    assert max(dist.values()) == gate["max_exports"] == s["maximum"] <= gate["cap"] == 5
    assert (
        not gate["odd_ids"]
        and not gate["exploded_ids"]
        and gate["terminal_within_online_cap"]
    )
    assert not r["unknown"] and not water["unresolved_final_moments"]
    assert not any(unresolved(row) for row in attempts)
    assert len({x["framework"] for x in finals if x["T"]}) == s["T_clusters"]
    stages = s["stages"]
    timing = dict(
        prep=s["prep_s"],
        generation=s["generation_s"],
        menu=stages["menu_prescreen_wall_s"],
        parallel=stages["parallel_relax_v5_wall_s"],
        terminal=s["terminal_s"],
        grading=s["audit_s"],
    )
    timing["overhead"] = wall["wall_s"] - sum(
        timing[k] for k in ("prep", "generation", "terminal", "grading")
    )
    timing["generation_other"] = (
        timing["generation"] - timing["menu"] - timing["parallel"]
    )
    effective_s = (folder / "waterfree_summary.json").stat().st_mtime - c["started"]
    workers = check_workers(folder, f, phase)
    log = log_path.read_text(errors="replace")
    assert math.isfinite(water["LP_max_error"]) and water["LP_max_error"] <= 0.002
    return (
        dict(
            name=name,
            seed=c["seed"],
            roots=len(roots),
            root_clusters=clusters,
            attempted_roots=len({a["root_id"] for a in attempts}),
            exported_roots=len({a["root"] for a in finals}),
            F=f,
            N=n,
            S=s["SUN"],
            T=s["T"],
            S_pct=100 * s["SUN"] / n,
            T_pct=100 * s["T"] / n,
            I=r["Y_T_invest"],
            I_same=sum(x["grade"] == "consistent" for x in finals),
            dual_same=water["dual_view"]["agree"],
            clusters=s["clusters"],
            T_clusters=s["T_clusters"],
            maximum=s["maximum"],
            filled_clusters=sum(v == 5 for v in dist.values()),
            stop=s["stop"],
            completed=s["completed"],
            release_eligible=r["release_eligible"],
            waves=len(waves),
            edits=s["edit_checks"],
            static=s["static"],
            usage=s["usage"],
            timing_s=timing,
            effective_min=effective_s / 60,
            wall_min=wall["wall_s"] / 60,
            wall=wall,
            unresolved=sum(unresolved(x) for x in attempts),
            dispositions=ledger["dispositions"],
            unknown=r["unknown"],
            moments_unknown=water["unresolved_final_moments"],
            odd=gate["odd_ids"],
            expanded=gate["exploded_ids"],
            over_cap=sum(count > 5 for count in dist.values()),
            phase_error=phase["max_abs_difference_eV_per_atom"],
            lp_error=water["LP_max_error"],
            lp_fallbacks=sum(
                bool(a["prescreen"]["dynamic_lp_fallback"]) for a in attempts
            ),
            matmul_notices=log.count("encountered in matmul"),
            spglib_notices=log.count("spglib:"),
            workers=workers,
        ),
        items,
    )


# ===========================================================
#                      Cross Fold Overlap
# ===========================================================
def overlap(items):
    """统计不同分组间的重合项。"""
    # Follow the terminal order within each fold. Never compare local framework IDs across folds.
    tracker = AnonymousFrameworkTracker()
    matcher = make_matcher(RULES["matcher"])
    formulas = defaultdict(list)
    matches = defaultdict(list)
    strict_matches = defaultdict(list)
    for idx, (_, _, cell, hit) in enumerate(items):
        formula = cell.composition.reduced_formula
        for other in formulas[formula]:
            old = items[other][2]
            if matcher.fit(cell, old):
                matches[idx].append(other)
                if hit and items[other][3] and cell.composition == old.composition:
                    strict_matches[idx].append(other)
        formulas[formula].append(idx)
        tracker.add(cell)

    def groups(indices, edges):
        """按实验条件对记录分组。"""
        # Keep the first eligible representative, just as in terminal award_targets.
        reps = {}
        for i in indices:
            key = next((j for j in edges.get(i, ()) if j in reps), i)
            reps.setdefault(key, set()).add(items[i][0])
        return reps

    def describe(names):
        """汇总当前分组的统计量。"""
        indices = [i for i, row in enumerate(items) if row[0] in names]
        t = [i for i in indices if items[i][3]]
        chem = defaultdict(set)
        for i in indices:
            name, _, cell, _ = items[i]
            chem[cell.composition.reduced_formula].add(name)
        structs = groups(indices, matches)
        strict = groups(t, matches)

        def counts(reps):
            """统计各实验组间共享的记录。"""
            shared = sum(len(v) == len(names) for v in reps.values())
            return dict(
                union=len(reps),
                shared=shared,
                in_at_least_two=sum(len(v) >= 2 for v in reps.values()),
                jaccard_pct=100 * shared / len(reps) if reps else None,
            )

        return dict(
            N=len(indices),
            T=len(t),
            formulas=counts(chem),
            structures=counts(structs),
            strict=counts(strict),
            strict_same_composition=counts(groups(t, strict_matches)),
            direct_cross_pairs=sum(
                items[i][0] != items[j][0] and items[j][0] in names
                for i in indices
                for j in matches.get(i, ())
            ),
        )

    names = sorted({row[0] for row in items})
    representatives = groups(range(len(items)), matches)
    unique_tracker = tracker
    if len(representatives) != len(items):
        unique_tracker = AnonymousFrameworkTracker()
        unique_tracker.structures = tracker.structures
        for index in representatives:
            unique_tracker.add(items[index][2])
    return dict(
        matcher=RULES["matcher"],
        frameworks=len(tracker.counts),
        frameworks_after_dedup=len(unique_tracker.counts),
        all=describe(names),
        pairs={f"{a}/{b}": describe([a, b]) for a, b in combinations(names, 2)},
        single={name: describe([name]) for name in names},
        matched_ids=[
            [items[j][:2], items[i][:2]]
            for i, others in matches.items()
            for j in others
        ],
    )


def describe(values):
    """汇总当前分组的统计量。"""
    return dict(
        mean=statistics.mean(values),
        sd=statistics.stdev(values),
        low=min(values),
        high=max(values),
    )


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def published_folds():
    """Recompute the published fold statistics without claiming a receipt audit."""
    source = (ROOT / "SEARCH.md").read_text(encoding="utf-8")
    folds = []
    for line in source.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) == 7 and cells[0] in {str(seed) for seed in SEEDS}:
            seed, roots, n, s, t, i, clusters = map(int, cells)
            if not (0 < i <= t <= s <= n <= 1000 and 0 < clusters <= n):
                raise ValueError(f"Inconsistent published counts for seed {seed}")
            folds.append(dict(seed=seed, roots=roots, N=n, S=s, T=t, I=i, clusters=clusters))
    if [(r["seed"], r["roots"]) for r in folds] != list(zip(SEEDS, SIZES, strict=True)):
        raise ValueError("Missing or inconsistent fold sizes in SEARCH.md")
    held = read(ROOT / "runtime/data/stage_a/settlement_holdout_lineages.json")
    if len({r["id"] for r in held}) != 813:
        raise ValueError("Unexpected holdout count")
    stats = {}
    for name in ("N", "S", "T"):
        values = [r["N"] if name == "N" else 100 * r[name] / r["N"] for r in folds]
        unit = ".1f" if name == "N" else ".2f"
        suffix = "" if name == "N" else "%"
        summary = " ± ".join(
            format(fn(values), unit) + suffix for fn in (statistics.mean, statistics.stdev)
        )
        if summary not in source:
            raise ValueError(f"Published {name} summary differs from the fold table")
        stats[name] = summary
    return dict(scope="published_fold_counts", receipts_checked=False, folds=folds, stats=stats)


def main():
    """解析命令行选项并启动对应任务。"""
    if not __debug__ or ROOT != Path.cwd():
        raise RuntimeError("Run from the repository root with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", action="store_true", help="Require complete run records.")
    args = parser.parse_args()
    if not args.records and not BASE.exists():
        print(json.dumps(published_folds(), ensure_ascii=False))
        return
    if not (BASE / "splits.json").is_file():
        parser.error("Missing splits.json. Freeze and run all three folds first.")
    doc = read(BASE / "splits.json")
    isolation = split_check(doc)
    data, items = [], []
    for name in NAMES:
        fold = doc["folds"][name]
        record, rows = audit_fold(fold, doc["revision"])
        data.append(record)
        items.extend(rows)
        print(record["name"], "checked", record["N"], file=sys.stderr, flush=True)
    assert len({x["wall"]["pid"] for x in data}) == 3
    for a, b in zip(data, data[1:]):
        assert a["wall"]["started"] + a["wall"]["wall_s"] <= b["wall"]["started"] + 0.01
    stats = {
        key: describe([x[key] for x in data])
        for key in (
            "roots",
            "root_clusters",
            "F",
            "N",
            "S",
            "S_pct",
            "T",
            "T_pct",
            "I",
            "I_same",
            "dual_same",
            "clusters",
            "T_clusters",
            "maximum",
            "filled_clusters",
            "effective_min",
            "wall_min",
            "edits",
            "static",
        )
    }
    times = {
        key: describe([x["timing_s"][key] for x in data]) for key in data[0]["timing_s"]
    }
    print(
        json.dumps(
            dict(
                scope="run_records",
                receipts_checked=True,
                revision=doc["revision"],
                isolation=isolation,
                folds=data,
                stats=stats,
                timing_s=times,
                overlap=overlap(items),
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
