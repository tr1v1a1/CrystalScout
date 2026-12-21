"""Check six published dispatch series or audit saved runs with --records.

For saved runs use the same --reference as the launcher. The report includes
cumulative curves indexed from zero on both export and dispatch axes.
"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pymatgen.core import Structure

import _runtime as _runtime
from arch_v2.macroreact import paths
from arch_v2.macroreact.campaign import ABLATIONS, open_library
from arch_v2.physics.edit_geometry import dataset
from arch_v2.stage_a.common import DATA
from arch_v2.stage_a.funnel import lp_distance
from arch_v2.stage_a.physical_gates import (
    DynamicJointHull,
    composition_key,
    reject_sibling,
)
from audit_macroreact_folds import audit_records, lines
from macroreact_ablation import BASE, EXTRA, ROOT, first_wave, read, verified_probes
from structure_utils import fingerprint


# ===========================================================
#               Cumulative Metrics and Retention
# ===========================================================
def cumulative(attempts, rows):
    """按派工顺序计算累计指标。"""
    # Attach the final batch award to its actual dispatch, including failures.
    by_id = {x["id"]: x for x in rows}
    formal, exports = [[0, 0, 0]], [[0, 0, 0]]
    ordered = []
    for i, r in enumerate(attempts, 1):
        cid = r["candidate_id"]
        assert cid == f"D{i:06d}"
        row = by_id.get(cid)
        assert (row is not None) == (r["admission"] == "accepted")
        if row:
            ordered.append(cid)
            exports.append(
                [
                    v + int(row[k])
                    for v, k in zip(
                        exports[-1], ("ordinary", "strict", "invest"), strict=True
                    )
                ]
            )
        formal.append(exports[-1])
    assert ordered == list(by_id) and len(ordered) == len(rows)
    return dict(formal=formal, exports=exports)


def symmetry(cell):
    """汇总晶体的空间群及相关对称性特征。"""
    group = dataset(cell, 0.01)
    if group is None:
        raise ValueError("Unresolved 0.01 angstrom space group")
    return group


def retention(folder, attempts, items, awards):
    """统计保留的候选比例。"""
    # The direct parent of a later edit is the admitted generation input.
    # Its independently re-relaxed terminal version was never used for editing.
    parents = {r["id"]: r["structure"] for r in read(folder / "seeds.json")}
    finals = {cid: cell for _, cid, cell, _ in items}
    counts = defaultdict(Counter)
    split = {"one": Counter(), "multiple": Counter()}
    for row in attempts:
        if row["admission"] != "accepted":
            continue
        p = parents[row["parent_id"]]
        if isinstance(p, str):
            p = read(Path(p))
        parent = Structure.from_dict(p)
        assert fingerprint(parent) == row["parent_hash"]
        cid = row["candidate_id"]
        parents[cid] = row["input_path"]
        group = symmetry(parent)
        same = group.number == symmetry(finals[cid]).number
        op = row["action"]["operation"]
        assert op in ("single_site", "wyckoff_orbit", "co_substitution")
        for k in ("all", op):
            counts[k].update(n=1, same=int(same))
        if op == "single_site":
            (edit,) = row["action"]["edits"]
            (site,) = edit["sites"]
            labels = group.equivalent_atoms
            assert 0 <= site < len(labels) == len(parent)
            multiplicity = int((labels == labels[site]).sum())
            hit = awards[cid]
            strict = hit["strict"]
            split["one" if multiplicity == 1 else "multiple"].update(
                n=1,
                same=int(same),
                T=int(strict),
                I=int(hit["invest"]),
                TSM=int(strict and hit["saved_class"] == "TSM"),
                TI_or_TCI=int(strict and hit["saved_class"] == "TI_or_TCI"),
            )
    assert counts["all"]["n"] == len(items)
    for key in ("n", "same"):
        assert (
            sum(x[key] for x in split.values())
            == counts.get("single_site", Counter())[key]
        )
    for x in split.values():
        assert x["T"] == x["TSM"] + x["TI_or_TCI"]
    return {
        k: dict(n=x["n"], same=x["same"], pct=100 * x["same"] / x["n"])
        for k, x in counts.items()
    }, split


def static_statuses(folder):
    """汇总静态筛选状态。"""
    # Cached scores retain the original class even when topology is disabled.
    scores = {}
    for path in sorted(folder.glob("batch_*/menu_prescreen.json")):
        for key, row in read(path)["scores"].items():
            assert scores.setdefault(key, row["status"]) == row["status"]
    return Counter(scores.values())


def qualifies(r):
    """判断结果是否符合统计条件。"""
    assert r["max_site_muB"] is not None and r["low_moment"] == (
        r["max_site_muB"] < 0.10
    )
    return (
        r["strict"]
        and r["low_moment"]
        and r["physical_tier"] != "filling_inconsistent_TI"
    )


def pressure(rows, items, water, union):
    """汇总各阶段的筛选压力。"""
    shift = read(DATA / "pressure_calibration.json")["dev_eV_atom"]
    keys = [composition_key(x[2]) for x in items]
    joint, shifted = DynamicJointHull(), DynamicJointHull()
    for k, r in zip(keys, rows, strict=True):
        e = r["energy_per_atom"]
        joint.add(k, e)
        shifted.add(k, e + shift)
        union.add(k, e)
    stages = [set() for _ in range(4)]
    for k, r in zip(keys, rows, strict=True):
        e = r["energy_per_atom"]
        base = lp_distance(joint, k, e)
        corrected = lp_distance(shifted, k, e + shift)
        assert min(base, corrected) >= -1e-7
        assert abs(base - r["self_hull_eV_atom"]) < 1e-7
        assert abs(corrected - r["development_above_hull_eV_atom"]) < 1e-7
        if not qualifies(r) or base > 1e-7:
            continue
        stages[0].add(r["formula"])
        if corrected > 1e-7:
            continue
        stages[1].add(r["formula"])
        syms = tuple(s for s, _ in k)
        refs = sum(
            len(joint.mp.get(m, {}))
            for n in range(2, len(k) + 1)
            for m in combinations(syms, n)
        )
        assert refs == r["mp_compound_compositions"]
        if refs <= 2:
            continue
        stages[2].add(r["formula"])
        core = any(
            pair <= set(syms) for pair in ({"Zr", "Hf"}, {"Pd", "Pt"}, {"Rh", "Ir"})
        )
        assert core == r["core_pair"]
        if not core:
            stages[3].add(r["formula"])
    result = list(map(len, stages))
    saved = water["pressures"]
    assert result == [saved["unshifted"]["joint_low"]["formulas"]] + [
        saved["development"][k]["formulas"]
        for k in ("joint_low", "dense", "no_core_pair")
    ]
    return result, list(zip(keys, rows, strict=True))


# ===========================================================
#                 Experiment Arm Verification
# ===========================================================
def verify_arm(arm, folder, roots, union, *, reused=False):
    """核验单个实验组的运行记录。"""
    c = read(folder / "contract.json")
    assert c["seed"] == 7 and c["rotate"] == 2001 and "fold" not in c
    if reused:
        assert arm == "full"
        wall = read(folder.parent / "wall.json")
        log = folder.parent / "run.log"
    else:
        assert c["profile"] == "1000" and c["ablation"] == arm and not c["probe"]
        assert c["physics"] == ("off" if arm == "legacy_physics" else "all")
        assert not any(c["online_budget"].values())
        wall = read(folder / "wall.json")
        guard = folder.with_suffix(".offline")
        assert not wall["attempts"] and not (guard / "attempts").exists()
        log = folder.with_suffix(".log")
    assert first_wave(folder) == first_wave(BASE / "probe" / arm)
    stats, items = audit_records(arm, folder, c["revision"], wall, log, roots, 596)
    assert all(w["code"] == 0 for w in stats["workers"])
    # A settled arm with exhausted supply can legitimately finish below 1,000.
    assert stats["release_eligible"] == stats["completed"] == (stats["N"] == 1000)
    assert stats["unknown"] == stats["unresolved"] == 0
    if not reused:
        for who in [wall, *stats["workers"]]:
            assert (guard / str(who["pid"])).is_file()
    attempts = lines(folder / "candidates.jsonl")
    rows = read(folder / "waterfree_candidate_audit.json")
    water = read(folder / "waterfree_summary.json")
    result = read(folder / "result.json")
    static = Counter()
    ops = Counter()
    trivial_hits = Counter()
    awards = {r["id"]: r for r in rows}
    no_gate = arm in ("no_topo_gate", EXTRA)
    for row in attempts:
        pre = row["prescreen"]
        label = pre["xbert_class"]
        assert pre["status"] == "ready_for_relaxation"
        assert pre["max_site_muB"] < 0.10 and pre["MP_Ed_eV"] <= 0.2
        assert not reject_sibling(pre["MP_Ed_eV"], pre["live_joint_Ed_eV"])
        assert label in ("TI_or_TCI", "TSM", "trivial")
        assert label != "TI_or_TCI" or not pre["odd_primitive"]
        if label == "trivial":
            assert no_gate and pre["original_status"] == "reject_trivial"
            hit = awards.get(row["candidate_id"])
            if hit:
                trivial_hits.update(
                    N=1,
                    S=int(hit["ordinary"]),
                    T=int(hit["strict"]),
                    I=int(hit["invest"]),
                )
        if arm == "legacy_physics":
            assert row["prescale"] == 1 and not row["relaxation"].get("relax_cell")
        static[label] += 1
        ops[row["action"]["operation"]] += 1
    assert no_gate == bool(static["trivial"])
    retained, split = retention(folder, attempts, items, awards)
    if arm in ("single_only", EXTRA):
        assert set(ops) == {"single_site"}
        for key in ("T", "I"):
            assert sum(x[key] for x in split.values()) == stats[key]
    statuses = static_statuses(folder)
    assert sum(statuses.values()) == stats["static"]
    counts = Counter(x["saved_class"] for x in rows if x["strict"])
    assert stats["T"] == counts["TSM"] + counts["TI_or_TCI"]
    assert all(counts[k] == result[k] for k in ("TSM", "TI_or_TCI"))
    curves = cumulative(attempts, rows)
    assert curves["formal"][-1] == [stats[k] for k in ("S", "T", "I")]
    stages, pairs = pressure(rows, items, water, union)
    stats.update(
        TSM=counts["TSM"],
        TI_or_TCI=counts["TI_or_TCI"],
        S_per_F_pct=100 * stats["S"] / stats["F"],
        T_per_F_pct=100 * stats["T"] / stats["F"],
        static_classes=static,
        trivial_outcomes=trivial_hits,
        operators=ops,
        retention=retained,
        single_site_orbits=split,
        static_statuses=statuses,
        pressure=stages,
        curves=curves,
        reused=reused,
    )
    return stats, pairs


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def published_controls():
    """Check all saved dispatch strings and the detailed full-library control."""
    text = (ROOT / "data/stage_v2.js").read_text(encoding="utf-8")

    def array(key):
        """Read one JSON array without executing JavaScript."""
        return json.JSONDecoder().raw_decode(text.split("    " + key + ": ", 1)[1])[0]

    fields = array("fields")
    rows = [dict(zip(fields, row, strict=True)) for row in array("rows")]
    totals = {}
    for name, dispatch in zip(ABLATIONS, array("dispatch"), strict=True):
        flags = Counter(dispatch)
        if len(dispatch) - flags["-"] != 1000 or flags.keys() - set("-NSTI"):
            raise ValueError(f"Invalid dispatch flags for {name}")
        totals[name] = dict(
            F=len(dispatch), N=len(dispatch) - flags["-"],
            S=flags["S"] + flags["T"] + flags["I"], T=flags["T"] + flags["I"], I=flags["I"],
        )
        if name == "full":
            exports = [(f"D{i:06d}", flag) for i, flag in enumerate(dispatch, 1) if flag != "-"]
            for (cid, flag), row in zip(exports, rows, strict=True):
                expected = (cid, flag in "STI", flag in "TI", flag == "I")
                if (row["id"], row["ordinary"], row["strict"], row["invest"]) != expected:
                    raise ValueError(f"Dispatch and saved outcome differ for {cid}")
    if len(rows) != 1000 or len({r["framework"] for r in rows}) != 361:
        raise ValueError("Incomplete full-library control")
    return dict(scope="published_dispatch_counts", receipts_checked=False, arms=totals)


def main():
    """解析命令行选项并启动对应任务。"""
    if not __debug__ or ROOT != Path.cwd():
        raise RuntimeError("Run in the repository root with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", action="store_true", help="Require complete run records.")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not args.records and args.reference is None and not BASE.exists():
        print(json.dumps(published_controls()))
        return
    if not (BASE / "preflight.json").is_file():
        parser.error("Missing preflight.json. Prepare, probe and run the controls first.")
    probe = verified_probes(ABLATIONS, args.reference)
    # The control launcher prepares its own indexes, separate from production.
    paths.CACHE_DIR = BASE / "cache" / "all"
    lib = open_library()
    roots = set(lib.editable())
    held = {r["id"] for r in read(DATA / "settlement_holdout_lineages.json")}
    assert len(roots) == 1879 and len(held) == 813 and not roots & held
    assert len({lib.clusters[k] for k in roots}) == 596
    union = DynamicJointHull()
    arms, records = {}, {}
    intervals = []
    for arm in ABLATIONS:
        reuse = arm == "full" and probe["reuse"]
        folder = args.reference.resolve() if reuse else BASE / arm
        stats, records[arm] = verify_arm(arm, folder, roots, union, reused=reuse)
        if not reuse:
            wall = stats["wall"]
            intervals.append((wall["started"], wall["started"] + wall["wall_s"]))
        arms[arm] = stats
        print(
            arm,
            {k: stats[k] for k in ("F", "N", "S", "T", "I", "pressure", "clusters")},
            file=sys.stderr,
            flush=True,
        )
    # The extra arm may have been appended after the original controls.
    intervals.sort()
    assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
    shared = set()
    for arm, pairs in records.items():
        retained = {
            r["formula"]
            for k, r in pairs
            if qualifies(r) and lp_distance(union, k, r["energy_per_atom"]) <= 1e-7
        }
        arms[arm]["union_joint_low"] = len(retained)
        assert len(retained) <= arms[arm]["pressure"][0]
        shared.update(retained)
    print(
        json.dumps(
            dict(
                arms=arms,
                union_joint_low=len(shared),
                preflight=probe,
                curve_fields=["S", "T", "I"],
                holdout_overlap=0,
                seed=7,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
