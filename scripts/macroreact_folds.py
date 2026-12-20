"""Run from the repository root with .venv/bin/python -B scripts/macroreact_folds.py freeze,
then use run to launch the three offline campaigns once, in order.
"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/macroreact_1000_3fold"
SPLIT = BASE / "splits.json"
SEEDS = (101, 202, 303)
NAMES = tuple(f"fold_{i}" for i in range(3))
SIZES = (627, 626, 626)
sys.path.insert(0, str(ROOT / "runtime/src"))


# ===========================================================
#                   Experiment Configuration
# ===========================================================
def check(ok, message):
    """核验实验配置和结果。"""
    if not ok:
        raise ValueError(message)


def revision():
    """获取当前版本标识。"""
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def write_new(path, doc):
    """写入新文件并避免覆盖已有文件。"""
    with path.open("x") as stream:
        json.dump(doc, stream, indent=2, allow_nan=False)
        stream.write("\n")


def environment(seed):
    """为当前分折构造独立的执行环境。"""
    env = dict(os.environ)
    for key in (
        "MODEL",
        "REASONING_EFFORT",
        "API_KEY",
        "API_BASE_URL",
        "TOPOMAT_AGENT",
        "C4_PYTHON",
        "CRYSTAL_API_KEY",
        "EXTERNAL_LLM_API_KEY",
    ):
        env.pop(key, None)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env.update(
        PYTHONHASHSEED=str(seed),
        PYTHONPATH=str(ROOT / "runtime/src"),
        PYTHONDONTWRITEBYTECODE="1",
        DEVICE="cpu",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(BASE / f"mpl_{seed}"),
        TOPOMAT_ORAL_A="all",
    )
    return env


def partition(ids, families, strata):
    """Choose random members under exact floor/ceil balance constraints, without outcome data."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    rng = np.random.default_rng(SEEDS)
    counts = Counter(families.values())
    groups = defaultdict(list)
    for i, k in enumerate(ids):
        groups["family", families[k]].append(i)
        groups["joint", strata[k]].append(i)
        for j, value in enumerate(strata[k]):
            if value:
                groups["margin", j].append(i)
        if counts[families[k]] < 3:
            groups["small"].append(i)
    groups["size"] = list(range(len(ids)))
    rows, cols = [], []
    small_row = list(groups).index("small")
    for row, indices in enumerate(groups.values()):
        rows.extend([row] * len(indices))
        cols.extend(indices)
    a = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(groups), len(ids)))
    remaining = np.ones(len(ids))
    parts = []
    for i, size in enumerate(SIZES[:2]):
        share = (a @ remaining) / (3 - i)
        lo, hi = np.floor(share), np.ceil(share)
        lo[-1] = hi[-1] = size
        # Large families appear in all folds. A singleton or doubleton contributes
        # one distinct family per selected member, hence the separate small-family row.
        lo[small_row] = hi[small_row] = 315 - sum(n >= 3 for n in counts.values())
        res = milp(
            rng.random(len(ids)),
            integrality=1,
            bounds=Bounds(0, remaining),
            constraints=LinearConstraint(a, lo, hi),
        )
        check(res.success, res.message)
        chosen = np.rint(res.x)
        parts.append({k for k, take in zip(ids, chosen) if take})
        remaining -= chosen
    parts.append({k for k, take in zip(ids, remaining) if take})
    for indices in groups.values():
        sizes = [sum(ids[j] in part for j in indices) for part in parts]
        check(max(sizes) - min(sizes) <= 1, "Unbalanced stratum")
    return parts


def inputs():
    """收集实验输入。"""
    from arch_v2.assets import read
    from arch_v2.macroreact.campaign import open_library
    from arch_v2.stage_a.common import DATA
    from arch_v2.stage_a.physical_gates import FRAMEWORK_CAP

    lib = open_library()
    ids = lib.select({})[0]
    families = {k: lib.clusters[k] for k in ids}
    held = {x["id"] for x in read(DATA / "settlement_holdout_lineages.json")}
    check(
        len(ids) == len(set(ids)) == 1879 and len(set(families.values())) == 596,
        "Development library changed",
    )
    check(len(held) == 813 and not held.intersection(ids), "Holdout overlap")
    check(
        FRAMEWORK_CAP == 5 and lib.index_info["hit"] and not lib.ranking,
        "Unexpected inputs",
    )
    strata = {
        k: (lib.gaps[k] >= 0.5, k in lib.rep7, lib.rows[k]["volume_per_atom"] > 30)
        for k in ids
    }
    return ids, families, strata, held


# ===========================================================
#                           Manifest
# ===========================================================
def manifest(rev, ids, families, strata, held, parts):
    """构造运行清单。"""
    from arch_v2.stage_a.physical_gates import FRAMEWORK_CAP

    check(
        len(parts) == 3 and len(held) == 813 and not held.intersection(ids),
        "Bad split or holdout overlap",
    )
    check(
        len(ids) == len(set(ids)) == 1879 and len(set(families.values())) == 596,
        "Development coverage changed",
    )
    overlaps = {
        f"{i}-{j}": len(parts[i] & parts[j]) for i in range(3) for j in range(i + 1, 3)
    }
    check(
        not any(overlaps.values()) and set.union(*parts) == set(ids),
        "Partition mismatch",
    )
    doc = dict(
        revision=rev,
        split_rng=list(SEEDS),
        framework_cap=FRAMEWORK_CAP,
        strata=["gap_ge_0.5", "old_400", "volume_gt_30"],
        holdout=len(held),
        pair_overlap=overlaps,
        union=len(set.union(*parts)),
        families=len(set(families.values())),
        folds={},
    )
    counts = []
    for name, seed, size, part in zip(NAMES, SEEDS, SIZES, parts, strict=True):
        clusters = len({families[k] for k in part})
        check(len(part) == size and clusters >= 280 and not part & held, "Bad fold")
        gap, old, large = (sum(strata[k][i] for k in part) for i in range(3))
        item = dict(
            name=name,
            seed=seed,
            roots=len(part),
            clusters=clusters,
            old=old,
            new=len(part) - old,
            large=large,
            gapped=gap,
            holdout_overlap=len(part & held),
            joint=Counter(
                "".join(str(int(x)) for x in strata[k]) for k in sorted(part)
            ),
        )
        check(old == 133 and large == 65, "Bad old or large stratum")
        counts.append(
            (Counter(families[k] for k in part), item["joint"], Counter(gapped=gap))
        )
        item.update(root_ids=sorted(part))
        doc["folds"][name] = item
    check(
        sum(item["clusters"] for item in doc["folds"].values()) == 944,
        "Lost family coverage",
    )
    for counters in zip(*counts):
        for key in set().union(*counters):
            sizes = [c[key] for c in counters]
            check(max(sizes) - min(sizes) <= 1, "Unbalanced stratum")
    return doc


def split_check(doc, inputs_data=None):
    """检查分折边界。"""
    ids, families, strata, held = inputs_data if inputs_data is not None else inputs()
    check(set(doc["folds"]) == set(NAMES), "Unexpected fold names")
    parts = [set(doc["folds"][k]["root_ids"]) for k in NAMES]
    expected = manifest(doc["revision"], ids, families, strata, held, parts)
    check(doc == expected, "Frozen fold metadata or membership changed")
    return dict(
        union=len(ids),
        holdout=len(held),
        pair_overlap=[len(a & b) for a, b in combinations(parts, 2)],
        holdout_overlap=[len(part & held) for part in parts],
    )


def freeze():
    """固定本次实验的输入。"""
    rev = revision()
    check(not BASE.exists(), "Experiment directory already exists")
    ids, families, strata, held = inputs()
    parts = partition(ids, families, strata)
    doc = manifest(rev, ids, families, strata, held, parts)
    BASE.mkdir(parents=True, exist_ok=False)
    write_new(SPLIT, doc)
    check(json.loads(SPLIT.read_text()) == doc, "Frozen split mismatch")
    SPLIT.chmod(0o444)
    print("Frozen", SPLIT, [len(p) for p in parts])


def run():
    """执行选定的任务。"""
    doc = json.loads(SPLIT.read_text())
    check(doc["revision"] == revision(), "Code changed after freezing")
    split_check(doc)
    for name in NAMES:
        for output in (name, f"{name}.log", f"{name}_wall.json"):
            check(not (BASE / output).exists(), "Existing run, refusing to repeat")
    for name, seed in zip(NAMES, SEEDS):
        check(doc["folds"][name]["seed"] == seed, "Unexpected seed")
        with (BASE / f"{name}.log").open("x") as log:
            print("Starting", name, time.ctime(), flush=True)
            env = environment(seed)
            start = time.time()
            tick = time.monotonic()
            child = subprocess.Popen(
                [sys.executable, "-B", __file__, name],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            status = child.wait()
            wall = dict(
                revision=doc["revision"],
                started=start,
                pid=child.pid,
                returncode=status,
                wall_s=time.monotonic() - tick,
            )
        write_new(BASE / f"{name}_wall.json", wall)
        print(name, wall, flush=True)
        check(status == 0, f"Inspect {name}.log before proceeding")


# ===========================================================
#                  Individual Fold Execution
# ===========================================================
def one(name):
    """执行单个分折任务。"""
    from arch_v2.macroreact.campaign import run_campaign

    doc = json.loads(SPLIT.read_text())
    fold = doc["folds"][name]
    check(doc["revision"] == revision(), "Code changed after freezing")
    check(os.environ.get("PYTHONHASHSEED") == str(fold["seed"]), "Use serial launcher")
    split_check(doc)
    run_campaign(BASE / name, "1000", fold=fold)


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    check(ROOT == Path.cwd(), "Run from repository root")
    if len(sys.argv) != 2:
        raise SystemExit("Use freeze or run")
    mode = sys.argv[1]
    if mode == "freeze":
        freeze()
    elif mode == "run":
        run()
    elif mode in NAMES:
        one(mode)
    else:
        raise SystemExit("Use freeze or run")
