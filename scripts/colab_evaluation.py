"""Partition evaluations without splitting groups compared by award_targets."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


# ===========================================================
#                    Evaluation Partitions
# ===========================================================
def partition(structures, limit):
    """将输入划分成独立批次。"""
    if not isinstance(structures, list) or not structures:
        raise ValueError("Evaluation input must be a nonempty array")
    # capture_result requires unchanged composition. Only equal compositions
    # are compared by award_targets. Keep all possible matches in input order.
    groups = defaultdict(list)
    for index, item in enumerate(structures):
        try:
            symbols = []
            for site in item["sites"]:
                (species,) = site["species"]
                symbol = species["element"]
                if species["occu"] != 1 or not re.fullmatch("[A-Z][a-z]?", symbol):
                    raise ValueError
                symbols.append(symbol)
            if not symbols:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            # Leave disordered or nonstandard records to the original evaluator.
            return [list(range(len(structures)))]
        groups[tuple(sorted(symbols))].append(index)
    batches = [[] for _ in range(min(limit, len(groups)))]
    for group in sorted(groups.values(), key=len, reverse=True):
        min(batches, key=len).extend(group)
    return [sorted(indices) for indices in batches]


def shard(job, inputs, structures, indices, number, scratch):
    """构建评估分片。"""
    session = f"{job['session']}-{number}"
    run = str(Path(job["run"]) / "shards" / session)
    path = scratch / f"{session}.json"
    path.write_text(json.dumps([structures[i] for i in indices], allow_nan=False))
    remote = Path("/content") / path.name
    files = inputs.copy()
    if job["args"][1] not in job["args"][2:]:  # A custom reference may be the same file.
        del files[Path(job["args"][1])]
    files[remote] = path
    child = dict(
        job,
        session=session,
        run=run,
        args=["--evaluate", str(remote), *job["args"][2:]],
        env={**job["env"], "OUTPUT_DIR": run},
    )
    return child, files


def merge(run, source, batches, children):
    """Publish one ordered evaluation only after every shard has settled."""
    structures = json.loads(source)
    entries = [None] * len(structures)
    grades = [None] * len(structures)
    reference = None
    costs = []
    totals = []
    scores = []
    for indices, job in zip(batches, children, strict=True):
        (folder,) = Path(job["run"]).glob("evaluation_*")
        raw = (folder / "inputs.json").read_bytes()
        report = json.loads((folder / "target_report.json").read_text())
        inv = json.loads((folder / "investment_report.json").read_text())
        if hashlib.sha256(raw).hexdigest() != report["input_sha256"] or json.loads(raw) != [
            structures[i] for i in indices
        ]:
            raise ValueError("Evaluation shard input mismatch")
        if reference is not None and reference != report["reference"]:
            raise ValueError("Evaluation references differ")
        reference = report["reference"]
        costs.append(report["xbert"])
        totals.append(report["full"])
        scores.append(report["official"])
        names = {f"eval_{n:06d}": f"eval_{i + 1:06d}" for n, i in enumerate(indices, 1)}
        for i, local, row, grade in zip(
            indices, names, report["entries"], inv["rows"], strict=True
        ):
            if (
                row["candidate_id"] != local
                or grade["id"] != local
                or entries[i] is not None
                or grade["strict"] != (row["target_hit"] is True)
            ):
                raise ValueError("Evaluation shard identity mismatch")
            duplicate = row["target_duplicate_of"]
            row.update(
                candidate_id=names[local],
                id=names[local],
                order=i,
                target_duplicate_of=names[duplicate] if duplicate else None,
            )
            entries[i] = row
            grades[i] = dict(grade, id=names[local])

    # Counts are additive because no composition is split. Never average rates.
    targets = [r["candidate_id"] for r in entries if r["target_hit"] is True]
    full = {
        key: sum(t[key] for t in totals) for key in totals[0] if key not in ("target_ids", "scope")
    }
    full.update(target_ids=targets, scope=totals[0]["scope"])
    official = {key: sum(t[key] for t in scores) for key in scores[0] if key != "score"}
    if (
        full["exports"] != len(entries)
        or official["read"] != len(entries)
        or full["Y_T"] != len(targets)
        or full["Y_S"] != official["hits"]
    ):
        raise ValueError("Evaluation shard counts disagree")
    official["score"] = official["hits"] / len(entries)
    investment = {
        "Y_T": len(targets),
        "Y_T_invest": sum(g["invest"] is True for g in grades),
        "unknown": sum(g["invest"] is None for g in grades),
        "rows": grades,
    }
    xbert = {key: sum(cost[key] for cost in costs) for key in ("inputs", "seconds", "unknown")}
    xbert["shards"] = costs
    combined = {
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "reference": reference,
        "full": full,
        "entries": entries,
        "official": official,
        "xbert": xbert,
    }
    stage = run / ".merging"
    stage.mkdir()
    (stage / "inputs.json").write_bytes(source)
    for name, data in (("target_report", combined), ("investment_report", investment)):
        (stage / f"{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    destination = run / "evaluation_merged"
    stage.rename(destination)
    print(
        json.dumps(
            {
                "output_dir": str(destination),
                "v5_ordinary_sun_Y_S": official["hits"],
                "project_strict_topological_sun_Y_T": len(targets),
                "project_high_confidence_Y_T_invest": investment["Y_T_invest"],
            }
        )
    )
