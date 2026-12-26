"""原版V5 API评分并捕获实际末态；联合代理另算，不改原版报告。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout

from pymatgen.core import Structure

from physics.assets import CSV as REFERENCE
from physics.assets import EVALUATOR
from physics.assets import PPD as PHASE_FILE
from physics.evaluation.capture import CapturedOracle, native
from physics.evaluation.metrics import reference_index
from physics.evaluation.quality import validate_final
from physics.evaluation.xbert import classify_finals
from physics.structures import read_json, structure_digest, write_json


# ===========================================================
#                      External Reference
# ===========================================================
def external_reference(path):
    """读取评审参考库并保留行序。结构字段无法解析时报告行号。"""

    def parse_rows(rows):
        """同时生成 V5 的有序输入和同末态检查所需的分子式索引。"""
        cells, refs = [], defaultdict(list)
        for number, (name, raw) in enumerate(rows, 1):
            try:
                cell = Structure.from_dict(
                    json.loads(raw) if isinstance(raw, str) else raw
                )
                if not len(cell):
                    raise ValueError("Empty structure")
            except (
                TypeError,
                ValueError,
                AttributeError,
                KeyError,
                IndexError,
            ) as error:
                raise ValueError(
                    f"Invalid reference structure at record {number} in {path}"
                ) from error
            cells.append(cell)
            refs[cell.composition.reduced_formula].append((name or str(number), cell))
        if not cells:
            raise ValueError(f"Empty reference dataset: {path}")
        return cells, refs

    if path.suffix == ".json":
        records = read_json(path)
        if not isinstance(records, list):
            raise ValueError("Reference JSON must be an array of pymatgen structures")
        return parse_rows((None, row) for row in records)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "structure" not in (reader.fieldnames or []):
                raise ValueError(
                    "Reference CSV requires a structure column containing pymatgen JSON"
                )
            return parse_rows((row.get("mbid"), row["structure"]) for row in reader)
    raise ValueError("Reference dataset must be a .csv or .json file")


def original_evaluation(directory, cells, entries, reference=REFERENCE, device="cuda"):
    """Call untouched StructureEvaluator.evaluate with unchanged scientific defaults and report logic."""
    sys.path.insert(0, str(EVALUATOR))
    from utils import StructureEvaluator

    evaluator = StructureEvaluator(
        mlip="chgnet", ppd_path=str(PHASE_FILE), device=device
    )
    if reference.samefile(REFERENCE):
        training = evaluator.load_structures_from_file(str(reference), fmt="auto")
        if len(training) != 5000:
            raise ValueError("Reference is incomplete")
        refs = None
    else:
        training, refs = external_reference(reference)
    evaluator.training_structures = training
    evaluator.training_formulas = {}
    for cell in training:
        evaluator.training_formulas.setdefault(
            cell.composition.reduced_formula, []
        ).append(cell)
    print(f"Loaded {len(training)} reference structures", flush=True)
    observer = CapturedOracle(evaluator.oracle, entries, directory / "captured", cells)
    evaluator.oracle = observer
    results = evaluator.evaluate(cells, calculate_stability=True)
    with (directory / "results.json").open("x") as stream:
        json.dump(native(results), stream, indent=2)
    hits = 0
    for cell, ev, row in zip(cells, observer.evaluations, observer.rows, strict=True):
        row["official_hit"] = (
            bool(evaluator.calculate_sun([cell], [ev])["both_novel_count"])
            if row["official_valid"]
            else None
        )
        hits += row["official_hit"] is True
    assert hits == results["novelty"]["sun_both_novel_count"]
    official = {
        "read": len(cells),
        "hits": hits,
        "score": results["novelty"]["sun_score"],
        "negative": results["success_rate"]["stable_structures_0"],
        "metastable": results["success_rate"]["stable_structures_0.10"],
        "unknown": sum(not r["official_valid"] for r in observer.rows),
    }
    return observer, official, refs, len(training)


def run_score(directory, target, reference=REFERENCE, device="cuda"):
    """Separate original scoring, extra static checks and XBERT costs; no auxiliary re-relaxation."""
    inputs = read_json(directory / "inputs.json")
    entries = read_json(directory / "mapping.json")
    if [structure_digest(raw) for raw in inputs] != [
        r["relaxed_sha256"] for r in entries
    ]:
        raise ValueError("Stored scoring inputs differ from the ordered receipt")
    cells = [Structure.from_dict(raw) for raw in inputs]
    started = time.perf_counter()
    with (directory / "evaluator.log").open("x") as log, redirect_stdout(
        log
    ), redirect_stderr(log):
        observer, official, refs, count = original_evaluation(
            directory, cells, entries, reference, device
        )
    original_seconds = time.perf_counter() - started
    target_started = time.perf_counter()
    xbert = None
    if target:
        if refs is None:
            refs = reference_index()
        for row in observer.rows:
            validate_final(
                row,
                observer.original.stability_calculator.chgnet,
                refs,
                directory / "captured" / row["candidate_id"],
                reference.name,
                count,
            )
        xbert = classify_finals(observer.rows, directory / "xbert", device)
    result = {
        "device": device,
        "official": official,
        "entries": observer.rows,
        "original_seconds": original_seconds,
        "target_seconds": time.perf_counter() - target_started if target else 0,
        "relaxation_inputs": len(cells),
        "optimizer_steps": sum(
            (r["optimizer"] or {}).get("steps", 0) for r in observer.rows
        ),
        "static_checks": sum(r.get("static_checks", 0) for r in observer.rows),
        "xbert": xbert,
        "auxiliary_relaxations": 0,
        "automatic_retries": 0,
        "target_metric_name": "same_saved_V5_final_joint_proxy",
    }
    with reference.open("rb") as source:
        result["reference"] = {
            "file": reference.name,
            "rows": count,
            "sha256": hashlib.file_digest(source, "sha256").hexdigest(),
        }
    write_json(directory / "comparison.json", result)
    return result
