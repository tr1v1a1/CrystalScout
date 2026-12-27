"""Build the supplemental report view from the frozen V5 and crystal records."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path


# ===========================================================
#                      Frozen Data Source
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]


# ===========================================================
#                     Final Cell Geometry
# ===========================================================
def geometry(record):
    """Measure volume and periodic connectivity without loading any energy model."""
    from pymatgen.core import Structure

    cell = Structure.from_dict(record)
    volume = cell.volume / len(cell)
    # 周期镜像也计入邻居，单原子晶胞仍需在截断范围内找到邻居。
    # 这里检验截断半径内的邻接图连通性，不据此推断化学键或周期维度。
    start, end, _, _ = cell.get_neighbor_list(6.0, numerical_tol=0.0)
    edges = [set() for _ in cell]
    for i, j in zip(start, end, strict=True):
        edges[i].add(j)
        edges[j].add(i)
    reached = {0}
    pending = [0]
    while pending:
        new = edges[pending.pop()] - reached
        reached.update(new)
        pending.extend(new)
    return round(volume, 6), all(edges) and len(reached) == len(cell)


# ===========================================================
#                     Report Measurements
# ===========================================================
def measurements(root):
    """Collect official scores and join the frozen diagnostics in candidate order."""
    evidence = root / "evidence"
    results = json.loads((evidence / "relaxation/results.json").read_text(encoding="utf-8"))
    audit = json.loads((evidence / "experiments/candidate_audit.json").read_text(encoding="utf-8"))
    with (root / "candidates_summary.csv").open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    with gzip.open(evidence / "relaxation/final_structures.json.gz", "rt", encoding="utf-8") as stream:
        cells = json.load(stream)
    fields = [
        "id", "electronic_tier", "primitive_Z", "filtered_fmax",
        "volume_per_atom", "connected", "sites", "mp_compound_compositions", "final_filling",
    ]
    if len(candidates) != results["total_structures"]:
        raise ValueError("Candidate count differs from the frozen evaluation")
    records = []
    for item, row, cell in zip(audit, candidates, cells, strict=True):
        if any(item[key] != row[key] for key in ("id", "formula", "electronic_tier")):
            raise ValueError("Inconsistent candidate order or electronic tier")
        # 终态诊断合并两种对称性容差，单个空间群和原胞电子数不足以重建该结论。
        status = item["final_filling"]["status"]
        if status not in {"passed", "failed", "unknown"}:
            raise ValueError(f"Invalid final filling status for {item['id']}")
        records.append([
            item["id"], item["electronic_tier"], item["primitive_Z"], item["filtered_fmax"],
            *geometry(cell), len(cell["sites"]), item["mp_compound_compositions"], status,
        ])
    keys = [
        "structural_validity", "composition_validity", "structural_diversity",
        "composition_diversity", "structural_novelty", "composition_novelty",
        "overall_novelty", "stability_stats",
    ]
    scores = {key: results[key] for key in keys}
    scores["sun_score"] = results["novelty"]["sun_score"]
    for threshold in ("0", "0.03", "0.10"):
        key = "stable_structures_" + threshold
        scores[key] = results["success_rate"][key]
    return {"v5": scores, "fields": fields, "records": records}


# ===========================================================
#                     Offline Data Export
# ===========================================================
def write_view(root, output=None):
    """Write the ordered measurements as a standalone, offline JavaScript data file."""
    payload = json.dumps(measurements(root), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    bar = "// " + "=" * 59
    title = ("// " + "Frozen Evaluation Measurements".center(59)).rstrip()
    destination = root / "data/blind-data.js" if output is None else Path(output)
    destination.write_text(
        f"{bar}\n{title}\n{bar}\nwindow.blindData = {payload};\n", encoding="utf-8"
    )


def main():
    """Export the frozen measurements without running a search or loading model weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Output file (default: data/blind-data.js in this repository)"
    )
    write_view(ROOT, parser.parse_args().output)


if __name__ == "__main__":
    main()
