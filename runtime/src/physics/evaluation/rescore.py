"""仅适配已保存输出并终评；不生成候选，不复用批次末态标签。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import copy
import hashlib
import json
import shutil

from pymatgen.core import Structure

from physics.evaluation.quality import award_targets
from physics.evaluation.v5 import run_score
from physics.structures import (
    ROOT,
    fingerprint,
    make_matcher,
    read_json,
    structure_digest,
    write_json,
)


# ===========================================================
#                        Target Metrics
# ===========================================================
def target_metrics(entries, selected_rows, rules):
    """在实际前缀内按冻结顺序重新去重同末态目标；保持普通SUN标签独立。"""
    ids = {r["candidate_id"] for r in selected_rows}
    values = copy.deepcopy([r for r in entries if r["candidate_id"] in ids])
    representatives = []
    hits = {r["root_id"]: 0 for r in values}
    award_targets(values, representatives, make_matcher(rules["matcher"]), hits, set())
    targets = [r for r in values if r["target_hit"] is True]
    return {
        "attempts": len(selected_rows),
        "exports": len(values),
        "Y_S": sum(r["official_hit"] is True for r in values),
        "Y_T": len(targets),
        "Y_ST": sum(r["official_hit"] is True for r in targets),
        "TI_or_TCI": sum(
            r["topology"]["predicted_class"] == "TI_or_TCI" for r in targets
        ),
        "TSM": sum(r["topology"]["predicted_class"] == "TSM" for r in targets),
        "Ed_lt_0": sum(
            r["official_hull_eV_per_atom"] < 0 for r in values if r["official_valid"]
        ),
        "Ed_lt_01": sum(
            r["official_hull_eV_per_atom"] < 0.1 for r in values if r["official_valid"]
        ),
        "unknown": sum(r["target_hit"] is None for r in values),
        "target_ids": [r["candidate_id"] for r in targets],
        "scope": "terminal labels; target dedup within this prefix",
    }, values


def evaluate_input(source, output, reference, device="cuda"):
    """从提交结构单独运行 V5、同末态质量检查和 XBERT，按输入顺序计数。"""
    input_copy = output / "inputs.json"
    shutil.copyfile(source, input_copy)
    raw = read_json(input_copy)
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "Evaluation input must be a nonempty array of pymatgen structures"
        )
    mapping = []
    seen = set()
    for index, item in enumerate(raw, 1):
        cell = Structure.from_dict(item)
        local_hash = fingerprint(cell)
        if local_hash in seen:
            raise ValueError(f"Repeated exact evaluation input at record {index}")
        seen.add(local_hash)
        mapping.append(
            {
                "order": index - 1,
                "candidate_id": f"eval_{index:06d}",
                "root_id": "submitted",
                "relaxed_sha256": structure_digest(item),
                "formula": cell.composition.reduced_formula,
            }
        )
    write_json(output / "mapping.json", mapping)
    scored = run_score(output, True, reference, device)
    full, entries = target_metrics(
        scored["entries"], mapping, read_json(ROOT / "configs/structure_rules.json")
    )
    assert full["Y_S"] == scored["official"]["hits"] and full["exports"] == len(raw)
    with input_copy.open("rb") as stream:
        input_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(
        output / "target_report.json",
        {
            "input_sha256": input_sha,
            "reference": scored["reference"],
            "full": full,
            "entries": entries,
            "official": scored["official"],
            "xbert": scored["xbert"],
        },
    )
    print(
        json.dumps(
            {k: v for k, v in full.items() if k != "target_ids"}, ensure_ascii=False
        ),
        flush=True,
    )
