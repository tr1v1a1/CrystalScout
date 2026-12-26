"""对所有实际保存末态使用冻结XBERT路径；逐条特征失败保持unknown。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from physics.assets import XB
from physics.structures import ROOT, read_json, structure_digest, write_json


# ===========================================================
#                      XBERT Model Assets
# ===========================================================
def xbert_assets():
    """定位拓扑筛选所需的上游模型与特征文件。"""
    script = XB / "xbert_topology_screen.py"
    return [
        script,
        script.parent / "models/xbert_topology_classifier.pth",
        *[
            script.parent / "assets" / name
            for name in (
                "ele_emb.json",
                "sg_symbol.json",
                "spg_dict_newnew.json",
                "vocab_newnew.json",
            )
        ],
    ]


def classify_finals(rows, directory, device="cuda"):
    """Classify every saved final, including online trivial and quality-failed candidates, once."""
    directory.mkdir()
    folder = directory / "inputs"
    folder.mkdir()
    selected = [r for r in rows if r.get("final")]
    mapping = []
    for row in selected:
        files = row["final"]
        path = Path(files["cif"])
        assert structure_digest(read_json(files["json"])) == files["sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == files["cif_sha256"]
        target = folder / (row["candidate_id"] + ".cif")
        shutil.copyfile(path, target)
        mapping.append(
            {
                "candidate_id": row["candidate_id"],
                "structure_sha256": files["sha256"],
                "cif_sha256": files["cif_sha256"],
            }
        )
    write_json(directory / "mapping.json", mapping)
    if not selected:
        return {"inputs": 0, "seconds": 0, "unknown": 0}
    assets = xbert_assets()
    argv = [
        sys.executable,
        str(assets[0]),
        str(folder),
        "--device",
        device,
        "--batch-size",
        "8",
        "--conventional-cell",
        "--symprec",
        "0.1",
        "--fail-on-error",
        "-o",
        str(directory / "results.json"),
    ]
    write_json(directory / "invocation.json", argv)
    started = time.perf_counter()
    with (directory / "stdout.log").open("x") as out, (directory / "stderr.log").open(
        "x"
    ) as err:
        process = subprocess.run(
            argv, cwd=ROOT, stdout=out, stderr=err, timeout=300, check=False
        )
    if process.returncode not in (0, 1) or not (directory / "results.json").exists():
        raise RuntimeError("Systemic XBERT resource/process failure; no retry")
    bind_predictions(selected, read_json(directory / "results.json"))
    cost = {
        "inputs": len(selected),
        "seconds": time.perf_counter() - started,
        "returncode": process.returncode,
        "unknown": sum(r["topology"]["status"] != "ok" for r in selected),
        "automatic_retries": 0,
    }
    write_json(directory / "cost.json", cost)
    return cost


def bind_predictions(rows, predictions):
    """Validate every returned identity; an individual feature error does not erase other labels."""
    indexed = {Path(p["path"]).stem: p for p in predictions}
    if len(indexed) != len(rows) or set(indexed) != {r["candidate_id"] for r in rows}:
        raise ValueError("Systemic XBERT output identity mismatch")
    for row in rows:
        result = indexed[row["candidate_id"]]
        if result["status"] == "ok":
            probabilities = result["probabilities"]
            assert set(probabilities) == {"trivial", "TI_or_TCI", "TSM"}
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in probabilities.values())
            assert math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)
        row["topology"] = {
            **result,
            "status": "ok" if result["status"] == "ok" else "unknown",
            "structure_sha256": row["final"]["sha256"],
            "input_cif_sha256": row["final"]["cif_sha256"],
            "is_certification": False,
            "probabilities_are_calibrated": False,
        }
