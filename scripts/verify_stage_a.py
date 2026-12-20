"""Standard-library audit of the portable package, its terminal structures and physical funnel."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import gzip
import json
import os
import re
from collections import Counter

from portable import canonical_structure_sha256, file_sha256, read_json


# ===========================================================
#                          Inventory
# ===========================================================
def inventory(root):
    """核对交付目录的文件清单。"""
    files = {}
    for directory, children, names in os.walk(root):
        folder = root / os.path.relpath(directory, root)
        children[:] = [
            name
            for name in children
            if name != "__pycache__"
            and (folder != root or name not in {".git", ".venv", "runs", ".search-cache"})
        ]
        for name in names:
            path = folder / name
            rel = path.relative_to(root).as_posix()
            if name not in {".DS_Store", ".git", ".api.env", ".device.env"}:
                files[rel] = path
    return files


def require(condition, message):
    """检查交付物必须满足的条件。"""
    if not condition:
        raise ValueError(message)


# ===========================================================
#                    Delivery Verification
# ===========================================================
def verify_stage_a(root, brand_pattern):
    """执行离线交付校验。"""
    files = inventory(root)
    leak = re.compile(r"(?:s[k]-|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F])")
    for rel, path in files.items():
        if path.name.endswith(".json.gz"):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                text = stream.read()
        elif path.suffix.lower() in {
            ".pkl",
            ".gz",
            ".woff",
            ".woff2",
            ".ttf",
            ".pth",
            ".tar",
        }:
            continue
        else:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                if path.suffix.lower() in {
                    ".py",
                    ".sh",
                    ".html",
                    ".md",
                    ".json",
                    ".csv",
                    ".js",
                    ".css",
                    ".cif",
                    ".txt",
                    ".svg",
                    ".jsonl",
                }:
                    raise
                continue
        require(
            not brand_pattern.search(text) and not leak.search(text),
            "Prohibited package text: " + rel,
        )
    evidence = root / "evidence"
    result = read_json(root / "result.json")
    rows = read_json(evidence / "experiments/rep10_candidate_audit.json")
    with (root / "candidates_summary.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    with gzip.open(
        evidence / "relaxation/final_structures.json.gz", "rt", encoding="utf-8"
    ) as stream:
        finals = json.load(stream)
    inputs = read_json(root / "input.json")
    index = read_json(evidence / "topology/index.json")
    mapping = read_json(evidence / "relaxation/mapping.json")
    v5 = read_json(evidence / "relaxation/results.json")
    dual = read_json(evidence / "topology/dual_cells.json")
    invest = read_json(evidence / "topology/investment_report.json")["rows"]
    require(
        file_sha256(root / "input.json") == result["input_sha256"],
        "Published input binding",
    )
    require(
        all(
            len(x) == 1000
            for x in (rows, catalog, finals, inputs, index, dual, invest, mapping)
        ),
        "Expected 1,000 aligned records",
    )
    ids = {r["id"] for r in rows}
    require(
        len(ids) == 1000
        and ids == {p.stem for p in (evidence / "relaxation/final_cifs").glob("*.cif")},
        "CIF inventory",
    )
    summary = read_json(evidence / "experiments/rep10_physics.json")
    sums = Counter()
    electronic = Counter()
    for name in ("joint", "pressure", "dense", "no_core_pair"):
        sums[name] = 0
    for i, (r, c, cell, final, e, d, g) in enumerate(
        zip(rows, catalog, inputs, finals, index, dual, invest)
    ):
        ident = r["id"]
        require(
            ident == c["id"] == e["id"] == d["id"] == g["id"] and e["input_index"] == i,
            "Order: " + ident,
        )
        require(
            canonical_structure_sha256(cell) == e["input_sha256"]
            and canonical_structure_sha256(final)
            == e["final_sha256"]
            == d["final_sha256"]
            == r["final_sha256"]
            == g["final_sha256"],
            "Structure: " + ident,
        )
        require(
            e["cif"] == f"evidence/relaxation/final_cifs/{ident}.cif"
            and file_sha256(root / e["cif"]) == e["cif_sha256"]
            == c["cif_sha256"]
            == d["primitive"]["input_cif_sha256"],
            "CIF: " + ident,
        )
        require(
            r["formula"] == c["formula"]
            and r["root"] == e["root"] == c["root"]
            and r["framework"] == c["framework"]
            and int(c["sg"]) == e["space_group"],
            "Chemical identity: " + ident,
        )
        entry = mapping[i]
        require(
            entry["order"] == i
            and entry["candidate_id"] == ident
            and entry["root_id"] == r["root"]
            and entry["formula"] == r["formula"]
            and entry["relaxed_sha256"] == e["input_sha256"],
            "Input mapping: " + ident,
        )
        joint = (
            r["strict"]
            and r["max_site_muB"] < 0.1
            and r["self_hull_eV_atom"] <= 1e-7
            and r["physical_tier"] != "filling_inconsistent_TI"
        )
        press = (
            r["strict"]
            and r["max_site_muB"] < 0.1
            and r["development_above_hull_eV_atom"] <= 1e-7
            and r["physical_tier"] != "filling_inconsistent_TI"
        )
        require(
            all(
                c[k] == str(v)
                for k, v in dict(
                    ordinary=e["ordinary"],
                    strict=e["strict"],
                    invest=g["invest"],
                    joint=joint,
                    pressure=press,
                ).items()
            ),
            "Candidate flags: " + ident,
        )
        require(
            all(
                float(c[k]) == r[f]
                for k, f in (
                    ("mp_ed", "mp_Ed"),
                    ("joint_ed", "self_hull_eV_atom"),
                    ("moment", "max_site_muB"),
                )
            ),
            "Candidate values: " + ident,
        )
        require(
            r["saved_class"] == e["label"] == c["label"]
            and r["ordinary"] == e["ordinary"]
            and r["strict"] == e["strict"]
            and r["invest"] == g["invest"],
            "Terminal labels: " + ident,
        )
        require(r["low_moment"] == (r["max_site_muB"] < 0.10), "Moment flag: " + ident)
        odd = r["primitive_Z"] % 2
        balanced = r["valence_balanced"]
        gap = r["gapped_prob"] >= 0.5
        if odd:
            tier = "奇电子金属/半金属"
        elif balanced:
            tier = "价态平衡且高带隙概率" if gap else "仅价态平衡"
        elif gap:
            tier = "仅高带隙概率"
        else:
            tier = "仅典型阴离子" if r["typical_anion"] else "其余金属/半金属"
        require(
            c["tier"] == tier
            and not (r["strict"] and odd and r["saved_class"] == "TI_or_TCI"),
            "Electronic tier: " + ident,
        )
        if joint:
            electronic[tier] += 1
        if press and r["mp_compound_compositions"] > 2:
            sums["dense"] += 1
            sums["no_core_pair"] += not r["core_pair"]
        for k, v in dict(
            Y_S=r["ordinary"],
            Y_T=r["strict"],
            Y_T_invest=g["invest"],
            joint=joint,
            pressure=press,
            TSM=r["strict"] and r["saved_class"] == "TSM",
            TI_or_TCI=r["strict"] and r["saved_class"] == "TI_or_TCI",
        ).items():
            sums[k] += v
    require(
        all(
            result[k] == sums[k]
            for k in ("Y_S", "Y_T", "Y_T_invest", "TSM", "TI_or_TCI")
        ),
        "Terminal totals",
    )
    require(
        result["total_structures"]
        == v5["total_structures"]
        == summary["official"]["healthy"]
        == 1000
        and v5["novelty"]["sun_both_novel_count"] == sums["Y_S"]
        and [sums[k] for k in ("Y_S", "Y_T", "Y_T_invest")] == [688, 655, 287]
        and all(
            summary["official"][k] == sums[k]
            for k in ("Y_S", "Y_T", "Y_T_invest", "TSM", "TI_or_TCI")
        ),
        "Archived V5 and project totals",
    )
    pressures = summary["pressures"]
    require(
        pressures["unshifted"]["joint_low"]["formulas"] == sums["joint"]
        and all(
            pressures["development"][k]["formulas"] == sums[col]
            for k, col in (
                ("joint_low", "pressure"),
                ("dense", "dense"),
                ("no_core_pair", "no_core_pair"),
            )
        ),
        "Archived physics totals",
    )
    require((sums["joint"], sums["pressure"]) == (536, 310), "Physics funnel")
    require((sums["dense"], sums["no_core_pair"]) == (305, 243), "Sensitivity funnel")
    require(
        [
            electronic[k]
            for k in (
                "价态平衡且高带隙概率",
                "仅价态平衡",
                "仅高带隙概率",
                "仅典型阴离子",
                "其余金属/半金属",
                "奇电子金属/半金属",
            )
        ]
        == [
            summary["electronic_subtiers_on_strict_joint_low_moment"].get(k, 0)
            for k in (
                "valence_balanced_and_gap_prob_ge_050",
                "valence_balanced_only",
                "gap_prob_ge_050_only",
                "typical_anion_only_narrow_gap_pool",
                "intermetallic_metal_or_semimetal",
                "odd_filling_metal_or_semimetal",
            )
        ],
        "Six electronic subtiers",
    )
    require(
        summary["admission_stats"]["reject_exploded_cell"] == 9
        and summary["terminal_gate"]["exploded_ids"] == []
        and summary["unresolved_final_moments"] == 0,
        "Terminal health receipts",
    )
    require(max(Counter(r["framework"] for r in rows).values()) == 5, "Framework cap")
    require(
        read_json(evidence / "convex_hull/phase_verification.json")["full_entries"]
        == 154718,
        "Phase reference",
    )
    print(
        "Verified package text hygiene, 1,000 ordered inputs and final CIFs. "
        f"V5 S.U.N. {sums['Y_S']}, project strict topological S.U.N. {sums['Y_T']}, "
        f"project high-confidence topological candidates {sums['Y_T_invest']}. "
        f"Physics checks (formulas): joint hull and low moment {sums['joint']}, "
        f"after energy shift {sums['pressure']}, dense systems {sums['dense']}, "
        f"after element-pair exclusion {sums['no_core_pair']}."
    )
