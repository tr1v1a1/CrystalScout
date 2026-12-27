"""Offline, standard-library cross-checks for the MP blind benchmark."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import gzip
import json
import math
import os
import re
from collections import Counter

from portable import read_json


# ===========================================================
#                   Package and Text Checks
# ===========================================================
def require(condition, message):
    """检查交付物必须满足的条件。"""
    if not condition:
        raise ValueError(message)


def check_readme(text):
    """检查首页用语，保留搜索命令中的实际参数名。"""
    require(
        not re.search(r"[$＄¥￥]|USD|美元|人民币|费用|付费|收费|花费|计费|资费|单价|价格|开销|金额", text, re.I),
        "README.md: pricing information",
    )
    prose = text.replace("--r4-panel", "")
    require(
        not re.search(r"预选面板|高能尾部|R4|席|派工|波|封存|三视角", prose, re.I),
        "README.md: internal terminology",
    )


def check_text(root, brand_pattern):
    """检查公开文本中禁止出现的内容。"""
    leak = re.compile(r"(?:s[k]-|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F])")
    for folder, dirs, files in os.walk(root):
        base = root / os.path.relpath(folder, root)
        dirs[:] = [
            d
            for d in dirs
            if d != "__pycache__"
            and (
                base != root
                or d not in {".git", ".venv", "runs", ".search-cache", ".macroreact"}
            )
        ]
        for name in files:
            path = base / name
            rel = path.relative_to(root)
            if path.is_symlink() or name in {
                ".git",
                ".device.env",
                ".api.env",
                ".DS_Store",
            }:
                continue
            if base == root / "runtime/resources" and name != "manifest.json":
                continue
            if name.endswith(".json.gz"):
                with gzip.open(path, "rt", encoding="utf-8") as stream:
                    text = stream.read()
            elif path.suffix.lower() in {
                ".py",
                ".js",
                ".css",
                ".html",
                ".md",
                ".json",
                ".jsonl",
                ".csv",
                ".cif",
                ".sh",
                ".txt",
                ".svg",
            }:
                text = path.read_text(encoding="utf-8")
            else:
                continue
            if path == root / "README.md":
                check_readme(text)
            if rel.parts[0] in {
                "evidence",
                "data",
                "docs",
                "README.md",
                "SEARCH.md",
                "input.json",
                "result.json",
                "candidates_summary.csv",
                "report.html",
            }:
                require(
                    not re.search(r"[0-9a-fA-F]{64}", text), f"Opaque digest in {rel}"
                )
            require(
                not brand_pattern.search(text) and not leak.search(text),
                f"Prohibited package text in {rel}",
            )


def electronic_tier(row):
    """核验电子性质分层。"""
    if row["primitive_Z"] % 2:
        return "odd_filling"
    if row["valence_balanced"]:
        return "even_common_balance"
    if row["broad_balance"]:
        return "even_broad_balance_only"
    return "even_unbalanced"


def read_data(path, variable):
    """解析离线数据。"""
    source = path.read_text(encoding="utf-8")
    # 补充测量文件在赋值前含三行注释。只跳过行首注释，仍拒绝其他可执行前缀。
    source = re.sub(r"\A(?:// [^\n]*\n){3}", "", source)
    prefix = f"window.{variable} = "
    require(source.startswith(prefix) and source.endswith(";\n"), path.name)
    return json.loads(source[len(prefix) : -2])


def check_geometry(cell):
    """核验晶胞几何信息。"""
    lattice = cell["lattice"]
    matrix = lattice["matrix"]
    require(
        len(matrix) == 3
        and all(len(axis) == 3 for axis in matrix)
        and all(lattice["pbc"]),
        "Invalid lattice",
    )
    a, b, c = matrix
    vol = abs(
        sum(
            a[i] * (b[(i + 1) % 3] * c[(i + 2) % 3] - b[(i + 2) % 3] * c[(i + 1) % 3])
            for i in range(3)
        )
    )
    require(vol > 0 and math.isclose(vol, lattice["volume"]), "Cell volume")
    for i, axis in enumerate(matrix):
        require(math.isclose(math.hypot(*axis), lattice["abc"[i]]), "Cell length")
        x, y = matrix[(i + 1) % 3], matrix[(i + 2) % 3]
        cosine = sum(v * w for v, w in zip(x, y)) / (math.hypot(*x) * math.hypot(*y))
        angle = lattice[("alpha", "beta", "gamma")[i]]
        require(abs(math.cos(math.radians(angle)) - cosine) < 1e-9, "Cell angle")
    for site in cell["sites"]:
        require(
            len(site["species"]) == 1 and site["species"][0]["occu"] == 1,
            "Site occupancy",
        )
        require(len(site["abc"]) == len(site["xyz"]) == 3, "Coordinates")
        for j, value in enumerate(site["xyz"]):
            expected = sum(site["abc"][i] * matrix[i][j] for i in range(3))
            require(abs(expected - value) < 1e-8, "Cartesian coordinates")


# ===========================================================
#                  CIF and Record Validation
# ===========================================================
def check_cif(cif, final, formula):
    """核验导出的 CIF 结构。"""
    # The published P1 files have one row per site, in the captured order.
    header, atoms = cif.split("_atom_site_occupancy\n")
    require("data_" + formula in header.splitlines(), "CIF formula")
    fields = dict(
        line.split(None, 1) for line in header.splitlines() if line.startswith("_cell_")
    )
    for k in ("a", "b", "c", "alpha", "beta", "gamma", "volume"):
        key = (
            "_cell_"
            + ("length_" if len(k) == 1 else "angle_" if k != "volume" else "")
            + k
        )
        require(abs(float(fields[key]) - final["lattice"][k]) < 1e-8, "CIF lattice")
    for line, site in zip(atoms.strip().splitlines(), final["sites"], strict=True):
        symbol, _, multiplicity, *abc, occupancy = line.split()
        require(
            symbol == site["species"][0]["element"]
            and int(multiplicity) == 1
            and float(occupancy) == 1,
            "CIF site",
        )
        require(
            all(
                abs(float(x) - y) < 1e-8 for x, y in zip(abc, site["abc"], strict=True)
            ),
            "CIF coordinates",
        )


def check_row(i, cell, final, m, r, d, g, p, row, csv_row, cif):
    """核验单条盲评结果。"""
    ident = r["id"]
    require(
        ident == m["candidate_id"] == d["id"] == g["id"] == p["id"] == row["id"]
        and i == m["order"]
        and r["root"] == m["root_id"] == g["root"] == row["root"]
        and r["formula"] == m["formula"] == row["formula"]
        and m["cluster"] == row["cluster"]
        and m["sg"] == row["sg"],
        "Candidate order or identity",
    )
    require(
        m["sites"] == len(cell["sites"]) == len(final["sites"]) > 0
        and m["input_volume"] == cell["lattice"]["volume"]
        and [s["species"] for s in cell["sites"]]
        == [s["species"] for s in final["sites"]],
        "Input correspondence",
    )
    check_geometry(cell)
    check_geometry(final)
    check_cif(cif, final, r["formula"])
    ed = r["mp_Ed"]
    force = r["atomic_fmax_eV_per_A"]
    moment = r["max_site_muB"]
    require(
        ed == p["official"] == g["Ed"]
        and force == g["Fmax"]
        and abs(p["full"] - p["restricted"]) <= 1e-7
        and math.isclose(
            abs(p["full"] - p["restricted"]), abs(p["difference"]), abs_tol=1e-12
        )
        and abs(p["full"] - ed) <= 1e-7,
        "Phase comparison",
    )
    require(
        abs(moment - max(abs(s["properties"]["magmom"]) for s in final["sites"])) < 1e-5
        and r["low_moment"] == (moment < 0.1),
        "Final magnetic moment",
    )
    for view in ("primitive", "conventional"):
        probs = d[view]["probabilities"]
        require(
            set(probs) == {"TSM", "TI_or_TCI", "trivial"}
            and all(0 <= v <= 1 for v in probs.values())
            and abs(sum(probs.values()) - 1) < 1e-6
            and row[view] == d[view]["predicted_class"] == max(probs, key=probs.get),
            "Dual classification",
        )
    prob = 1 - d["conventional"]["probabilities"]["trivial"]
    label = r["saved_class"]
    require(
        label in {"TI_or_TCI", "TSM", "trivial"} and r["reference_rows"] == 5000,
        "V5 scope",
    )
    ordinary = (
        r["official_valid"]
        and ed < 0
        and r["composition_novel"]
        and r["structure_novel"]
    )
    quality = (
        r["official_valid"]
        and r["filtered_fmax"] < 0.1
        and force < 0.1
        and abs(r["energy_per_atom"] - r["energy_eV_per_atom"]) <= 1e-5
    )
    strict = (
        ordinary and quality and label != "trivial" and r["target_duplicate_of"] is None
    )
    invest = (
        strict
        and ed <= -0.025
        and force <= 0.05
        and row["primitive"] != "trivial"
        and row["conventional"] != "trivial"
        and prob >= 0.80
    )
    dual = invest and row["primitive"] == row["conventional"] == "TI_or_TCI"
    require(
        ordinary == r["ordinary"]
        and quality == r["quality_passed"]
        and strict == r["strict"] == g["strict"]
        and invest == r["invest"] == g["invest"]
        and dual == r["dual_ti_invest"],
        "S/T/I classification",
    )
    if strict:
        require(
            g["primitive"] == row["primitive"]
            and g["conventional"] == row["conventional"]
            and abs(prob - g["P_topo"]) < 1e-7
            and (prob >= 0.8) == (g["P_topo"] >= 0.8),
            "Investment views",
        )
    tier = electronic_tier(r)
    require(
        tier == r["electronic_tier"]
        and not (strict and label == "TI_or_TCI" and r["primitive_Z"] % 2),
        "Electronic diagnostic",
    )
    eligible = (
        strict and moment < 0.1 and r["physical_tier"] != "filling_inconsistent_TI"
    )
    hull = r["unshifted_above_hull_eV_atom"]
    shifted = r["development_above_hull_eV_atom"]
    expected = {
        "S": ordinary,
        "T": strict,
        "I": invest,
        "dual_I": dual,
        "label": label,
        "probability": prob,
        "mp": ed * 1000,
        "force": force,
        "moment": moment,
        "hull": hull * 1000,
        "shifted": shifted * 1000,
        "J": eligible and hull <= 1e-7,
        "Jshift": eligible and shifted <= 1e-7,
        "dense": r["mp_compound_compositions"] > 2,
        "corePair": r["core_pair"],
    }
    require(all(row[k] == v for k, v in expected.items()), "Report values")
    require(
        csv_row == {k: str(v) for k, v in dict(row, electronic_tier=tier).items()},
        "CSV fields",
    )


# ===========================================================
#                    Benchmark Verification
# ===========================================================
def verify_benchmark(root):
    """检查盲评数据与交付证据的一致性。"""
    evidence = root / "evidence"
    inputs = read_json(root / "input.json")
    result = read_json(root / "result.json")
    with (root / "candidates_summary.csv").open(encoding="utf-8", newline="") as stream:
        catalog = list(csv.DictReader(stream))
    with gzip.open(
        evidence / "relaxation/final_structures.json.gz", "rt", encoding="utf-8"
    ) as stream:
        finals = json.load(stream)
    mapping = read_json(evidence / "relaxation/mapping.json")
    v5 = read_json(evidence / "relaxation/results.json")
    dual = read_json(evidence / "topology/dual_cells.json")
    investment = read_json(evidence / "topology/investment_report.json")
    phase = read_json(evidence / "convex_hull/phase_verification.json")
    audit = read_json(evidence / "experiments/candidate_audit.json")
    summary = read_json(evidence / "experiments/physics.json")
    report = read_data(root / "data/baseline_v3.js", "blindRun")
    cifs = read_data(root / "data/blind_cifs.js", "blindCifs")
    view = read_data(root / "data/blind-data.js", "blindData")
    filling = view["fields"].index("final_filling")
    for item, values in zip(audit, view["records"], strict=True):
        # 核对每个候选，避免状态错位后汇总数仍然相同。
        status = item["final_filling"]["status"]
        require(
            values[0] == item["id"] and status in {"passed", "failed", "unknown"}
            and values[filling] == status,
            f"{item['id']}: final filling",
        )
    rows = report["rows"]
    ids = [r["id"] for r in audit]
    require(
        len(ids) == len(cifs) == 1000
        and ids == sorted(cifs) == list(cifs)
        and all(re.fullmatch(r"D\d{6}", x) for x in ids)
        and int(ids[-1][1:]) == result["formal"] == 1018,
        "CIF inventory or order",
    )
    require(
        report["search_reads"]
        == {"reference_5000": 0, "development": 0, "gap_model": 0}
        and result["mp_blind"]
        and result["seed"] == 7
        and summary["no_gap_model"],
        "Search scope",
    )
    records = zip(
        inputs,
        finals,
        mapping,
        audit,
        dual,
        investment["rows"],
        phase["entries"],
        rows,
        catalog,
        cifs.values(),
        strict=True,
    )
    for i, record in enumerate(records):
        try:
            check_row(i, *record)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{ids[i]}: {exc}") from exc
    require(
        result["release_eligible"]
        and result["settled"]
        and summary["release_eligible"]
        and result["total_structures"]
        == v5["total_structures"]
        == phase["count"]
        == result["full_hull_count"]
        == result["dual_cell_count"]
        == summary["official"]["healthy"]
        == 1000
        and result["unknown"] == investment["unknown"] == 0,
        "Terminal coverage",
    )
    require(
        phase["full_entries"] == 154718
        and phase["max_abs_difference_eV_per_atom"]
        == result["full_hull_max_abs_eV_per_atom"]
        == max(abs(r["difference"]) for r in phase["entries"]),
        "Full hull",
    )
    require(
        v5["novelty"]["sun_both_novel_count"]
        == v5["success_rate"]["stable_structures_0"]
        == 866
        and v5["novelty"]["both_novel_count"] == 1000
        and v5["novelty"]["sun_score"] == 0.866,
        "V5 novelty and stability",
    )
    last = report["arms"][-1]
    counts = Counter()
    for r, point in zip(rows, last["curve"], strict=True):
        for k in ("S", "T", "I", "dual_I"):
            counts[k] += r[k]
        if r["T"]:
            counts[r["label"]] += 1
        require([counts[k] for k in "STI"] == point, "Cumulative curve")
    for flag, field, key, total in [
        ("S", "Y_S", "S", 866),
        ("T", "Y_T", "T", 832),
        ("I", "Y_T_invest", "I", 438),
        ("TSM", "TSM", "TSM", 415),
        ("TI_or_TCI", "TI_or_TCI", "TI", 417),
        ("dual_I", "dual_TI_invest", "dual", 187),
    ]:
        require(
            counts[flag]
            == result[field]
            == summary["official"][field]
            == last[key]
            == total,
            field,
        )
    require(
        investment["Y_T"] == 832 and investment["Y_T_invest"] == 438,
        "Investment totals",
    )
    for flag, key, expected in [(None, "C", 316), ("T", "TC", 275), ("I", "IC", 175)]:
        require(
            len({r["cluster"] for r in rows if not flag or r[flag]})
            == last[key]
            == expected,
            key,
        )
    pressures = summary["pressures"]
    require(
        pressures["unshifted"]["offset_eV_atom"] == 0
        and math.isclose(
            pressures["development"]["offset_eV_atom"] * 1000, report["offset"]
        )
        and round(report["offset"], 2) == 24.51,
        "Energy offset",
    )
    for flag, scenario, totals in [
        ("J", "unshifted", (743, 735, 632)),
        ("Jshift", "development", (414, 407, 349)),
    ]:
        group = [r for r in rows if r[flag]]
        for key, total in zip(("joint_low", "dense", "no_core_pair"), totals):
            if key == "dense":
                group = [r for r in group if r["dense"]]
            if key == "no_core_pair":
                group = [r for r in group if not r["corePair"]]
            observed = pressures[scenario][key]
            require(
                len(group) == observed["structures"]
                and len({r["cluster"] for r in group}) == observed["frameworks"]
                and len({r["formula"] for r in group}) == observed["formulas"] == total,
                key,
            )
    require(
        result["J"] == last["J"] == 743
        and result["J_shifted"] == last["Jshift"] == 414
        and result["dense"] == report["dense"] == 407
        and result["no_core_pair"] == report["noPair"] == 349,
        "Physics totals",
    )
    groups = Counter(r["electronic_tier"] for r, row in zip(audit, rows) if row["J"])
    require(
        groups
        == summary["electronic_subtiers_on_strict_joint_low_moment"]
        == {
            "odd_filling": 94,
            "even_common_balance": 18,
            "even_broad_balance_only": 161,
            "even_unbalanced": 470,
        },
        "Electronic totals",
    )


# ===========================================================
#                    Delivery Verification
# ===========================================================
def verify_stage_a(root, brand_pattern):
    """执行离线交付校验。"""
    check_text(root, brand_pattern)
    verify_benchmark(root)
    print(
        "Verified package text hygiene and 1,000 aligned MP blind inputs, V5 final structures, CIFs and dual-cell records."
    )
    print("V5 S/T/I = 866/832/438. TSM 415 + TI/TCI 417. Dual TI/TCI in I = 187.")
    print(
        "Joint hull J / shifted J+ / dense / no core pair = 743/414/407/349 formulas."
    )
    print(
        "Electronic diagnostics on J (odd / common / broad only / unbalanced) = 94/18/161/470."
    )
