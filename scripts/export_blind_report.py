"""Export the six frozen MP-blind panels and the full run's V5 structures offline."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path

from verify_stage_a import electronic_tier, require, verify_benchmark


# ===========================================================
#               Report Inputs and Panel Metrics
# ===========================================================
def pick(row, *keys):
    """选取匹配的记录。"""
    return {k: row[k] for k in keys}


def write(path, value):
    """写出指定内容。"""
    path.parent.mkdir(exist_ok=True, parents=True)
    if isinstance(value, list):
        text = "[\n" + ",\n".join(map(compact, value)) + "\n]\n"
    else:
        text = json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        path.write_text(text, encoding="utf-8")


def read(path):
    """读取输入记录。"""
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    """解析逐行数据。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(name, folder, curve):
    """提取盲评面板记录。"""
    contract = read(folder / "contract.json")
    pool = read(folder / "initial_pool.json")
    result = read(folder / "result.json")
    audit = read(folder / "waterfree_candidate_audit.json")
    physics = read(folder / "waterfree_summary.json")
    require(
        contract["mp_blind"] and contract["no_gap_model"] and contract["seed"] == 7,
        name,
    )
    require(
        (pool["roots"], pool["frameworks"], pool["labelled"]) == (399, 281, 0), name
    )
    require(
        result["settled"]
        and len(curve) == len(audit) == result["total_structures"] == 1000,
        name,
    )
    counts = dict.fromkeys("STI", 0)
    points = []
    for n, (entry, point) in enumerate(zip(audit, curve, strict=True), 1):
        for key, field in zip("STI", ("ordinary", "strict", "invest"), strict=True):
            counts[key] += entry[field]
            require(counts[key] == int(point[key]), f"{name} {key} at {n}")
        require(n == int(point["N"]) and int(entry["id"][1:]) == int(point["F"]), name)
        points.append(list(counts.values()))
    final = curve[-1]
    data = {
        k: int(final[k])
        for k in ["F", "N", "S", "T", "TSM", "TI", "I", "dual", "C", "TC", "IC", "J"]
    }
    for k, field in {
        "F": "formal",
        "S": "Y_S",
        "T": "Y_T",
        "I": "Y_T_invest",
        "TSM": "TSM",
        "TI": "TI_or_TCI",
    }.items():
        require(data[k] == result[field], f"{name} {field}")
    for k, flag in (("C", None), ("TC", "strict"), ("IC", "invest")):
        require(
            data[k] == len({r["framework"] for r in audit if not flag or r[flag]}), name
        )
    require(data["dual"] == sum(r["dual_ti_invest"] for r in audit), name)
    pressure = physics["pressures"]
    require(data["J"] == pressure["unshifted"]["joint_low"]["formulas"], name)
    shifted = pressure["development"]["joint_low"]["formulas"]
    if "Jshift" in final:
        require(int(final["Jshift"]) == shifted, name)
    return dict(data, arm=name, Jshift=shifted, calls=result["calls"], curve=points)


def candidates(active, tables, dest):
    """整理终评结构和候选报告记录。"""
    term = active / "terminal_batch"
    result = read(active / "result.json")
    inputs = read(active / "input.json")
    require(inputs == read(term / "inputs.json"), "Terminal input order")
    require(
        read(term / "results.json")["novelty"]["sun_both_novel_count"] == result["Y_S"],
        "V5",
    )
    aligned = zip(
        inputs,
        read(term / "mapping.json"),
        read(term / "target_metrics.json")["entries"],
        read(term / "dual_cells.json"),
        read(term / "investment_report.json")["rows"],
        read(active / "waterfree_candidate_audit.json"),
        read(active / "finals.json"),
        (x for x in rows(tables / "all_accepted.csv") if x["arm"] == "Full"),
        strict=True,
    )
    catalog, cifs, clusters = [], {}, {}
    mapping, structures, audits, views, grades = [], [], [], [], []
    phase = read(term / "phase_verification.json")
    for i, (cell, m, e, dual, grade, r, final, x) in enumerate(aligned):
        ident = r["id"]
        require(
            ident
            == m["candidate_id"]
            == e["id"]
            == dual["id"]
            == grade["id"]
            == final["id"]
            == x["id"]
            and ident not in cifs,
            ident,
        )
        require(
            i == m["order"]
            and r["formula"] == x["formula"] == final["formula"]
            and r["root"] == m["root_id"]
            and r["framework"] == final["framework"],
            ident,
        )
        stem = term / "captured" / ident / "evaluation_final"
        structures.append(read(stem.with_suffix(".json")))
        cifs[ident] = stem.with_suffix(".cif").read_bytes().decode("utf-8")
        mapping.append(
            dict(
                pick(m, "order", "candidate_id", "root_id", "formula"),
                sites=len(cell["sites"]),
                input_volume=cell["lattice"]["volume"],
                sg=final["sg"],
                cluster=clusters.setdefault(r["framework"], len(clusters) + 1),
            )
        )
        views.append(
            dict(
                id=ident,
                **{
                    key: pick(dual[key], "predicted_class", "probabilities")
                    for key in ("primitive", "conventional")
                },
            )
        )
        item = pick(grade, "id", "root", "strict", "Ed", "Fmax", "invest")
        if item["strict"]:
            item.update(pick(grade, "primitive", "conventional", "P_topo"))
        grades.append(item)
        novelty = e["reference_novelty"]
        require(
            r["saved_class"] == e["topology"]["predicted_class"]
            and r["formula"] == e["topology"]["formula"]
            and e["final"]["json_roundtrip"]
            and e["final"]["cif_geometry_roundtrip"],
            ident,
        )
        audits.append(
            dict(
                pick(
                    r,
                    "id",
                    "formula",
                    "root",
                    "saved_class",
                    "ordinary",
                    "strict",
                    "invest",
                    "dual_ti_invest",
                    "primitive_Z",
                    "valence_balanced",
                    "broad_balance",
                    "physical_tier",
                    "max_site_muB",
                    "low_moment",
                    "mp_Ed",
                    "energy_per_atom",
                    "unshifted_above_hull_eV_atom",
                    "development_above_hull_eV_atom",
                    "mp_compound_compositions",
                    "core_pair",
                    "final_filling",
                ),
                **pick(e, "official_valid", "target_duplicate_of", "quality_passed"),
                **pick(
                    novelty, "composition_novel", "structure_novel", "reference_rows"
                ),
                **pick(e["science"], "atomic_fmax_eV_per_A", "energy_eV_per_atom"),
                filtered_fmax=e["optimizer"]["filtered_fmax"],
                electronic_tier=electronic_tier(r),
            )
        )
        require(
            r["ordinary"] == e["official_hit"]
            and r["strict"] == e["target_hit"]
            and r["invest"] == grade["invest"]
            and r["saved_class"] == x["class_saved"]
            and r["mp_Ed"] == grade["Ed"] == e["official_hull_eV_per_atom"],
            ident,
        )
        primitive = dual["primitive"]["predicted_class"]
        conventional = dual["conventional"]["predicted_class"]
        probability = 1 - dual["conventional"]["probabilities"]["trivial"]
        if r["strict"]:
            require(
                primitive == grade["primitive"]
                and conventional == grade["conventional"]
                and abs(probability - grade["P_topo"]) < 1e-7
                and (probability >= 0.80) == (grade["P_topo"] >= 0.80),
                ident,
            )
        joint = (
            r["strict"]
            and r["max_site_muB"] < 0.1
            and r["physical_tier"] != "filling_inconsistent_TI"
        )
        flags = {
            "S": r["ordinary"],
            "T": r["strict"],
            "I": r["invest"],
            "dual_I": r["dual_ti_invest"],
            "J": joint and r["unshifted_above_hull_eV_atom"] <= 1e-7,
            "Jshift": joint and r["development_above_hull_eV_atom"] <= 1e-7,
        }
        require(all(v == int(x[k]) for k, v in flags.items()), ident)
        catalog.append(
            dict(
                id=ident,
                formula=r["formula"],
                root=r["root"],
                sg=final["sg"],
                cluster=mapping[-1]["cluster"],
                wave=int(x["wave"]),
                mode=x["mode"],
                swap=x["swap"],
                reason=x["reason"],
                label=r["saved_class"],
                primitive=primitive,
                conventional=conventional,
                probability=probability,
                mp=r["mp_Ed"] * 1000,
                force=grade["Fmax"],
                moment=r["max_site_muB"],
                hull=r["unshifted_above_hull_eV_atom"] * 1000,
                shifted=r["development_above_hull_eV_atom"] * 1000,
                dense=r["mp_compound_compositions"] > 2,
                corePair=r["core_pair"],
                **flags,
            )
        )
    require(len(cifs) == 1000, "Full CIFs")
    evidence = dest / "evidence"
    write(evidence / "relaxation/mapping.json", mapping)
    write(evidence / "relaxation/final_structures.json.gz", structures)
    shutil.copyfile(term / "results.json", evidence / "relaxation/results.json")
    write(evidence / "topology/dual_cells.json", views)
    report = read(term / "investment_report.json")
    write(
        evidence / "topology/investment_report.json",
        dict(pick(report, "Y_T", "Y_T_invest", "unknown"), rows=grades),
    )
    write(
        evidence / "convex_hull/phase_verification.json",
        pick(
            phase, "full_entries", "count", "max_abs_difference_eV_per_atom", "entries"
        ),
    )
    physics = read(active / "waterfree_summary.json")
    summary = pick(
        physics,
        "official",
        "dual_view",
        "final_filling",
        "no_gap_model",
        "electronic_subtiers_on_strict_joint_low_moment",
        "release_eligible",
    )
    summary["pressures"] = pick(physics["pressures"], "unshifted", "development")
    write(evidence / "experiments/physics.json", summary)
    write(evidence / "experiments/candidate_audit.json", audits)
    shutil.copyfile(active / "input.json", dest / "input.json")
    public = pick(
        result,
        "completed",
        "settled",
        "stop_reason",
        "total_structures",
        "formal",
        "Y_S",
        "Y_T",
        "Y_T_invest",
        "TSM",
        "TI_or_TCI",
        "unknown",
        "calls",
        "tokens",
        "batches",
        "wall_seconds",
        "settlement_seconds",
        "dual_cell_count",
        "full_hull_count",
        "full_hull_max_abs_eV_per_atom",
        "release_eligible",
    )
    pressure = summary["pressures"]
    public.update(
        benchmark="MP Blind Benchmark",
        mp_blind=True,
        seed=7,
        original_v5="evidence/relaxation/results.json",
        dual_TI_invest=summary["official"]["dual_TI_invest"],
        J=pressure["unshifted"]["joint_low"]["formulas"],
        J_shifted=pressure["development"]["joint_low"]["formulas"],
        dense=pressure["development"]["dense"]["formulas"],
        no_core_pair=pressure["development"]["no_core_pair"]["formulas"],
    )
    write(dest / "result.json", public)
    with (dest / "candidates_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, [*catalog[0], "electronic_tier"], lineterminator="\n"
        )
        writer.writeheader()
        for row, audit in zip(catalog, audits, strict=True):
            writer.writerow(dict(row, electronic_tier=audit["electronic_tier"]))
    return catalog, cifs


# ===========================================================
#                          Decisions
# ===========================================================
def decisions(tables):
    """汇总换席决策。"""
    controls = rows(tables / "batch_controls.csv")
    tickets = rows(tables / "tickets.csv")
    totals = rows(tables / "three_way.csv")[0]
    votes = []
    for r in tickets:
        votes.append(
            dict(
                ticket=r["ticket"],
                swap=int(r["swap"]),
                differs=int(r["diff"]),
                cross=int(r["cross"]),
                unstable=r["Rreason"] == "Ed>0",
                **{k: [int(r[k + col]) for col in "STI"] for k in "RML"},
            )
        )
    for k in "RML":
        for i, col in enumerate("STI"):
            require(sum(v[k][i] for v in votes) == int(totals[k + col]), k + col)
    counts = {
        k: sum(int(r[k]) for r in controls)
        for k in ("min_core", "nonpositive", "core_union", "M", "chosen", "posted")
    }
    require(
        counts["M"] == len(votes) and counts["chosen"] == sum(v["swap"] for v in votes),
        "Votes",
    )
    return dict(counts, batches=len(controls), votes=votes)


def billing(tables):
    """汇总请求计费信息。"""
    posts = rows(tables / "cache_by_post.csv")
    cache = read(tables / "cache_audit.json")
    for label, start in (("cold", 0), ("steady", 1)):
        for key in ("input", "cached", "output", "uncached"):
            require(sum(int(p[key]) for p in posts[start:]) == cache[label][key], key)
    require(len(posts) == cache["valid"] and cache["failures"] == 0, "Session")
    require(
        abs(sum(float(p["http"]) for p in posts) - cache["cold"]["http"]["total"])
        < 1e-6,
        "HTTP",
    )
    return [
        {
            "i": int(p["i"]),
            "input": int(p["input"]),
            "cached": int(p["cached"]),
            "output": int(p["output"]),
            "http": float(p["http"]),
            "cut": p["cut"] == "True",
        }
        for p in posts
    ]


def compact(value):
    """用无额外空白的 JSON 序列化请求字段。"""
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def export(full, attribution, astra, output):
    """导出离线报告所需的数据。"""
    active = full / "cold1/active/run"
    tables = full / "tables"
    sources = {
        "R0": attribution / "rung0_geom_random/run",
        "R1": attribution / "rung1_thermo_no_topo/run",
        "R3": attribution / "rung3_full_surrogate_default_local/run",
        "A": astra / "live/run",
        "R4": attribution / "rung4_full_surrogate_naive_50_50/run",
        "Full": active,
    }
    dest = output / "data"
    dest.mkdir(parents=True, exist_ok=True)
    saved = read(full / "verification.json")
    require(
        saved["passed"] and not any(saved["read_scope"].values()), "Search read scope"
    )
    require(
        saved["revision"] == read(active / "contract.json")["revision"], "Run revision"
    )
    comparisons = rows(attribution / "tables/by_export.csv")
    current = rows(tables / "by_export.csv")
    arms = []
    for name, folder in sources.items():
        source = comparisons if name == "R1" else current
        data = panel(name, folder, [x for x in source if x["arm"] == name])
        if name != "Full":
            other = [x for x in comparisons if x["arm"] == name]
            require(data["curve"] == [[int(x[k]) for k in "STI"] for x in other], name)
        arms.append(data)
    require(arms[3]["calls"] == read(astra / "billing.json")["posts"], "Planner calls")
    catalog, cifs = candidates(active, tables, output)
    physics = read(active / "waterfree_summary.json")["pressures"]["development"]
    info = {
        "benchmark": "MP Blind Benchmark",
        "search_reads": saved["read_scope"],
        "arms": arms,
        "decisions": decisions(tables),
        "posts": billing(tables),
        "offset": physics["offset_eV_atom"] * 1000,
        "dense": physics["dense"]["formulas"],
        "noPair": physics["no_core_pair"]["formulas"],
    }
    content = (
        compact(info)[:-1] + ',"rows":[\n' + ",\n".join(map(compact, catalog)) + "\n]}"
    )
    structures = ",\n".join(f"{compact(k)}:{compact(v)}" for k, v in cifs.items())
    (dest / "baseline_v3.js").write_text(
        "window.blindRun = " + content + ";\n", encoding="utf-8"
    )
    (dest / "blind_cifs.js").write_text(
        "window.blindCifs = {\n" + structures + "\n};\n", encoding="utf-8"
    )
    verify_benchmark(output)
    print(
        f"Verified {len(arms)} panels, {len(catalog)} V5 exports, {len(cifs)} final CIFs."
    )


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        type=Path,
        required=True,
        help="Full run with tables and verification.json",
    )
    parser.add_argument(
        "--attribution",
        type=Path,
        required=True,
        help="Control runs and comparison tables",
    )
    parser.add_argument(
        "--astra", type=Path, required=True, help="Planner run and billing"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination package root"
    )
    export(**vars(parser.parse_args()))
