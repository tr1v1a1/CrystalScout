"""Audit official V5 and the separate joint-hull, low-moment and anonymous-framework results."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pymatgen.core import Structure

from memory.intake import reference_scope
from physics.assets import RUNTIME, analyzer, read
from physics.assets import digest as sha
from physics.assets import save as write
from physics.common import moments
from physics.descriptors import features
from physics.diagnostics import frameworks, lineage, register_lineages
from physics.element_domain import BAN
from physics.evaluation.funnel import lp_distance, pressure_funnels
from physics.evaluation.rescore import target_metrics
from physics.filling import diagnostic_filling
from physics.physical_gates import (
    AnonymousFrameworkTracker,
    DynamicJointHull,
    composition_key,
)
from physics.relaxation import load_model
from physics.structures import structure_digest


# ===========================================================
#                 Configuration and Constants
# ===========================================================
EPS = 1e-7


RECOVERED = {"V", "Fe", "Co", "Ni"}


# ===========================================================
#                  Electronic Classification
# ===========================================================
def material_tier(label, odd):
    """根据电子类别和填充奇偶性划分材料层级。"""
    if label == "TI_or_TCI" and odd:
        return "filling_inconsistent_TI"
    if odd and label == "TSM":
        return "metal_or_semimetal"
    if label == "trivial":
        return "trivial"
    return "gap_not_evaluated"


def layer(rows):
    """统计当前层级的结构和化学式。"""
    def formulas(v):
        """提取去重后的化学式。"""
        return len({r["formula"] for r in v})

    def count(v):
        """统计符合条件的条目。"""
        return dict(
            structures=len(v),
            formulas=formulas(v),
            frameworks=len({r["framework"] for r in v}),
            recovered_3d=sum(r["has_recovered_3d"] for r in v),
            physical_tiers=dict(Counter(r["physical_tier"] for r in v)),
        )

    low = [r for r in rows if r["low_moment"]]
    hull = [r for r in rows if r["self_hull_eV_atom"] <= EPS]
    joint = [r for r in hull if r["low_moment"]]
    return dict(
        all=count(rows),
        low_moment=count(low),
        self_hull=count(hull),
        self_hull_low_moment=count(joint),
    )


def electronic_subtiers(rows, *, no_gap_model=True):
    """汇总电子性质的子层级。"""
    groups = Counter()
    for row in rows:
        if row["primitive_Z"] % 2:
            groups["odd_filling"] += 1
        elif row["valence_balanced"]:
            groups["even_common_balance"] += 1
        elif row["broad_balance"]:
            groups["even_broad_balance_only"] += 1
        else:
            groups["even_unbalanced"] += 1
    return dict(groups)


# ===========================================================
#                     Terminal Evaluation
# ===========================================================
def terminal_rows(
    es, mapping, grades, dual, eligible, reference, *, mp_blind=False, no_gap_model=True
):
    """汇总终评阶段的逐结构结果。"""
    ids = set(eligible["target_ids"])
    model = load_model("cpu")[0]
    tracker = AnonymousFrameworkTracker()
    mp = DynamicJointHull()
    joint = DynamicJointHull()
    cells = []
    rows = []
    comps = []
    known, reference_rows = reference_scope(reference)
    for e, g, v, m in zip(es, grades, dual, mapping, strict=True):
        cid = e["candidate_id"]
        assert cid == g["id"] == v["id"] == m["candidate_id"]
        raw = read(e["final"]["json"])
        assert (
            structure_digest(raw)
            == e["final"]["sha256"]
            == v["final_sha256"]
            == g["final_sha256"]
        )
        assert (
            e["official_valid"]
            and e["reference_novelty"]["reference_rows"] == reference_rows > 0
        )
        cell = Structure.from_dict(raw)
        key = composition_key(cell)
        energy = float(e["original_energy_eV_per_atom"])
        assert not set(cell.symbol_set) & BAN
        if cell.composition.reduced_formula in known:
            # 冻结后才发现的参考库重合项仍计入导出分母，不能删去或回填。
            assert mp_blind and key not in mp.mp.get(tuple(s for s, _ in key), {})
            assert not e["reference_novelty"]["composition_novel"]
            assert e["official_hit"] is False and cid not in ids and not g["invest"]
        cells.append(cell)
        joint.add(key, energy)
        comps.append(key)
        mu = None
        try:
            _, mu = moments(model, cell)
        except (ValueError, RuntimeError, FloatingPointError):
            pass
        vec = features(cell)
        common, broad, anion = bool(vec[-9]), bool(vec[-8]), bool(vec[25])
        prim = analyzer(cell).get_primitive_standard_structure()
        z = int(sum(s.specie.Z for s in prim))
        assert prim.is_ordered
        label = e["topology"]["predicted_class"]
        # 加严指标要求两种晶胞均为非平庸类别。双胞均判为绝缘体是其中更小的子集。
        invest = (
            cid in ids
            and e["official_hull_eV_per_atom"] <= -0.025
            and e["science"]["atomic_fmax_eV_per_A"] <= 0.05
            and all(
                v[k]["predicted_class"] in ("TI_or_TCI", "TSM")
                for k in ("primitive", "conventional")
            )
            and 1 - v["conventional"]["probabilities"]["trivial"] >= 0.80
        )
        assert invest == g["invest"] and (cid in ids) == e["target_hit"]
        rows.append(
            dict(
                id=cid,
                root=e["root_id"],
                final_sha256=e["final"]["sha256"],
                formula=cell.composition.reduced_formula,
                framework=tracker.add(cell),
                strict=cid in ids,
                ordinary=e["official_hit"],
                invest=invest,
                saved_class=label,
                dual_ti_invest=invest
                and all(
                    v[k]["predicted_class"] == "TI_or_TCI"
                    for k in ("primitive", "conventional")
                ),
                max_site_muB=mu,
                low_moment=mu is not None and mu < 0.10,
                has_recovered_3d=bool(set(cell.symbol_set) & RECOVERED),
                valence_balanced=common,
                broad_balance=broad,
                typical_anion=anion,
                primitive_Z=z,
                final_filling=diagnostic_filling(cell),
                **(
                    dict(reference_only=cell.composition.reduced_formula in known)
                    if mp_blind
                    else {}
                ),
                physical_tier=material_tier(label, z % 2),
                energy_per_atom=energy,
                mp_Ed=e["official_hull_eV_per_atom"],
            )
        )
    errors = []
    # 等全部候选加入后再计算联合凸包，避免导出顺序改变竞争相集合。
    for r, key in zip(rows, comps, strict=True):
        signed = lp_distance(joint, key, r["energy_per_atom"])
        dj = joint.distance(key, r["energy_per_atom"])
        dm = lp_distance(mp, key, r["energy_per_atom"])
        errors.append(max(abs(signed - dj), abs(dm - r["mp_Ed"])))
        assert (
            signed >= -EPS and abs(signed - dj) < 1e-5 and abs(dm - r["mp_Ed"]) <= 0.002
        )
        r["self_hull_eV_atom"] = max(0.0, signed)
    return cells, rows, errors


def settle(run):
    """汇总终评结果并写出结算记录。"""
    root = Path(run).resolve()
    contract = read(root / "contract.json")
    expected = contract["limits"]["target_exports"]
    reference = Path(contract["reference"])
    if sha(reference) != contract["hashes"]["reference"]:
        raise ValueError("Novelty reference changed during this run")
    result = read(root / "result.json")
    n = result["total_structures"]
    if not (
        result["settled"]
        and result["completed"]
        and n == expected == result["target_exports"]
    ):
        raise ValueError("Frozen delivery target incomplete")
    return audit_nonempty(
        root, reference, result, mp_blind=contract.get("mp_blind", False),
        no_gap_model=True,
    )


# ===========================================================
#                  Terminal Population Audit
# ===========================================================
def audit_nonempty(root, reference, result, *, mp_blind=False, no_gap_model=True):
    """Audit the entire terminal population after the caller verifies its contract."""
    n = result["total_structures"]
    if n <= 0 or not result["settled"]:
        raise ValueError("Expected a settled nonempty terminal population")
    term = root / "terminal_batch"
    es = read(term / "target_metrics.json")["entries"]
    mapping = read(term / "mapping.json")
    grades = read(term / "investment_report.json")["rows"]
    dual = read(term / "dual_cells.json")
    assert (
        sha(root / "input.json") == sha(term / "inputs.json") == result["input_sha256"]
        and len(es) == n
    )
    phase = read(term / "phase_verification.json")
    assert phase["full_entries"] == 154718 and phase["count"] == n
    ledger = read(root / "dynamic_hull_entries.json")["entries"]
    assert [r["id"] for r in ledger] == [e["candidate_id"] for e in es]
    eligible, _ = target_metrics(
        es, mapping, read(RUNTIME / "configs/structure_rules.json")
    )
    assert all(
        eligible[k] == result[k] for k in ("Y_S", "Y_T", "TSM", "TI_or_TCI", "unknown")
    )
    cells, rows, errors = terminal_rows(
        es, mapping, grades, dual, eligible, reference, mp_blind=mp_blind,
        no_gap_model=no_gap_model,
    )
    strict = [r for r in rows if r["strict"]]
    invest = [r for r in rows if r["invest"]]
    official = dict(
        healthy=n,
        raw=result["raw"],
        formal=result["formal"],
        Y_S=result["Y_S"],
        Y_T=len(strict),
        TSM=sum(r["saved_class"] == "TSM" for r in strict),
        TI_or_TCI=sum(r["saved_class"] == "TI_or_TCI" for r in strict),
        Y_T_invest=len(invest),
        dual_TI_invest=sum(r["dual_ti_invest"] for r in rows),
        wall_seconds=result["wall_seconds"],
        seconds_per_healthy=result["wall_seconds"] / n,
        calls=result["calls"],
        tokens=result["tokens"],
    )
    assert official["Y_T_invest"] == result["Y_T_invest"]
    compliant = [r for r in rows if r["physical_tier"] != "filling_inconsistent_TI"]
    academic = {
        k: layer(v)
        for k, v in (
            ("exports", compliant),
            ("strict", [r for r in compliant if r["strict"]]),
            ("investment", [r for r in compliant if r["invest"]]),
        )
    }
    cohort = [
        r
        for r in compliant
        if r["strict"] and r["low_moment"] and r["self_hull_eV_atom"] <= EPS
    ]
    frozen = read(root / "terminal_framework_gate.json")
    scans = [
        v["lineage"]
        for f in sorted(root.glob("batch_*/menu_prescreen.json"))
        for v in read(f)["scores"].values()
    ]
    attempts = [
        json.loads(line)
        for line in (root / "candidates.jsonl").read_text().splitlines()
    ]
    lineage_summary = register_lineages(
        root,
        dict(
            static=scans,
            formal_raw=[r["prescreen"]["lineage"] for r in attempts],
            terminal=[lineage(c) for c in cells],
        ),
    )
    agree = sum(
        v["primitive"]["predicted_class"] == v["conventional"]["predicted_class"]
        for v in dual
    )
    breakdown = {
        s: {
            k: sum(s in c.symbol_set and ok for c, ok in zip(cells, mask, strict=True))
            for k, mask in (
                ("exports", [True] * n),
                ("low_moment", [r["low_moment"] for r in rows]),
                ("strict_joint_low", [r in cohort for r in rows]),
            )
        }
        for s in sorted(RECOVERED)
    }
    stats = Counter()
    for f in root.glob("batch_*/waterfree.json"):
        stats.update(read(f)["stats"])
    unresolved = sum(r["max_site_muB"] is None for r in rows)
    report = dict(
        official=official,
        academic=academic,
        frameworks=frameworks(cells),
        unresolved_final_moments=unresolved,
        release_eligible=bool(
            result["release_eligible"]
            and frozen["release_eligible"]
            and unresolved == 0
        ),
        final_filling=dict(Counter(r["final_filling"]["status"] for r in rows)),
        pressures=pressure_funnels(rows, cells),
        no_gap_model=True,
        electronic_subtiers_on_strict_joint_low_moment=electronic_subtiers(
            cohort, no_gap_model=True
        ),
        dual_view=dict(agree=agree, total=n, rate=agree / n),
        recovered_elements=breakdown,
        lineage_overlap=lineage_summary,
        admission_stats=dict(stats),
        attempts=dict(Counter(r["admission"] for r in attempts)),
        LP_max_error=max(errors),
        batches=result["batches"],
        terminal_gate=frozen,
    )
    if report["frameworks"]["frozen"]["maximum"] != frozen["max_exports"]:
        raise ValueError("Terminal framework replay mismatch")
    write(root / "waterfree_candidate_audit.json", rows)
    write(root / "waterfree_summary.json", report)
    return report
