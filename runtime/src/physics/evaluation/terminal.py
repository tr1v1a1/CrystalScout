"""Final whole-batch V5, all-entry MP comparison and two-cell topology on the identical saved finals."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from physics.assets import (
    EVALUATOR,
    PPD,
    RUNTIME,
    analyzer,
    auxiliary,
    digest,
    predict_cifs,
    read,
    save,
)
from physics.assets import save as write
from physics.device import compute_device
from physics.diagnostics import condensed, odd
from physics.evaluation.high_confidence import investment
from physics.phase_domain import restricted
from physics.physical_gates import FRAMEWORK_CAP, AnonymousFrameworkTracker
from physics.structures import structure_digest


# ===========================================================
#                          Dual Cells
# ===========================================================
def dual_cells(entries, folder):
    """对同一份 V5 弛豫末态分别评估原胞与惯用胞的拓扑分类。"""
    rows = []
    with TemporaryDirectory(dir=folder) as temp:
        root = Path(temp)
        paths = []
        for i, row in enumerate(entries):
            ref = row["final"]
            raw = read(Path(ref["json"]))
            if (
                digest(Path(ref["cif"])) != ref["cif_sha256"]
                or structure_digest(raw) != ref["sha256"]
                or row["science"]["structure_sha256"] != ref["sha256"]
            ):
                raise ValueError(
                    "Terminal topology input does not match the saved V5 final"
                )
            # 先核对落盘结构的身份，再从该末态构造惯用胞。两种表示共享同一次弛豫。
            conv = analyzer(
                Structure.from_dict(raw)
            ).get_conventional_standard_structure()
            path = root / f"{i}.cif"
            CifWriter(conv, significant_figures=10).write_file(path)
            paths.append((Path(ref["cif"]), path))
            rows.append(dict(id=row["candidate_id"], final_sha256=ref["sha256"]))
        for which, name in enumerate(("primitive", "conventional")):
            inputs = [p[which] for p in paths]
            for row, path, result in zip(
                rows, inputs, predict_cifs(inputs, bool(which)), strict=True
            ):
                if Path(result["path"]) != path or result["status"] != "ok":
                    raise ValueError(
                        f"Incomplete {name} classification for {row['id']}"
                    )
                row[name] = dict(
                    predicted_class=result["predicted_class"],
                    probabilities=result["probabilities"],
                    input_cif_sha256=digest(path),
                )
    save(folder / "dual_cells.json", rows)
    return rows


def full_hull(entries, folder, pack):
    """计算完整参考集下的凸包。"""
    from utils.e_hull_calculator import EHullCalculator

    local = restricted(pack)
    real = EHullCalculator(str(PPD))
    if len(real.ppd_mp.all_entries) != 154718:
        raise ValueError("Wrong full MP reference")
    rows = []
    for row in entries:
        cell = Structure.from_dict(read(Path(row["final"]["json"])))
        energy = row["original_energy_eV_per_atom"] * len(cell)
        args = [dict(structure=cell, energy=energy)]
        full = float(real.get_e_hull(args)[0]["e_hull"])
        subset = float(local.get_e_hull(args)[0]["e_hull"])
        reported = row["official_hull_eV_per_atom"]
        discrepancy = max(abs(full - subset), abs(full - reported))
        if (
            not all(math.isfinite(x) for x in (full, subset, reported))
            or discrepancy > 1e-7
        ):
            raise ValueError(f"Full MP hull disagreement for {row['candidate_id']}")
        rows.append(
            dict(
                id=row["candidate_id"],
                full=full,
                restricted=subset,
                official=reported,
                difference=discrepancy,
            )
        )
    out = dict(
        full_entries=len(real.ppd_mp.all_entries),
        full_sha256=digest(PPD),
        restricted_sha256=digest(pack),
        count=len(rows),
        max_abs_difference_eV_per_atom=max(r["difference"] for r in rows),
        entries=rows,
    )
    save(folder / "phase_verification.json", out)
    return out


def assemble_delivery_input(run, healthy, target):
    """拼装最终交付的结构输入。"""
    if len(healthy) != target:
        raise ValueError("A delivery must contain exactly the requested healthy count")
    cells = [read(Path(item["input_path"])) for item in healthy]
    mapping = []
    for i, (h, cell) in enumerate(zip(healthy, cells, strict=True)):
        if structure_digest(cell) != h["input_sha256"]:
            raise ValueError("Selected input changed")
        mapping.append(
            dict(
                order=i,
                candidate_id=h["id"],
                root_id=h["root"],
                relaxed_sha256=h["input_sha256"],
                formula=Structure.from_dict(cell).composition.reduced_formula,
            )
        )
    source = run / "input.json"
    save(source, cells)
    return source, mapping


def trajectory(run, entries, mapping, rules, totals, inv):
    """Prefix reassessment uses only exported members up to each actual formal attempt."""
    from physics.evaluation.rescore import target_metrics

    rows = [
        json.loads(line) for line in (run / "candidates.jsonl").read_text().splitlines()
    ]
    positions = {}
    formal = 0
    for raw, row in enumerate(rows, 1):
        formal += int(row["formal"])
        if row["formal"]:
            positions[formal] = raw
    admitted = {
        row["candidate_id"]: i
        for i, row in enumerate(rows, 1)
        if row["admission"] == "accepted"
    }
    if set(admitted) != {e["candidate_id"] for e in mapping}:
        raise ValueError("Trajectory cannot bind admission log to terminal input")
    investment_ids = {r["id"] for r in inv["rows"] if r["invest"]}
    checkpoints = sorted(
        {
            0,
            formal,
            *(n for n in range(100, formal + 1, 100)),
            *(n for n in (50, 150, 798) if n <= formal),
        }
    )
    points = []
    for n in checkpoints:
        raw = len(rows) if n == formal else positions.get(n, 0)
        selected = [m for m in mapping if admitted[m["candidate_id"]] <= raw]
        prefix, _ = target_metrics(entries, selected, rules)
        score = len(set(prefix["target_ids"]) & investment_ids)
        previous = points[-1] if points else None
        rate = (
            (prefix["Y_T"] - previous["Y_T"]) / (n - previous["formal"])
            if previous is not None
            else None
        )
        points.append(
            dict(
                formal=n,
                raw=raw,
                healthy=len(selected),
                Y_S=prefix["Y_S"],
                Y_T=prefix["Y_T"],
                TI_or_TCI=prefix["TI_or_TCI"],
                TSM=prefix["TSM"],
                Y_T_invest=score,
                unknown=prefix["unknown"],
                incremental_strict_per_formal=rate,
            )
        )
    if (
        points[-1]["Y_T"] != totals["Y_T"]
        or points[-1]["Y_T_invest"] != inv["Y_T_invest"]
    ):
        raise ValueError("Prefix settlement differs from whole-batch counts")
    save(
        run / "trajectory_1000.json",
        dict(
            points=points,
            formal_recorded=formal,
            raw_recorded=len(rows),
            endpoints={
                str(n): next((p for p in points if p["formal"] == n), None)
                for n in (200, 798, 1000)
            },
            scope="Same V5 finals, re-deduplicated in each causal formal prefix",
        ),
    )


# ===========================================================
#                     Terminal Evaluation
# ===========================================================
def terminal(run, state, limits, reference, started, reason="healthy_target", *, full_reference=False):
    """执行终评并整理交付结果。"""
    import torch

    from memory.campaign_state import HealthyGate, root_protection, stop_counts
    from physics.evaluation import v5 as aligned_score_worker
    from physics.evaluation.rescore import target_metrics

    begin = time.monotonic()
    torch.set_num_threads(1)
    healthy = state["healthy"]
    n = len(healthy)
    if n > limits.target_exports or (
        (reason == "healthy_target") != (n == limits.target_exports)
    ):
        raise ValueError("Budget stop and delivery size disagree")
    source, mapping = assemble_delivery_input(run, healthy, n)
    roots = root_protection(state)
    counts = stop_counts(roots)
    save(run / "root_protection.json", dict(roots=roots, counts=counts))
    if not n:
        out = dict(
            completed=False,
            settled=True,
            target_exports=limits.target_exports,
            stop_reason=reason,
            total_structures=0,
            input_sha256=digest(source),
            original_v5=None,
            unknown=0,
            Y_S=0,
            Y_T=0,
            Y_T_invest=0,
            TSM=0,
            TI_or_TCI=0,
            root_stops=counts,
            full_hull_count=0,
            dual_cell_count=0,
            calls=state["calls"],
            tokens=state["tokens"],
            token_upper=state["token_upper"],
            unknown_usage=state["unknown_usage"],
            raw=state["raw"],
            formal=state["formal"],
            wall_seconds=time.time() - started,
            settlement_seconds=time.monotonic() - begin,
        )
        save(run / "result.json", out)
        (run / "settlement_summary.md").write_text(
            f"# Empty delivery\n\nStop reason {reason}. Original V5 had no inputs.\n"
        )
        return out
    folder = run / "terminal_batch"
    if folder.exists() and not (folder / "comparison.json").exists():
        folder.rename(run / f"terminal_interrupted_{time.time_ns()}")
    if not folder.exists():
        folder.mkdir()
        shutil.copyfile(source, folder / "inputs.json")
        save(folder / "mapping.json", mapping)
    if (
        digest(source) != digest(folder / "inputs.json")
        or read(folder / "mapping.json") != mapping
    ):
        raise ValueError("Terminal inputs diverged from final delivery")
    pack = auxiliary("phase76.pkl.gz")
    sys.path.insert(0, str(EVALUATOR))
    from utils import stability_calculator

    def phase(path):
        """查询指定组成的相图数据。"""
        if Path(path).resolve() != PPD.resolve():
            raise ValueError("Unexpected original V5 phase path")
        return restricted(pack)

    if (folder / "comparison.json").is_file():
        result = read(folder / "comparison.json")
    elif full_reference:
        # Match the independent V5 evaluation path, including floating point order.
        result = aligned_score_worker.run_score(
            folder, target=True, reference=reference, device=compute_device()
        )
    else:
        with patch.object(stability_calculator, "EHullCalculator", phase):
            result = aligned_score_worker.run_score(
                folder, target=True, reference=reference, device=compute_device()
            )
    entries = result["entries"]
    original = read(folder / "results.json")
    official = result["official"]
    if (
        original["novelty"]["total_structures"] != n
        or official["read"] != n
        or len(entries) != n
        or official["unknown"]
        or result["xbert"]["unknown"]
    ):
        raise ValueError("Original batch contains invalid or unknown outputs")
    gate = HealthyGate()
    for h, row in zip(healthy, entries, strict=True):
        if (
            h["id"] != row["candidate_id"]
            or h["input_sha256"] != row["relaxed_sha256"]
            or row["official_valid"] is not True
        ):
            raise ValueError("Terminal order or validity mismatch")
        gate_item = dict(h, final_path=row["final"]["json"])
        if gate.decide(dict(status="pass", entry=row), gate_item, 1) != "accepted":
            raise ValueError("Terminal batch contains newly duplicate finals")
    rules = read(RUNTIME / "configs/structure_rules.json")
    totals, detailed = target_metrics(entries, mapping, rules)
    if totals["unknown"]:
        raise ValueError("Unresolved terminal target labels")
    paired = dual_cells(entries, folder)
    inv = investment(entries, totals["target_ids"])
    if inv["unknown"]:
        raise ValueError("Unresolved investment labels")
    for i, pair in zip(inv["rows"], paired, strict=True):
        if i["strict"] and any(
            i[v] != pair[v]["predicted_class"] for v in ("primitive", "conventional")
        ):
            raise ValueError("Investment and dual-cell labels disagree")
    save(folder / "target_metrics.json", dict(totals=totals, entries=detailed))
    save(folder / "investment_report.json", inv)
    phase_report = full_hull(entries, folder, pack)
    trajectory(run, entries, mapping, rules, totals, inv)
    out = dict(
        completed=n == limits.target_exports,
        settled=True,
        stop_reason=reason,
        target_exports=limits.target_exports,
        root_stops=counts,
        total_structures=n,
        unknown=0,
        **{k: totals[k] for k in ("Y_S", "Y_T", "TSM", "TI_or_TCI")},
        Y_T_invest=inv["Y_T_invest"],
        input_sha256=digest(source),
        full_hull_count=phase_report["count"],
        full_hull_max_abs_eV_per_atom=phase_report["max_abs_difference_eV_per_atom"],
        dual_cell_count=len(paired),
        original_v5="terminal_batch/results.json",
        calls=state["calls"],
        tokens=state["tokens"],
        token_upper=state["token_upper"],
        unknown_usage=state["unknown_usage"],
        raw=state["raw"],
        formal=state["formal"],
        batches=state["batch"],
        wall_seconds=time.time() - started,
        settlement_seconds=time.monotonic() - begin,
    )
    summary = (
        f"# Crystal delivery settlement\n\n{len(entries)} healthy structures. Original V5 ordinary S.U.N. "
        f"{out['Y_S']}, strict topological S.U.N. {out['Y_T']}, investment grade {out['Y_T_invest']}.\n\n"
        f"Raw proposals {out['raw']}, formal relaxations {out['formal']}, API requests {out['calls']}, "
        f"reported tokens {out['tokens']}. Full MP comparison and both XBERT cell views cover all {n} finals.\n\n"
        f"Stop reason {reason}. Roots with 12 empty releases {counts['yield_stopped']}, "
        f"disabled by V5 failures {counts['collapse_disabled']}, at export allowance {counts['quota_full']}.\n"
    )
    (run / "settlement_summary.md").write_text(summary)
    save(run / "result.json", out)
    return out


# ===========================================================
#                 Terminal Consistency Checks
# ===========================================================
def verify_terminal(run, state, limits, reference, started, reason, *, full_reference=False):
    """核对终评输出的一致性。"""
    out = terminal(run, state, limits, reference, started, reason, full_reference=full_reference)
    tracker = AnonymousFrameworkTracker()
    entries = (
        read(run / "terminal_batch/target_metrics.json")["entries"]
        if out["total_structures"]
        else []
    )
    blown = []
    odd_ti = []
    for row, item in zip(entries, state["healthy"], strict=True):
        cell = Structure.from_dict(read(row["final"]["json"]))
        if not condensed(cell) or not condensed(
            Structure.from_dict(read(item["input_path"]))
        ):
            blown.append(row["candidate_id"])
        if (
            row["target_hit"]
            and row["topology"]["predicted_class"] == "TI_or_TCI"
            and odd(cell)
        ):
            odd_ti.append(row["candidate_id"])
        tracker.add(Structure.from_dict(read(row["final"]["json"])))
    maximum = max(tracker.counts.values(), default=0)
    ok = bool(
        out["completed"]
        and out["total_structures"] == limits.target_exports
        and maximum <= FRAMEWORK_CAP
        and not odd_ti
        and not blown
    )
    write(
        run / "terminal_framework_gate.json",
        dict(
            n=out["total_structures"],
            clusters=len(tracker.counts),
            max_exports=maximum,
            odd_electron_saved_strict_ti=len(odd_ti),
            odd_ids=odd_ti,
            exploded_ids=blown,
            cap=FRAMEWORK_CAP,
            terminal_within_online_cap=maximum <= FRAMEWORK_CAP,
            release_eligible=ok,
        ),
    )
    return dict(out, release_eligible=ok)
