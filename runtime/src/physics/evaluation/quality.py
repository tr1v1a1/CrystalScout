"""逐候选质量、同末态新颖性与目标集合；unknown不当作trivial，不停止其他候选。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import math
import time
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from physics.evaluation.capture import native
from physics.evaluation.metrics import reference_novelty
from physics.structures import load_structure, write_json


# ===========================================================
#                        Quality Checks
# ===========================================================
def quality_checks(row, prediction):
    """Keep original generalized and extra Cartesian force gates separate at unchanged 0.1."""
    fmax = float(np.linalg.norm(prediction["f"], axis=1).max())
    energy = float(prediction["e"])
    trace = row["optimizer"]
    checks = {
        "original_valid": bool(row["official_valid"]),
        "original_generalized_force": bool(trace and trace["filtered_fmax"] < 0.1),
        "cartesian_force": bool(math.isfinite(fmax) and fmax < 0.1),
        "same_final_energy_binding": abs(energy - row["original_energy_eV_per_atom"])
        <= 1e-5,
    }
    return checks, {
        "energy_eV_per_atom": energy,
        "atomic_fmax_eV_per_A": fmax,
        "forces_eV_per_A": np.asarray(prediction["f"]).tolist(),
        "stress_GPa": np.asarray(prediction["s"]).tolist(),
        "hull_eV_per_atom": row["official_hull_eV_per_atom"],
        "structure_sha256": row["final"]["sha256"],
    }


def validate_final(row, model, refs, folder, reference_name=None, reference_count=5000):
    """Static check and reference novelty use only this exact saved evaluation final."""
    row.update(
        quality_passed=None, quality_checks=None, science=None, reference_novelty=None
    )
    if row["status"] != "available":
        return
    started = time.perf_counter()
    cell = load_structure(row["final"])
    with (folder / "static.log").open("x") as log, redirect_stdout(
        log
    ), redirect_stderr(log):
        prediction = model.predict_structure(cell)
    write_json(folder / "static_prediction.json", native(prediction))
    checks, science = quality_checks(row, prediction)
    if not checks["same_final_energy_binding"]:
        raise ValueError("Systemic saved-state energy/identity mismatch")
    novelty = reference_novelty({"relaxed": row["final"]}, refs)
    if reference_name is not None:
        novelty.update(reference_file=reference_name, reference_rows=reference_count)
    novelty["scope"] = "same actual original V5 evaluation final"
    row.update(
        quality_passed=all(checks.values()),
        quality_checks=checks,
        science=science,
        reference_novelty=novelty,
        static_seconds=time.perf_counter() - started,
        static_checks=1,
    )


def target_eligibility(row):
    """Return strict eligibility/unknown and a separate metastable-parent diagnostic, never soft reward."""
    top = row.get("topology") or {}
    nov = row.get("reference_novelty") or {}
    known = (
        row.get("quality_passed") is not None
        and top.get("status") == "ok"
        and nov.get("status") == "ok"
    )
    if not known:
        return None, None
    sha = row["final"]["sha256"]
    assert (
        sha
        == row["science"]["structure_sha256"]
        == top["structure_sha256"]
        == nov["structure_sha256"]
    )
    nontrivial = top["predicted_class"] in {"TI_or_TCI", "TSM"}
    suitable = (
        row["quality_passed"]
        and nov["composition_novel"]
        and nov["structure_novel"]
        and nontrivial
    )
    hull = row["science"]["hull_eV_per_atom"]
    return bool(suitable and hull < 0), bool(suitable and 0 <= hull < 0.1)


def award_targets(rows, representatives, matcher, joint_hits, seen_inputs):
    """Count new target-set representatives in frozen order; matcher only removes duplicate rewards."""
    reward = 0
    for row in rows:
        key = row["relaxed_sha256"]
        if key in seen_inputs:
            raise ValueError("Repeated exact evaluation input")
        seen_inputs.add(key)
        eligible, potential = target_eligibility(row)
        row.update(
            target_eligible=eligible,
            potential_parent=potential,
            target_duplicate_of=None,
            target_hit=eligible,
        )
        if eligible:
            cell = load_structure(row["final"])
            previous = next(
                (
                    r
                    for r, c in representatives
                    if c.composition == cell.composition and matcher.fit(cell, c)
                ),
                None,
            )
            row["target_duplicate_of"] = previous["candidate_id"] if previous else None
            row["target_hit"] = previous is None
            if previous is None:
                representatives.append((row, cell))
                joint_hits[row["root_id"]] += 1
                reward += 1
    return reward
