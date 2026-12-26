"""Same-final-state development yield, reference novelty and explicit attempt accounting."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import json
from collections import defaultdict

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

from physics.assets import CSV as REFERENCE
from physics.structures import load_structure


# ===========================================================
#                       Reference Index
# ===========================================================
def reference_index():
    """Load all 5000 verified reference geometries into the official formula buckets."""
    refs, count = defaultdict(list), 0
    with REFERENCE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cell = Structure.from_dict(json.loads(row["structure"]))
            refs[cell.composition.reduced_formula].append((row["mbid"], cell))
            count += 1
    if count != 5000:
        raise ValueError("Incomplete novelty reference")
    return refs


def reference_novelty(row, refs):
    """Check composition and structure on the saved final state, preserving unknown failures.

    Uses the same formula buckets and pymatgen StructureMatcher defaults as the fixed
    V5 calculate_structural_novelty, without calling its relaxation/stability evaluator.
    """
    if not row.get("relaxed") or refs is None:
        return {
            "status": "unavailable",
            "composition_novel": None,
            "structure_novel": None,
        }
    cell = load_structure(row["relaxed"])
    formula = cell.composition.reduced_formula
    matches, checked = [], 0
    matcher = StructureMatcher()
    for identifier, reference in refs.get(formula, []):
        checked += 1
        if matcher.fit(cell, reference):
            matches.append(identifier)
    return {
        "status": "ok",
        "structure_sha256": row["relaxed"]["sha256"],
        "composition_novel": formula not in refs,
        "structure_novel": not matches,
        "reference_matches": matches,
        "comparisons": checked,
        "reference_rows": 5000,
        "reference_file": REFERENCE.name,
        "matcher": matcher.as_dict(),
        "scope": "online saved geometry; not official re-relaxed SUN",
    }
