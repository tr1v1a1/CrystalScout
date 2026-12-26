"""Load an external root panel and the novelty scope for a generation run."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import math

import numpy as np
from pymatgen.core import Structure

from physics.assets import CSV, RUNTIME, csv_rows, digest, read
from physics.common import DATA
from physics.element_domain import TIER2, get_tier
from physics.profile import describe


# ===========================================================
#                     Load External Seeds
# ===========================================================
def load_external_seeds(path):
    """载入并校验外部种子结构。"""
    if path.suffix.lower() == ".csv":
        rows = csv_rows(path)
    elif path.suffix.lower() == ".json":
        rows = read(path)
        if isinstance(rows, dict):
            rows = rows.get("seeds")
        if not isinstance(rows, list):
            raise ValueError("Seed JSON must be an array or contain a seeds array")
    else:
        raise ValueError("Seed file must be CSV or JSON")

    tier = get_tier(TIER2)
    allowed = set(tier.allowed_elements)
    seeds, used = [], set()
    next_id = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            raw = row.get("structure", row)
            cell = Structure.from_dict(json.loads(raw) if isinstance(raw, str) else raw)
            if not len(cell) or not all(cell.lattice.pbc) or not cell.is_ordered:
                continue
            if (
                not set(cell.symbol_set) <= allowed
                or not np.isfinite(cell.frac_coords).all()
            ):
                continue
            if not math.isfinite(cell.volume) or cell.volume <= 0:
                continue
            profile = {}
            describe(cell, profile, substitutions=tier.substitutions)
            if not profile["substitutable_orbits"]:
                continue
            energy = float(row.get("e_hull_distance") or 0.0)
            if not math.isfinite(energy):
                continue
        except (
            AttributeError,
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            RuntimeError,
            ArithmeticError,
        ):
            continue
        supplied = row.get("mbid")
        if supplied is None or not str(supplied).strip():
            supplied = row.get("id")
        base = str(supplied).strip() if supplied is not None else ""
        if not base:
            base = f"seed_{next_id:04d}"
            next_id += 1
        ident, suffix = base, 2
        while ident in used:
            ident = f"{base}_{suffix}"
            suffix += 1
        used.add(ident)
        seeds.append(
            dict(
                id=ident,
                structure=cell.as_dict(),
                prototype=profile["prototype"],
                sg=profile["sg"],
                chemsys=profile["chemsys"],
                orbits=profile["substitutable_orbits"],
                e_hull_distance=energy,
            )
        )
    print(
        f"External seeds: {len(rows)} records, {len(seeds)} usable in the 62-element domain.",
        flush=True,
    )
    if not seeds:
        raise ValueError(
            "No usable external seeds: require ordered 3D structures with a substitutable orbit in the 62-element domain"
        )
    return seeds


def reference_scope(reference):
    """Terminal novelty audit only. Search uses the MP composition index."""
    if reference.samefile(CSV) or digest(reference) == digest(CSV):
        return (
            set(read(DATA / "excluded_formulas.json")),
            read(RUNTIME / "resources/manifest.json")["reference_csv_rows"],
        )
    from physics.evaluation.v5 import external_reference

    cells, buckets = external_reference(reference)
    return set(buckets), len(cells)
