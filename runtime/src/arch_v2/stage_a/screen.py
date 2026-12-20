"""One EFSM forward and separate conventional-cell classification of survivors."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from arch_v2 import element_tiers as tiers
from arch_v2 import physics_worker as physics
from arch_v2.assets import analyzer
from arch_v2.stage_a.common import moments
from structure_utils import structure_digest

from .gap_head import features


# ===========================================================
#             Static Energy and Topology Screening
# ===========================================================
def screen(science, requests, folder, *, no_gap_model=True):
    """对候选结构执行物理预筛。"""
    from arch_v2 import assets

    allowed = set(tiers.get_tier(tiers.TIER2).allowed_elements)
    pending = []
    scores = {}
    for i, item in enumerate(requests):
        cell = Structure.from_dict(item["structure"])
        key = item["hash"]
        assert (
            structure_digest(item["structure"]) == key
            and set(cell.symbol_set) <= allowed
        )
        try:
            out, mu = moments(science.generation, cell)
            energy = float(out["e"])
            if not np.isfinite(energy):
                raise ValueError("Nonfinite energy")
            if mu >= 0.10:
                scores[key] = dict(
                    status="reject_magnetic_moment",
                    max_site_muB=mu,
                    static_energy_per_atom=energy,
                )
                continue
            ed = float(
                science.phase.get_e_hull(
                    [dict(structure=cell, energy=energy * len(cell))]
                )[0]["e_hull"]
            )
            if not np.isfinite(ed):
                raise ValueError("Nonfinite hull")
        except (ValueError, RuntimeError, FloatingPointError) as e:
            scores[key] = dict(status="failed_energy", error_type=type(e).__name__)
            continue
        scores[key] = dict(
            physics.classify_screen(ed, None),
            max_site_muB=mu,
            static_energy_per_atom=energy,
        )
        if ed > 0.20:
            continue
        try:
            sym = analyzer(cell)
            vec = features(cell, sym.get_symmetry_dataset())
            path = folder / f"menu_{i}.cif"
            CifWriter(
                sym.get_conventional_standard_structure(), significant_figures=10
            ).write_file(path)
            pending.append((key, path, ed, vec))
        except (RuntimeError, ValueError):
            scores[key]["status"] = "failed_symmetry"
    if pending:
        preds = assets.predict_cifs([v[1] for v in pending], True)
        for (key, path, ed, vec), pred in zip(pending, preds, strict=True):
            assert path == Path(pred["path"])
            row = scores[key]
            row.update(
                physics.classify_screen(ed, pred),
                valence_balanced=bool(vec[-9]),
                broad_balance=bool(vec[-8]),
                anion=bool(vec[25]),
                odd_primitive=bool(vec[-7]),
            )
            if row.get("xbert_class") == "TI_or_TCI" and row["odd_primitive"]:
                row["status"] = "reject_odd_electron_ti"
    from .diagnostics import lineage

    for item in requests:
        scores[item["hash"]]["lineage"] = lineage(
            Structure.from_dict(item["structure"])
        )
    return scores
