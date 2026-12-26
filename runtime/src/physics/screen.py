"""One EFSM forward and separate conventional-cell classification of survivors."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter

from physics import element_domain as tiers
from physics import worker as physics
from physics.assets import analyzer
from physics.common import moments
from physics.descriptors import features
from physics.edit_policy import active_flags
from physics.filling import ti_filling_consistent
from physics.structures import structure_digest


# ===========================================================
#             Static Energy and Topology Screening
# ===========================================================
def screen(science, requests, folder, *, no_gap_model=True):
    """对候选结构执行物理预筛。"""
    from physics import assets

    flags = active_flags()
    allowed = set(tiers.get_tier(tiers.TIER2).allowed_elements)
    pending = []
    scores = {}
    cells = {}
    for i, item in enumerate(requests):
        cell = Structure.from_dict(item["structure"])
        key = item["hash"]
        cells[key] = cell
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
            if item.get("edit_geometry"):
                from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

                from physics.edit_geometry import editing_copy, resolve

                cell = editing_copy(cell)
                _, tol, dataset = resolve(cell)
                if dataset is None:
                    raise ValueError("Unresolved geometry")
                sym = SpacegroupAnalyzer(cell, symprec=tol, angle_tolerance=5)
            else:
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
            # 价态平衡是诊断量。只有异价协同替位在生成阶段显式要求两条轨道电荷补偿。
            row.update(
                physics.classify_screen(ed, pred),
                valence_balanced=bool(vec[-9]),
                broad_balance=bool(vec[-8]),
                anion=bool(vec[25]),
                odd_primitive=bool(vec[-7]),
            )
            if row.get("xbert_class") == "TI_or_TCI":
                # 空间群填充约束只用于绝缘体通道，不能据此排除半金属。
                if "p4" in flags:
                    try:
                        bad_filling = not ti_filling_consistent(cells[key])
                    except ValueError:
                        bad_filling = row["odd_primitive"]
                else:
                    bad_filling = row["odd_primitive"]
                # 填充不相容时淘汰该绝缘体候选，避免把奇电子填充计入绝缘体。
                if bad_filling:
                    row["status"] = "reject_odd_electron_ti"
    from physics.diagnostics import lineage

    for item in requests:
        try:
            scores[item["hash"]]["lineage"] = lineage(
                Structure.from_dict(item["structure"])
            )
        except (RuntimeError, ValueError):
            if not item.get("edit_geometry"):
                raise
            scores[item["hash"]].update(
                status="failed_symmetry",
                lineage=dict(chemsys="unknown", prototype="unknown"),
            )
    return scores
