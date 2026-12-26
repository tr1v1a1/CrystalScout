"""Additional delivery metric on the same ordered representatives as strict V5."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from pymatgen.io.cif import CifWriter

from physics.assets import analyzer, digest, predict_cifs
from physics.structures import load_structure


# ===========================================================
#                 Configuration and Constants
# ===========================================================
POS = {"TSM", "TI_or_TCI"}


# ===========================================================
#                          Investment
# ===========================================================
def investment(entries, strict_ids):
    """根据末态能量、力和双胞预测判定加严候选。"""
    strict = set(strict_ids)
    if not strict <= {r["candidate_id"] for r in entries}:
        raise ValueError("Missing strict representative")
    rows = []
    with TemporaryDirectory() as tmp:
        paths = []
        for i, e in enumerate(entries):
            f = e["final"]
            if (
                digest(Path(f["cif"])) != f["cif_sha256"]
                or e["science"]["structure_sha256"] != f["sha256"]
            ):
                raise ValueError("Final geometry mismatch")
            row = dict(
                id=e["candidate_id"],
                root=e["root_id"],
                final_sha256=f["sha256"],
                strict=e["candidate_id"] in strict,
                Ed=e["official_hull_eV_per_atom"],
                Fmax=e["science"]["atomic_fmax_eV_per_A"],
            )
            rows.append(row)
            if row["strict"]:
                conv = analyzer(load_structure(f)).get_conventional_standard_structure()
                dest = Path(tmp) / f"{i}.cif"
                CifWriter(conv, significant_figures=10).write_file(dest)
                paths.append((row, Path(f["cif"]), dest))
        for j, label in [(1, "primitive"), (2, "conventional")]:
            inputs = [v[j] for v in paths]
            for (r, _, _), p in zip(paths, predict_cifs(inputs, j == 2), strict=True):
                r[label] = p["predicted_class"] if p["status"] == "ok" else None
                if j == 2:
                    r["P_topo"] = (
                        1 - p["probabilities"]["trivial"]
                        if p["status"] == "ok"
                        else None
                    )
    for r in rows:
        r["invest"] = False
        if r["strict"] and r["Ed"] <= -0.025 and r["Fmax"] <= 0.05:
            if None in (r["primitive"], r["conventional"], r["P_topo"]):
                r["invest"] = None
            else:
                r["invest"] = (
                    r["primitive"] in POS
                    and r["conventional"] in POS
                    and r["P_topo"] >= 0.8
                )
    return dict(
        Y_T=len(strict),
        Y_T_invest=sum(r["invest"] is True for r in rows),
        unknown=sum(r["invest"] is None for r in rows),
        rows=rows,
    )


def warm_investment(entries, strict_ids):
    """为搜索中的加严候选判断准备所需数据。"""
    strict = set(strict_ids)
    rows = []
    for e in entries:
        dual = e["dual"]
        if dual["id"] != e["id"] or dual["final_sha256"] != e["final"]["sha256"]:
            raise ValueError("Investment feedback belongs to a different final")
        r = dict(
            id=e["id"],
            root=e["root_id"],
            final_sha256=dual["final_sha256"],
            strict=e["id"] in strict,
            Ed=e["official_hull_eV_per_atom"],
            Fmax=e["science"]["atomic_fmax_eV_per_A"],
        )
        r["primitive"] = dual["primitive"]["predicted_class"]
        r["conventional"] = dual["conventional"]["predicted_class"]
        r["P_topo"] = 1 - dual["conventional"]["probabilities"]["trivial"]
        r["invest"] = bool(
            r["strict"]
            and r["Ed"] <= -0.025
            and r["Fmax"] <= 0.05
            and r["P_topo"] >= 0.8
            and all(r[k] in ("TSM", "TI_or_TCI") for k in ("primitive", "conventional"))
        )
        rows.append(r)
    return dict(
        Y_T=len(strict), Y_T_invest=sum(r["invest"] for r in rows), unknown=0, rows=rows
    )
