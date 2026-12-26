"""按行记录全部官方晶体的结构画像与两种官方 XBERT 输入。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import defaultdict

from physics.assets import RUNTIME, analyzer, read


# ===========================================================
#                         Run Profile
# ===========================================================
def describe(cell, row, *, substitutions=None):
    """计算匿名 Wyckoff 装饰、原胞大小及几何元数据。"""
    if substitutions is None:
        substitutions = SUBSTITUTIONS
    symmetry = analyzer(cell)
    primitive = symmetry.get_primitive_standard_structure()
    conv = symmetry.get_conventional_standard_structure()
    eq = analyzer(conv).get_symmetrized_structure()
    decorations = defaultdict(list)
    for indices, label in zip(eq.equivalent_indices, eq.wyckoff_symbols, strict=True):
        decorations[conv[indices[0]].species_string].append(label)
    groups = sorted("+".join(sorted(values)) for values in decorations.values())
    symbols = sorted(cell.composition.elements, key=lambda e: e.symbol)
    row.update(
        chemsys=cell.composition.chemical_system,
        formula=cell.composition.reduced_formula,
        anonymous_formula=cell.composition.anonymized_formula,
        element_groups={e.symbol: e.group for e in symbols},
        n_atoms=len(cell),
        primitive_atoms=len(primitive),
        conventional_atoms=len(conv),
        volume_A3=cell.volume,
        volume_per_atom_A3=cell.volume / len(cell),
        sg=symmetry.get_space_group_number(),
        sg_symbol=symmetry.get_space_group_symbol(),
        prototype=f"{symmetry.get_space_group_number()}:" + "|".join(groups),
        orbit_count=len(eq.equivalent_indices),
        substitutable_orbits=sum(
            bool(substitutions.get(conv[idx[0]].specie.symbol))
            for idx in eq.equivalent_indices
        ),
    )
    return conv


SUBSTITUTIONS = read(RUNTIME / "configs/structure_rules.json")["substitutions"]
