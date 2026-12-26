"""Nonmagnetic geometry of ordered edits. Never modify a reference or a V5 record."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import defaultdict
from math import isfinite

import numpy as np
import spglib
from ase.data import covalent_radii
from pymatgen.core import Lattice, Structure


# ===========================================================
#                 Configuration and Constants
# ===========================================================
TOLERANCES = (0.10, 0.01, 0.20)
MAX_VOLUME = 38.0  # Å³/atom, before scaling. Legacy menus keep their own limit.


# ===========================================================
#             Edit Validation and Cell Preparation
# ===========================================================
def check_edit(cell, allowed_elements):
    """Validate a full-library edit without changing the registered delivery rules."""
    from physics.operators import GEOMETRY, LIMITS
    from physics.structures import validate_geometry

    limits = dict(
        LIMITS, allowed_elements=allowed_elements, max_volume_per_atom=MAX_VOLUME
    )
    return validate_geometry(cell, limits, GEOMETRY)


def editing_copy(cell):
    """构造用于编辑的独立晶胞副本。"""
    clean = cell.copy()
    if "magmom" in clean.site_properties:
        clean.remove_site_property("magmom")
    return clean


# ===========================================================
#           Symmetry Resolution and Equivalent Sites
# ===========================================================
def dataset(cell, tol):
    """计算指定容差下的空间群数据。"""
    return spglib.get_symmetry_dataset(
        (cell.lattice.matrix, cell.frac_coords, cell.atomic_numbers),
        symprec=tol,
        angle_tolerance=5,
    )


def resolve(cell, *, tolerances=TOLERANCES, lookup=dataset):
    """按容差顺序寻找元素一致的等价原子分组。"""
    for tol in tolerances:
        try:
            ds = lookup(cell, tol)
        except (RuntimeError, ValueError, spglib.SpglibError):
            continue
        if ds is None or len(ds.equivalent_atoms) != len(cell):
            continue
        groups = defaultdict(list)
        for i, rep in enumerate(ds.equivalent_atoms):
            groups[int(rep)].append(i)
        # 同一对称轨道只允许一种元素，且代表位点必须属于该轨道。
        if all(
            k in g and len({cell[i].specie.symbol for i in g}) == 1
            for k, g in groups.items()
        ):
            return [tuple(g) for g in groups.values()], tol, ds
    return [(i,) for i in range(len(cell))], None, None


def groups_for(cell, *, lookup=dataset):
    """返回等价位点、解析容差和空间群编号。"""
    groups, tol, ds = resolve(cell, lookup=lookup)
    return groups, tol, None if ds is None else int(ds.number)


# ===========================================================
#                      Inversion Symmetry
# ===========================================================
def inversion_sites(cell, ds, tol):
    """在周期边界下识别反演不变的位点。"""
    if ds is None:
        raise ValueError("Unresolved sites")
    mask = np.zeros(len(cell), dtype=bool)
    for t in ds.translations[
        np.all(ds.rotations == -np.eye(3, dtype=int), axis=(1, 2))
    ]:
        # 反演不变要求 t - 2r 为晶格平移，残差需换到笛卡尔坐标再比较。
        delta = t - 2 * cell.frac_coords
        mask |= (
            np.linalg.norm((delta - np.rint(delta)) @ cell.lattice.matrix, axis=1)
            <= tol + 1e-9
        )
    return tuple(mask.tolist())


def view(cell):
    """获取晶胞的可观测特征。"""
    from physics.crystal_primitives import crystal_view

    return crystal_view(cell)


# ===========================================================
#                      Lattice Prescaling
# ===========================================================
def scale_structure(cell: Structure, scale: float) -> Structure:
    """Scale lattice vectors while preserving fractions, site order and metadata."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Linear scale must be positive and finite")
    result = cell.copy()
    if abs(scale - 1.0) >= 1e-6:
        result.lattice = Lattice(cell.lattice.matrix * scale, pbc=cell.lattice.pbc)
    return result


def compute_prescale(
    parent: Structure, child: Structure, lo: float = 0.94, hi: float = 1.06
) -> float:
    """Use only the immediate parent and edit. Test the proposal and five halvings."""
    from physics import operators

    if not (isfinite(lo) and isfinite(hi) and 0 < lo <= 1 <= hi):
        raise ValueError("Scale bounds must be finite, positive and contain one")

    def volume_proxy(cell):
        """估算编辑后的体积变化。"""
        return sum(float(covalent_radii[s.specie.Z]) ** 3 for s in cell)

    # 由共价半径立方和估算体积比，取立方根转换为等向晶格缩放，几何不合格时向原尺度回退。
    ratio = volume_proxy(child) / volume_proxy(parent)
    scale = min(hi, max(lo, ratio ** (1.0 / 3.0)))
    ceiling = max(30.0, child.volume / len(child) * 1.001)
    for _ in range(6):
        if abs(scale - 1.0) < 1e-6:
            break
        trial = scale_structure(child, scale)
        if 5.0 <= trial.volume / len(trial) <= ceiling and operators.legal(trial):
            return scale
        scale = (1.0 + scale) / 2.0
    return 1.0
