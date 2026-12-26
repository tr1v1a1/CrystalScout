"""Public observables of the parent and the unscaled edited cell only."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import math
import warnings
from collections import Counter
from functools import lru_cache

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from pymatgen.core import Element

from physics.edit_geometry import inversion_sites, resolve
from physics.filling import WATANABE_MULT
from physics.periodic import bonds, minimum_ratio
from physics.periodic import first_shell as first_shell
from physics.periodic import periodic_ranks as periodic_ranks


# ===========================================================
#                 Configuration and Constants
# ===========================================================
SYSTEMS = (
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)
TRANSITION = frozenset((*range(21, 30), *range(39, 48), *range(72, 80)))
NETWORK = frozenset("Si Ge Sn P As Sb Bi S Se Te".split())
GUEST = frozenset(
    "Li Na K Rb Cs Be Mg Ca Sr Ba Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()
)


# ===========================================================
#          Element Properties and Structure Features
# ===========================================================
@lru_cache(maxsize=118)
def _element(z):
    """查询元素对象。"""
    e = Element.from_Z(z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x = float(e.X)
    return dict(
        Z=z,
        symbol=e.symbol,
        group=int(e.group),
        row=int(e.row),
        radius=float(covalent_radii[z]),
        X=x if math.isfinite(x) else None,
        common_ox=tuple(int(q) for q in e.common_oxidation_states),
        is_tm=z in TRANSITION,
        is_main_group=e.group in (1, 2, 13, 14, 15, 16, 17, 18),
        is_p_network=e.symbol in NETWORK,
        is_guest=e.symbol in GUEST,
    )


def el_info(z_or_symbol):
    """提取元素的物理属性。"""
    z = atomic_numbers[z_or_symbol] if isinstance(z_or_symbol, str) else z_or_symbol
    if type(z) is not int or not 1 <= z <= 118:
        raise ValueError("Expected a chemical symbol or Z")
    return _element(z).copy()


def periodic_bonds(cell_view, factor=1.35, sites=None):
    """枚举考虑晶胞周期边界的键。"""
    return bonds(cell_view, el_info, factor, sites)


def min_pair_ratio(cell_view, sites_a=None, sites_b=None):
    """计算原子对的最小归一化距离。"""
    return minimum_ratio(cell_view, el_info, sites_a, sites_b)


def crystal_view(cell):
    """提取晶体的几何和对称性信息。"""
    if not cell.is_ordered or not all(cell.lattice.pbc):
        raise ValueError("Ordered periodic crystals required")
    _, tol, sym = resolve(cell)
    if sym is None:
        raise ValueError("Missing geometric view")
    sg = int(sym.number)
    system = SYSTEMS[sum(sg > n for n in (2, 15, 74, 142, 167, 194))]
    z = tuple(map(int, cell.atomic_numbers))
    primitive = dict(zip(sym.mapping_to_primitive, z))
    orbits = sym.crystallographic_orbits
    mapping = dict(zip(sym.mapping_to_primitive, orbits))
    counts = Counter(mapping[i] for i in sym.std_mapping_to_primitive)
    translations = sym.translations[
        np.all(sym.rotations == -np.eye(3, dtype=int), axis=(1, 2))
    ]
    return dict(
        num_sites=len(cell),
        volume=float(cell.volume),
        volume_per_atom=float(cell.volume / len(cell)),
        lattice=cell.lattice.matrix.tolist(),
        abc=tuple(map(float, cell.lattice.abc)),
        angles=tuple(map(float, cell.lattice.angles)),
        conv_abc=tuple(map(float, np.linalg.norm(sym.std_lattice, axis=1))),
        Z=z,
        symbols=tuple(s.specie.symbol for s in cell),
        frac_coords=cell.frac_coords.tolist(),
        cart_coords=cell.cart_coords.tolist(),
        space_group=sg,
        crystal_system=system,
        point_group=sym.pointgroup,
        is_centrosymmetric=bool(len(translations)),
        primitive_electrons=int(sum(primitive.values())),
        watanabe_mult=WATANABE_MULT[sg],
        equivalent_atoms=tuple(map(int, sym.equivalent_atoms)),
        wyckoffs=tuple(sym.wyckoffs),
        conv_multiplicities=tuple(counts[i] for i in orbits),
        site_symmetries=tuple(sym.site_symmetry_symbols),
        site_has_inversion=inversion_sites(cell, sym, tol),
    )


def public_row(parent, operation, child):
    """生成允许对外展示的结构记录。"""
    left = parent if isinstance(parent, dict) else crystal_view(parent)
    right = child if isinstance(child, dict) else crystal_view(child)
    pairs = list(zip(left["Z"], right["Z"], strict=True))
    ids = [i for i, (x, y) in enumerate(pairs) if x != y]
    edit = dict(
        operation=operation,
        sites=ids,
        from_Z=[pairs[i][0] for i in ids],
        to_Z=[pairs[i][1] for i in ids],
    )
    return dict(parent=left, action=edit, child=right)
