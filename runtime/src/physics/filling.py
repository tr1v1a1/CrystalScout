"""Test necessary electron fillings for the insulating channel under spinful time reversal."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import numpy as np
import spglib
from pymatgen.core import Structure


# ===========================================================
#                  Space Group Multiplicities
# ===========================================================
# Watanabe et al., arXiv:1603.05646, supplemental Table II (spinful TR, SOC).
# Symmorphic groups allow 2n. The one additional exclusion is SG 220 at 4.
# fmt: off
WATANABE_MULT = dict.fromkeys(range(1, 231), 2)
WATANABE_MULT.update(dict.fromkeys((
    4, 7, 9, 11, 13, 14, 15, 17, 18, 20, 24, 26, 27, 28, 30, 31, 32, 34,
    36, 37, 39, 40, 41, 43, 45, 46, 48, 49, 50, 51, 53, 55, 58, 59, 63,
    64, 66, 67, 68, 70, 72, 74, 77, 80, 84, 85, 86, 88, 90, 93, 94, 98,
    100, 101, 102, 103, 104, 105, 108, 109, 112, 113, 114, 116, 117, 118,
    120, 122, 124, 125, 126, 127, 128, 129, 131, 132, 134, 136, 137, 140,
    141, 158, 159, 161, 163, 165, 167, 173, 176, 182, 184, 185, 186, 188,
    190, 192, 193, 194, 199, 201, 203, 208, 210, 214, 218, 219, 220, 222,
    223, 224, 226, 227,
), 4))
WATANABE_MULT.update(dict.fromkeys((
    19, 29, 33, 52, 54, 56, 57, 60, 61, 62, 73, 76, 78, 91, 92, 95, 96,
    106, 110, 130, 133, 135, 138, 142, 198, 205, 206, 212, 213, 228, 230,
), 8))
WATANABE_MULT.update(dict.fromkeys((144, 145, 151, 152, 153, 154, 171, 172, 180, 181), 6))
WATANABE_MULT.update(dict.fromkeys((169, 170, 178, 179), 12))
# fmt: on


# ===========================================================
#                Primitive Cell Filling Checks
# ===========================================================
def _primitive_filling(cell, tol):
    """Count one atom per primitive index, invariant to the standard basis."""
    z = np.array([s.specie.Z for s in cell], dtype=int)
    data = spglib.get_symmetry_dataset(
        (cell.lattice.matrix, cell.frac_coords, z), symprec=tol, angle_tolerance=5
    )
    if data is None:
        raise ValueError("No space group for the proposed structure")
    _, first = np.unique(data.mapping_to_primitive, return_index=True)
    return int(data.number), int(z[first].sum())


def diagnostic_filling(cell: Structure, *, count=None) -> dict:
    """Necessary insulating fillings on the saved chemical primitive at each tolerance."""
    # 诊断逐一记录两种容差。任一失败即报告失败，缺少结果时不推断通过。
    count = _primitive_filling if count is None else count
    checks = {}
    for tol in (0.10, 0.01):
        try:
            group, z = count(cell, tol)
            mult = WATANABE_MULT[group]
            exception = group == 220 and z == 4
            checks[f"{tol:.2f}"] = dict(
                sg=group,
                primitive_Z=z,
                even=z % 2 == 0,
                multiple=mult,
                sg220_exception=exception,
                passed=z % 2 == 0 and z % mult == 0 and not exception,
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            ArithmeticError,
            spglib.SpglibError,
        ) as exc:
            checks[f"{tol:.2f}"] = dict(passed=None, error=type(exc).__name__)
    flags = [row["passed"] for row in checks.values()]
    status = "failed" if False in flags else "unknown" if None in flags else "passed"
    return dict(status=status, symprec_A=checks)


def ti_filling_consistent(cell: Structure, *, count=None) -> bool:
    """Necessary condition for the insulating channel, never a topology label."""
    # 任一容差检出奇电子即排除。多重性条件只需在一组容差下成立，另排除空间群 220 的填充 4。
    count = _primitive_filling if count is None else count
    permitted = False
    for tol in (0.10, 0.01):
        group, electrons = count(cell, tol)
        if electrons % 2:
            return False
        if electrons % WATANABE_MULT[group] == 0 and not (
            group == 220 and electrons == 4
        ):
            permitted = True
    return permitted
