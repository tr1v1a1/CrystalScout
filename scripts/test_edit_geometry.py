"""Small edit and reservation checks with no worker or model calls."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import broad_menu, operators
from arch_v2.physics.edit_geometry import check_edit, editing_copy, groups_for, view
from arch_v2.stage_a.framework_plan import IndexedTracker, Reservations, geometry_key
from arch_v2.stage_a.physical_gates import FRAMEWORK_CAP


# ===========================================================
#                     Edit Geometry Tests
# ===========================================================
class EditGeometry(TestCase):
    """Exercise edit geometry behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.cell = Structure(
            Lattice.cubic(3.8),
            ["Sb", "Sb"],
            [[0, 0, 0], [0.5, 0.5, 0.5]],
            site_properties={"magmom": [None, 0.02], "tag": [2, 3]},
        )

    def test_only_edit_copies_lose_moments(self):
        """Check only edit copies lose moments."""
        tier = SimpleNamespace(
            allowed_elements=("Sb", "Bi"), substitutions={"Sb": ("Bi",)}
        )
        with (
            patch.object(operators, "get_tier", return_value=tier),
            patch.object(broad_menu, "get_tier", return_value=tier),
        ):
            for operation, sites in [("single_site", [0]), ("wyckoff_orbit", [0, 1])]:
                action = dict(
                    operation=operation,
                    edits=[{"from": "Sb", "to": "Bi", "sites": sites}],
                )
                child = broad_menu.apply(self.cell, action)
                self.assertNotIn("magmom", child.site_properties)
                self.assertEqual(child.site_properties["tag"], [2, 3])
        self.assertEqual(self.cell.site_properties["magmom"], [None, 0.02])
        info = view(editing_copy(self.cell))
        self.assertEqual(info["site_has_inversion"], (True, True))
        self.assertEqual(info["primitive_electrons"], 51)

    def test_symmetry_fallback_and_exhaustion(self):
        """Check symmetry fallback and exhaustion."""
        tried = []

        def lookup(cell, tol):
            """按当前输入和作用域解析名称。"""
            tried.append(tol)
            if tol == 0.10:
                raise ValueError("missing symmetry")
            if tol == 0.20:
                return SimpleNamespace(equivalent_atoms=[0, 0], number=229)

        self.assertEqual(groups_for(self.cell, lookup=lookup), ([(0, 1)], 0.20, 229))
        self.assertEqual(tried, [0.10, 0.01, 0.20])
        self.assertEqual(
            groups_for(self.cell, lookup=lambda *_: None), ([(0,), (1,)], None, None)
        )

    def test_volume_boundary_keeps_legacy_limit(self):
        """Check volume boundary keeps legacy limit."""
        for volume in (30, 35, 38, 38.01):
            lattice = Lattice.orthorhombic(4, 4, volume / 8)
            cell = Structure(lattice, self.cell.species, self.cell.frac_coords)
            result = check_edit(cell, {"Sb"})
            self.assertEqual(result["valid"], volume <= 38, result)
            self.assertEqual("volume_per_atom" in result["reasons"], volume > 38)
        self.assertEqual(operators.LIMITS["max_volume_per_atom"], 30)

    def test_precheck_distinguishes_reservation_from_commit(self):
        """Check precheck distinguishes reservation from commit."""
        cell = editing_copy(self.cell)
        trackers = [IndexedTracker({}) for _ in range(3)]
        key = geometry_key(cell)
        prim = trackers[0].primitive(key, cell)
        ledger = Reservations(trackers)
        self.assertEqual(ledger.precheck(key, prim), "open")
        ticket = ledger.reserve(key, prim, FRAMEWORK_CAP)
        self.assertEqual(ledger.precheck(key, prim), "temporary")
        ledger.refund(ticket, FRAMEWORK_CAP)
        self.assertEqual(ledger.precheck(key, prim), "open")
        for _ in range(FRAMEWORK_CAP):
            trackers[2].add(cell)
        new_batch = Reservations(trackers)
        self.assertEqual(new_batch.precheck(key, prim), "permanent")
        with self.assertRaises(ValueError):
            new_batch.reserve(key, prim, 1)
