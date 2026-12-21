"""测试候选生成和预筛工具。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter
from tempfile import TemporaryDirectory

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import toolkit
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from offline_tier import OfflineTierCase


# ===========================================================
#                     Stage A Tool Checks
# ===========================================================
class StageATools(OfflineTierCase):
    """Exercise stage atools behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.registry = toolkit.ToolRegistry()
        self.cell = Structure(
            Lattice.cubic(4), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
        )

    def test_routing(self):
        """Check routing."""
        call = self.registry.call
        self.assertEqual(len(toolkit.ALLOWED), 62)
        self.assertEqual(len(self.registry.describe()), 13)
        self.assertEqual(call("route", cell=self.cell, max_moment=0.10), "magnetic")
        self.assertEqual(
            call("route", cell=self.cell, mp_ed=0.01, joint_ed=0.06),
            "sibling_competition",
        )
        self.assertEqual(call("route", cell=self.cell, depth=3), "depth_limit")
        self.assertEqual(call("route", cell=self.cell), "menu")
        bad = Structure(Lattice.cubic(20), ["Na"], [[0, 0, 0]])
        self.assertEqual(call("route", cell=bad), "exploded_cell")
        tracker = call("frameworks")
        for _ in range(5):
            tracker.add(self.cell)
        self.assertEqual(
            call("route", cell=self.cell, tracker=tracker), "framework_cap"
        )
        self.assertNotIn("gap", self.registry.describe())
        with self.assertRaises(KeyError):
            call("gap", cells=[self.cell])

    def test_registered_menu_edit(self):
        """Check registered menu edit."""
        with TemporaryDirectory() as work:
            from arch_v2.assets import read
            from arch_v2.stage_a.common import DATA

            parent = Structure.from_dict(
                read(DATA / "seeds.json")["seeds"][0]["structure"]
            )
            kwargs = dict(
                parent=parent,
                node=dict(spent=[], substitutions=0),
                formulas=set(),
                seen=LazyMenuAndBucketMatcher(),
                stats=Counter(),
                work=work,
            )
            proposals = self.registry.call("menu", **kwargs)
            self.assertTrue(0 < len(proposals) <= 36)
            examples = self.registry.call("precedents", parent=parent, menu=proposals)
            self.assertEqual(examples, [])
            operations = set()
            for entry, child in self.registry.call("menu", continuation=True, **kwargs):
                action = entry["action"]
                self.assertEqual(
                    self.registry.call("edit", parent=parent, action=action), child
                )
                operations.add(action["operation"])
            self.assertEqual(
                operations, {"wyckoff_orbit", "co_substitution", "single_site"}
            )
