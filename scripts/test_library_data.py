"""The full-library control has its own panel and dispatch order."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]


# ===========================================================
#                    Library Control Tests
# ===========================================================
class LibraryControl(unittest.TestCase):
    """Exercise library control behavior in isolation."""
    @classmethod
    def setUpClass(cls):
        """准备同组用例共享的测试数据。"""
        cls.ref = {
            "library": {
                "N": 1000,
                "dual_same": 916,
                "I_same": 473,
                "clusters": 361,
                "cap": 5,
                "physical": {
                    "strict_by_quarter": [220, 218, 191, 161],
                    "strict_formulas": 786,
                    "joint_low": 748,
                    "shifted_low": 483,
                    "dense": 471,
                    "no_core_pair": 422,
                },
                "v5": {"compositions": 987, "stability_counts": [856, 943, 995]},
            }
        }
        text = (ROOT / "data/stage_v2.js").read_text()

        def array(key):
            """构造测试数组。"""
            return json.JSONDecoder().raw_decode(text.split("    " + key + ": ", 1)[1])[
                0
            ]

        fields = array("fields")
        cls.labels = array("labels")
        cls.rows = [dict(zip(fields, row, strict=True)) for row in array("rows")]
        cls.dispatch = array("dispatch")

    def test_rows(self):
        """Check rows."""
        run = self.ref["library"]
        rows = self.rows
        self.assertEqual(len(rows), run["N"])
        self.assertEqual(
            [r["id"] for r in rows],
            [f"D{i:06}" for i, a in enumerate(self.dispatch[0], 1) if a != "-"],
        )
        for r, flag in zip(rows, self.dispatch[0].replace("-", ""), strict=True):
            self.assertEqual(
                (r["ordinary"], r["strict"], r["invest"]),
                (flag in "STI", flag in "TI", flag == "I"),
            )
            self.assertTrue(
                r["strict"] >= r["joint"] >= r["pressure"] >= r["dense"] >= r["pairs"]
            )
        self.assertEqual(
            [sum(r["strict"] for r in rows[i : i + 250]) for i in range(0, 1000, 250)],
            run["physical"]["strict_by_quarter"],
        )
        self.assertEqual(
            sum(r["primitive"] == r["conventional"] for r in rows), run["dual_same"]
        )
        self.assertEqual(
            sum(r["primitive"] == r["conventional"] and r["invest"] for r in rows),
            run["I_same"],
        )
        self.assertEqual(len({r["formula"] for r in rows}), run["v5"]["compositions"])
        self.assertEqual(len({r["framework"] for r in rows}), run["clusters"])
        self.assertEqual(
            max(Counter(r["framework"] for r in rows).values()), run["cap"]
        )
        self.assertEqual(
            [sum(r["mp_ed"] < x for r in rows) for x in (0, 0.03, 0.1)],
            run["v5"]["stability_counts"],
        )

    def test_physical_subsets(self):
        """Check physical subsets."""
        run = self.ref["library"]["physical"]
        for name, col in zip(
            ["strict", "joint", "pressure", "dense", "pairs"],
            ["strict_formulas", "joint_low", "shifted_low", "dense", "no_core_pair"],
            strict=True,
        ):
            self.assertEqual(
                len({r["formula"] for r in self.rows if r[name]}), run[col]
            )
        retained = [r for r in self.rows if r["joint"]]
        self.assertEqual(len(retained), run["joint_low"])
