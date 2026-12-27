"""Check the public snapshot without private run folders or scientific packages."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_stage_a as verify


# ===========================================================
#                 Configuration and Constants
# ===========================================================
DATA = Path(__file__).resolve().parents[1] / "data"


# ===========================================================
#                   Benchmark Data Fixtures
# ===========================================================
def load(name, variable):
    """读取并核对已有记录的适用条件。"""
    text = (DATA / name).read_text(encoding="utf-8")
    return json.loads(
        text.removeprefix("window." + variable + " = ").removesuffix(";\n")
    )


# ===========================================================
#                       Blind Data Tests
# ===========================================================
class BlindData(unittest.TestCase):
    """Exercise blind data behavior in isolation."""
    @classmethod
    def setUpClass(cls):
        """准备同组用例共享的测试数据。"""
        cls.data = load("baseline_v3.js", "blindRun")
        cls.rows = cls.data["rows"]

    def test_six_panels(self):
        """Check six panels."""
        panels = self.data["arms"]
        self.assertEqual(
            [a["arm"] for a in panels], ["R0", "R1", "R3", "A", "R4", "Full"]
        )
        self.assertEqual([a["calls"] for a in panels], [0, 0, 0, 60, 0, 41])
        for a in panels:
            self.assertEqual(a["N"], len(a["curve"]))
            self.assertEqual(a["T"], a["TSM"] + a["TI"])
            previous = [0, 0, 0]
            for point in a["curve"]:
                s, t, i = [x - y for x, y in zip(point, previous, strict=True)]
                self.assertTrue(0 <= i <= t <= s <= 1)
                previous = point
            self.assertEqual(previous, [a[k] for k in "STI"])

    def test_terminal_binding(self):
        """Check terminal binding."""
        cifs = load("blind_cifs.js", "blindCifs")
        self.assertEqual(len(self.rows), 1000)
        self.assertEqual(list(cifs), [r["id"] for r in self.rows])
        self.assertEqual(len(cifs), 1000)
        counts = [0, 0, 0]
        full = self.data["arms"][-1]
        for r, point in zip(self.rows, full["curve"], strict=True):
            self.assertIn("_atom_site_fract_z", cifs[r["id"]])
            self.assertIn("data_" + r["formula"] + "\n", cifs[r["id"]])
            counts = [v + r[k] for v, k in zip(counts, "STI", strict=True)]
            self.assertEqual(counts, point)
            self.assertEqual(
                r["I"],
                r["T"]
                and r["mp"] <= -25
                and r["force"] <= 0.05
                and r["probability"] >= 0.8
                and r["primitive"] != "trivial"
                and r["conventional"] != "trivial",
            )
            self.assertEqual(
                r["dual_I"],
                r["I"] and r["primitive"] == r["conventional"] == "TI_or_TCI",
            )
            for k, energy in (("J", "hull"), ("Jshift", "shifted")):
                self.assertEqual(
                    r[k], r["T"] and r["moment"] < 0.1 and r[energy] <= 1e-4
                )
        self.assertEqual(counts, [866, 832, 438])
        prefix = [r for r in self.rows if int(r["id"][1:]) <= 1000]
        self.assertEqual(
            [len(prefix)] + [sum(r[k] for r in prefix) for k in "STI"],
            [982, 850, 816, 425],
        )
        for k, flag in (("C", None), ("TC", "T"), ("IC", "I")):
            self.assertEqual(
                len({r["cluster"] for r in self.rows if not flag or r[flag]}), full[k]
            )
        self.assertEqual(sum(r["dual_I"] for r in self.rows), full["dual"])
        for k in ("J", "Jshift"):
            self.assertEqual(len({r["formula"] for r in self.rows if r[k]}), full[k])
        dense = [r for r in self.rows if r["Jshift"] and r["dense"]]
        self.assertEqual(
            (len(dense), sum(not r["corePair"] for r in dense)),
            (self.data["dense"], self.data["noPair"]),
        )

    def test_final_filling(self):
        """Check both tolerance records and the reported status for each candidate."""
        audit = verify.read_json(DATA.parent / "evidence/experiments/candidate_audit.json")
        view = verify.read_data(DATA / "blind-data.js", "blindData")
        index = view["fields"].index("final_filling")
        passed = strict_ti = disagreements = 0
        for item, row, values in zip(audit, self.rows, view["records"], strict=True):
            info = item["final_filling"]
            flags = [info["symprec_A"][tol]["passed"] for tol in ("0.10", "0.01")]
            self.assertNotIn(None, flags)
            self.assertEqual(info["status"], "passed" if all(flags) else "failed", item["id"])
            self.assertEqual((values[0], values[index]), (item["id"], info["status"]))
            self.assertEqual(row["id"], item["id"])
            disagreements += flags[0] != flags[1]
            passed += values[index] == "passed"
            if row["T"] and row["label"] == "TI_or_TCI":
                self.assertEqual(values[index], "passed", item["id"])
                strict_ti += 1
        self.assertEqual((len(audit), passed, strict_ti, disagreements), (1000, 776, 417, 3))

    def test_rejects_swapped_filling(self):
        """Reject an exchange of two diagnoses that preserves the total count."""
        read = verify.read_data

        def altered(path, variable):
            """仅交换展示层的两个诊断值，保留编号和原始记录。"""
            data = read(path, variable)
            if variable == "blindData":
                index = data["fields"].index("final_filling")
                first, third = data["records"][0], data["records"][2]
                self.assertNotEqual(first[index], third[index])
                first[index], third[index] = third[index], first[index]
            return data

        with patch.object(verify, "read_data", altered), self.assertRaisesRegex(
            ValueError, "D000001: final filling"
        ):
            verify.verify_benchmark(DATA.parent)

    def test_published_delivery(self):
        """Check published delivery."""
        verify.verify_benchmark(DATA.parent)

    def test_rejects_swapped_inputs_and_changed_labels(self):
        """Check rejects swapped inputs and changed labels."""
        read = verify.read_json

        def altered(path):
            """构造被篡改的测试副本。"""
            value = read(path)
            if path.name == target:
                if target == "input.json":
                    value[0], value[1] = value[1], value[0]
                elif target == "dual_cells.json":
                    value[0]["primitive"]["predicted_class"] = "trivial"
                else:
                    value[0]["mp_Ed"] += 0.01
            return value

        for target in ("input.json", "dual_cells.json", "candidate_audit.json"):
            with (
                self.subTest(target=target),
                patch.object(verify, "read_json", altered),
                self.assertRaisesRegex(ValueError, "D000001"),
            ):
                verify.verify_benchmark(DATA.parent)

    def test_rejects_changed_cif_coordinates(self):
        """Check rejects changed CIF coordinates."""
        import gzip

        with gzip.open(
            DATA.parent / "evidence/relaxation/final_structures.json.gz", "rt"
        ) as stream:
            final = json.load(stream)[0]
        row = self.rows[0]
        cif = load("blind_cifs.js", "blindCifs")[row["id"]]
        lines = cif.rstrip().splitlines()
        fields = lines[-1].split()
        fields[3] = str(float(fields[3]) + 0.01)
        lines[-1] = " ".join(fields)
        with self.assertRaisesRegex(ValueError, "CIF coordinates"):
            verify.check_cif("\n".join(lines), final, row["formula"])

    def test_exchange(self):
        """Check exchange."""
        d = self.data["decisions"]
        self.assertEqual(
            (d["min_core"], d["nonpositive"], d["core_union"]), (742, 690, 794)
        )
        votes = d["votes"]
        self.assertEqual(len(votes), 161)
        self.assertEqual(sum(v["differs"] for v in votes), 14)
        swaps = [v for v in votes if v["swap"]]
        self.assertEqual(len(swaps), 87)
        self.assertEqual(
            {v["ticket"] for v in swaps}, {r["swap"] for r in self.rows if r["swap"]}
        )
        rescued = [v for v in swaps if v["unstable"]]
        self.assertEqual(len(rescued), 56)
        self.assertEqual(list(map(sum, zip(*(v["L"] for v in rescued)))), [48, 48, 21])
        for k, expected in zip(
            "RML", ([65, 62, 18], [113, 106, 35], [113, 106, 37]), strict=True
        ):
            self.assertEqual(list(map(sum, zip(*(v[k] for v in votes)))), expected)

    def test_session(self):
        """Check session."""
        posts = self.data["posts"]
        self.assertEqual(len(posts), 41)
        self.assertEqual([p["i"] for p in posts if p["cut"]], [25])
        self.assertEqual(
            [sum(p[k] for p in posts) for k in ("input", "cached", "output")],
            [350947, 320428, 1019],
        )
        self.assertAlmostEqual(sum(p["http"] for p in posts), 71.9, places=1)
