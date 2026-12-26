"""Validate the supplemental view solely against committed data and saved geometries."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from export_report_views import ROOT, write_view


# ===========================================================
#                     Offline Measurements
# ===========================================================
class ReportViews(TestCase):
    """Match the supplemental measurements to the blind cohort without browser dependencies."""

    def test_export(self):
        """Rebuild every record from frozen inputs and verify the complete serialized output."""
        with TemporaryDirectory() as folder:
            output = Path(folder) / "measurements.js"
            write_view(ROOT, output)
            self.assertEqual(output.read_bytes(), (ROOT / "data/blind-data.js").read_bytes())

    def test_population(self):
        """Check row order, geometry, evaluation denominators and the fixed-dispatch prefix."""
        source = (ROOT / "data/blind-data.js").read_text(encoding="utf-8")
        info = json.loads(source.split("window.blindData = ", 1)[1].removesuffix(";\n"))
        panel = (ROOT / "data/baseline_v3.js").read_text(encoding="utf-8")
        data = json.loads(panel.removeprefix("window.blindRun = ").removesuffix(";\n"))
        rows = data["rows"]
        records = [dict(zip(info["fields"], record, strict=True)) for record in info["records"]]
        self.assertEqual([r["id"] for r in records], [r["id"] for r in rows])
        self.assertEqual(len(records), 1000)
        self.assertTrue(all(r["volume_per_atom"] > 0 and r["sites"] > 0 for r in records))
        self.assertEqual(sum(r["connected"] for r in records), 1000)
        self.assertEqual(sum(r["moment"] < 0.10 for r in rows), 999)
        self.assertEqual(len({r["cluster"] for r in rows if r["J"]}), 262)
        self.assertEqual(len({r["cluster"] for r in rows if r["T"]}), 275)
        self.assertEqual(data["arms"][-1]["curve"][981], [850, 816, 425])
