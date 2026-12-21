"""核验存档结构与评估回执的一致性。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from pymatgen.core import Structure

import _runtime as _runtime
from aligned_capture import CapturedOracle
from aligned_score_worker import run_score
from arch_v2.assets import digest as file_digest
from arch_v2.campaign_state import checked_intake
from arch_v2.stage_a.common import DATA
from structure_utils import fingerprint, read_json, structure_digest, write_json


# ===========================================================
#               Stored Coordinate Perturbations
# ===========================================================
def shift_stored_xyz(raw):
    """平移存档的原子坐标以检查一致性。"""
    # Fractional coordinates and lattice still reconstruct exactly the same cell.
    native = Structure.from_dict(raw)[6].coords[1]
    raw["sites"][6]["xyz"][1] = math.nextafter(native, math.inf)


# ===========================================================
#               Stored Structure Receipts Tests
# ===========================================================
class StoredStructureReceipts(unittest.TestCase):
    """Exercise stored structure receipts behavior in isolation."""
    def test_intake_checks_the_stored_dictionary(self):
        """Check intake checks the stored dictionary."""
        source = DATA / "rep7_seeds.csv"
        doc = read_json(DATA / "seeds.json")
        doc["contract"]["reference_sha256"] = file_digest(source)
        seed = next(s for s in doc["seeds"] if s["id"] == "mb-mp-gap-080198")
        shift_stored_xyz(seed["structure"])
        digest = structure_digest(seed["structure"])
        self.assertNotEqual(digest, fingerprint(Structure.from_dict(seed["structure"])))
        seed["structure_sha256"] = seed["health"]["final_sha256"] = digest
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_json(folder / "seeds.json", doc)
            self.assertEqual(len(checked_intake(folder, source, source)), 400)
            xyz = seed["structure"]["sites"][6]["xyz"]
            xyz[1] = math.nextafter(xyz[1], math.inf)
            (folder / "seeds.json").unlink()
            write_json(folder / "seeds.json", doc)
            with self.assertRaisesRegex(ValueError, seed["id"]):
                checked_intake(folder, source, source)

    def test_capture_keeps_receipt_and_detects_mutated_input(self):
        """Check capture keeps receipt and detects mutated input."""
        seeds = read_json(DATA / "seeds.json")["seeds"]
        raw = next(s["structure"] for s in seeds if s["id"] == "mb-mp-gap-080198")
        shift_stored_xyz(raw)
        cell = Structure.from_dict(raw)
        entry = {"candidate_id": "trial", "relaxed_sha256": structure_digest(raw)}
        oracle = Mock()
        oracle.evaluate.return_value = [None]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            observer = CapturedOracle(oracle, [entry], folder, [cell])
            observer.evaluate([cell])
            receipt = read_json(folder / "trial" / "started.json")
            self.assertEqual(receipt["input_sha256"], entry["relaxed_sha256"])

            observer = CapturedOracle(oracle, [entry], folder, [cell])
            cell.translate_sites([0], [0.1, 0, 0])
            with self.assertRaisesRegex(ValueError, "Oracle input changed"):
                observer.evaluate([cell])
            oracle.evaluate.assert_called_once()

            write_json(folder / "mapping.json", [entry])
            write_json(folder / "inputs.json", [cell.as_dict()])
            with self.assertRaisesRegex(ValueError, "Stored scoring inputs differ"):
                run_score(folder, False)
