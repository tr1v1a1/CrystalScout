"""检查外部输入和交付文件的校验逻辑。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import campaign_state
from arch_v2.assets import read
from arch_v2.generation_loop import run_delivery
from arch_v2.macroreact.mp_search import MPFormulas
from arch_v2.stage_a.batch_gates import BatchGates
from arch_v2.stage_a.common import DATA
from arch_v2.stage_a.intake import load_external_seeds, reference_scope
from arch_v2.stage_a.oral_a import prioritize_unoccupied_framework_seeds
from arch_v2.stage_a.runner import export_input
from offline_tier import OfflineTierCase


# ===========================================================
#                    External Inputs Tests
# ===========================================================
class ExternalInputs(OfflineTierCase):
    """Exercise external inputs behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.raw = Structure(
            Lattice.cubic(4), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
        ).as_dict()

    def write_json(self, name, value):
        """将数据序列化为 JSON 文件。"""
        path = self.folder / name
        path.write_text(json.dumps(value))
        return path

    def test_csv_ids_and_energies(self):
        """Check csv ids and energies."""
        path = self.folder / "panel.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, ["mbid", "id", "structure", "e_hull_distance"]
            )
            writer.writeheader()
            for meta in ({}, {"mbid": "A", "e_hull_distance": "-0.1"}, {"id": "A"}):
                writer.writerow(dict(meta, structure=json.dumps(self.raw)))
        rows = load_external_seeds(path)
        self.assertEqual([r["id"] for r in rows], ["seed_0000", "A", "A_2"])
        self.assertEqual([r["e_hull_distance"] for r in rows], [0, -0.1, 0])
        self.assertTrue(
            all(r["orbits"] > 0 and r["prototype"] and r["sg"] > 0 for r in rows)
        )
        self.assertEqual(rows[0]["chemsys"], "Cl-Na")
        self.assertEqual(
            campaign_state.initial_state(self.folder, rows)["nodes"][0]["energy"], 0
        )

    def test_gap_metadata_does_not_change_csv_intake(self):
        """Check gap metadata does not change csv intake."""
        path = self.folder / "gaps.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ["mbid", "structure", "gap pbe"])
            writer.writeheader()
            for i, gap in enumerate(["0.42", "0", "", "-0.1", "nan", "bad"]):
                writer.writerow(
                    {"mbid": str(i), "structure": json.dumps(self.raw), "gap pbe": gap}
                )
        rows = load_external_seeds(path)
        self.assertTrue(all("gap pbe" not in r for r in rows))
        ordered = prioritize_unoccupied_framework_seeds(rows, 0, lambda row: 0)
        self.assertEqual([r["id"] for r in ordered], list("012345"))

    def test_active_domain_orbits_and_json_gap(self):
        """Check active domain orbits and JSON gap."""
        cell = Structure(Lattice.cubic(4), ["Cu"], [[0, 0, 0]])
        data = [{"structure": cell.as_dict(), "gap pbe": 0.3}]
        rows = load_external_seeds(self.write_json("copper.json", data))
        self.assertEqual(rows[0]["orbits"], 1)
        self.assertNotIn("gap pbe", rows[0])

    def test_json_shapes_and_filters(self):
        """Check JSON shapes and filters."""
        layer = Structure(
            Lattice.cubic(4, pbc=(True, True, False)), ["Cl"], [[0, 0, 0]]
        )
        invalid = [
            {},
            dict(self.raw, sites=[]),
            layer.as_dict(),
            Structure(Lattice.cubic(4), ["He"], [[0, 0, 0]]).as_dict(),
            Structure(Lattice.cubic(4), ["H"], [[0, 0, 0]]).as_dict(),
        ]
        panel = [*invalid, self.raw, {"id": "chosen", "structure": self.raw}]
        for value in (panel, {"seeds": panel}):
            rows = load_external_seeds(self.write_json("panel.json", value))
            self.assertEqual([r["id"] for r in rows], ["seed_0000", "chosen"])
        with self.assertRaisesRegex(ValueError, "No usable external seeds"):
            load_external_seeds(self.write_json("empty.json", invalid))

    def test_reference_counts_rows_and_reduced_formulas(self):
        """Check reference counts rows and reduced formulas."""
        reference = self.folder / "default.csv"
        reference.write_text("structure\n")
        self.enterContext(patch("arch_v2.stage_a.intake.CSV", reference))
        path = self.write_json("reference.json", [self.raw, self.raw])
        self.assertEqual(reference_scope(path), ({"NaCl"}, 2))
        with self.assertRaisesRegex(ValueError, "Empty reference dataset"):
            reference_scope(self.write_json("empty-reference.json", []))

    def test_live_contract_and_resume(self):
        """Check live contract and resume."""
        seed_id = "external_1"
        gates = BatchGates()
        seeds = self.write_json("seeds.json", [{"id": seed_id, "structure": self.raw}])
        reference = self.write_json("reference.json", [self.raw])
        run = self.folder / "run"
        service = dict(
            api_base_url="https://example.invalid/v1",
            api_provider_mode="external_llm_api",
            default_model="custom",
            default_reasoning_effort="medium",
        )

        def delivery(resume=False):
            """构造交付样本。"""
            return run_delivery(
                run,
                seeds,
                reference,
                DATA,
                False,
                resume,
                gates,
                lambda: ("test", dict(service)),
                None,
                external_seeds=True,
                target_exports=3,
            )

        with patch("arch_v2.generation_loop.PersistentPhysicsPool"), patch(
            "arch_v2.stage_a.batch_control.run_batch", return_value=False
        ) as batch, patch(
            "arch_v2.terminal.verify_terminal",
            return_value={"settled": True, "settlement_seconds": 0, "wall_seconds": 1},
        ):
            delivery()
            contract = read(run / "contract.json")
            self.assertEqual(contract["limits"]["target_exports"], 3)
            self.assertFalse(contract["smoke"])
            self.assertEqual(batch.call_args.args[3], [])
            self.assertIsInstance(batch.call_args.args[5], MPFormulas)
            self.assertIs(batch.call_args.args[5].hull, gates.hull)
            self.assertTrue(delivery(resume=True)["settled"])
            for effort in (None, "low", "high"):
                service["default_reasoning_effort"] = effort
                with self.assertRaisesRegex(ValueError, "service identity"):
                    delivery(resume=True)
            service["default_reasoning_effort"] = "medium"
            service["default_model"] = "changed"
            with self.assertRaisesRegex(ValueError, "service identity"):
                delivery(resume=True)
            service["default_model"] = "custom"
            reference.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Terminal reference changed"):
                delivery(resume=True)

    def test_selector_contract_and_paired_panel(self):
        """Check selector contract and paired panel."""
        from arch_v2 import ballots
        from arch_v2.stage_a import runner

        source = self.write_json("panel.json", [self.raw] * 12)
        reference = self.write_json("reference.json", [self.raw])
        panels = []
        with (
            patch.object(runner, "resource_root", return_value=self.folder),
            patch("arch_v2.generation_loop.PersistentPhysicsPool"),
            patch(
                "arch_v2.stage_a.batch_control.run_batch", return_value=False
            ) as batch,
            patch(
                "arch_v2.terminal.verify_terminal",
                return_value=dict(
                    settled=True,
                    release_eligible=True,
                    settlement_seconds=0,
                    wall_seconds=1,
                ),
            ),
            patch.dict(
                "os.environ",
                API_KEY="fixture",
                API_BASE_URL="https://example.invalid",
                MODEL="fixture",
            ),
        ):
            for selector, seed in [
                ("llm", 101),
                ("utility", 101),
                ("random", 101),
                ("random", 202),
            ]:
                run = self.folder / f"{selector}_{seed}"
                runner.execute(
                    run,
                    False,
                    False,
                    source,
                    reference,
                    100,
                    selector=selector,
                    seed=seed,
                    token_limit=120000,
                )
                panels.append([s["id"] for s in read(run / "seeds.json")])
                args = batch.call_args.args
                self.assertEqual(args[8].tokens, 120000)
                self.assertIs(
                    args[12],
                    ballots.send_ballot
                    if selector == "llm"
                    else ballots.catalog_ballot,
                )
                self.assertEqual(bool(args[9]), selector == "llm")
                self.assertTrue(
                    runner.execute(run, False, True, selector=selector, seed=seed)[
                        "settled"
                    ]
                )
                with self.assertRaisesRegex(ValueError, "selector or seed"):
                    runner.execute(run, False, True, selector=selector, seed=303)
        self.assertEqual(panels[:3], [panels[0]] * 3)
        self.assertNotEqual(panels[2], panels[3])
        self.assertCountEqual(panels[2], panels[3])

    def test_output_copy_is_repeatable_and_preserves_existing_content(self):
        """Check output copy is repeatable and preserves existing content."""
        source = self.write_json("structures.json", [self.raw])
        dest = self.folder / "output" / "copy.json"
        export_input(source, dest)
        export_input(source, dest)
        self.assertEqual(dest.read_bytes(), source.read_bytes())
        dest.write_text("already here")
        with self.assertRaises(FileExistsError):
            export_input(source, dest)
        self.assertEqual(dest.read_text(), "already here")
