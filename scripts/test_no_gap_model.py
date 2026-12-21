"""The no-model treatment preserves chemistry, topology and filling diagnostics."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2.assets import read, save
from arch_v2.macroreact.mp_search import MPFormulas
from arch_v2.stage_a import fast, gap_head, oral_a, runner, screen, settlement
from arch_v2.worker_pool import PersistentPhysicsPool
from offline_tier import OfflineTierCase
from structure_utils import structure_digest


# ===========================================================
#                      No Gap Model Tests
# ===========================================================
class NoGapModel(OfflineTierCase):
    """Exercise no gap model behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cell = Structure(Lattice.cubic(5.6), ["Na", "Cl"], [[0, 0, 0], [0.5] * 3])
        self.enterContext(patch.dict(os.environ, TOPOMAT_ORAL_A="all"))

    def test_classifier_removed_and_chemistry_present(self):
        """Check classifier removed and chemistry present."""
        root = Path(__file__).resolve().parents[1]
        self.assertFalse((root / "runtime/data/stage_a/gap_model_v2.pkl").exists())
        for name in ("MODEL", "head", "probabilities", "batch_score", "pickle"):
            self.assertFalse(hasattr(gap_head, name))
        self.assertEqual(len(gap_head.features(self.cell)), 44)

    def test_mp_excludes_only_mp_and_leaves_reference_only_for_terminal(self):
        """Check MP excludes only MP and leaves reference only for terminal."""
        from arch_v2.stage_a.common import DATA
        from arch_v2.stage_a.physical_gates import DynamicJointHull

        scope = MPFormulas(DynamicJointHull())
        self.assertEqual(sum(map(len, scope.hull.mp.values())), 105583)
        union = read(DATA / "excluded_formulas.json")
        self.assertEqual(len(union), 105730)
        self.assertEqual(sum(f not in scope for f in union), 147)

    def test_search_setup_defers_reference_digest_until_terminal(self):
        """Check search setup defers reference digest until terminal."""
        import setup_resources

        resource = "band_gap_processed_5000.csv"
        files = {"files_sha256": {resource: "expected"}, "documentation": {"files": {}}}
        manifest = self.root / "manifest.json"
        save(manifest, files)
        (self.root / resource).touch()
        with (
            patch.object(setup_resources, "MANIFEST", manifest),
            patch.object(setup_resources, "digest", return_value="expected") as digest,
        ):
            self.assertEqual(setup_resources.verify_installed(self.root, search=True), {})
            digest.assert_not_called()
            self.assertEqual(setup_resources.verify_installed(self.root), files["files_sha256"])
            digest.assert_called_once_with(self.root / resource)

    def test_default_screen_uses_only_chemistry(self):
        """Check default screen uses only chemistry."""
        raw = self.cell.as_dict()
        key = structure_digest(raw)
        requests = [dict(structure=raw, hash=key)]
        science = SimpleNamespace(generation=None, phase=Mock(), reference=None)
        science.phase.get_e_hull.return_value = [{"e_hull": -0.03}]
        pred = dict(
            path=str(self.root / "menu_0.cif"),
            status="ok",
            predicted_class="TI_or_TCI",
            probabilities=dict(trivial=0.08),
        )
        with (
            patch.object(screen, "moments", return_value=({"e": -1.0}, 0.01)),
            patch("arch_v2.assets.predict_cifs", return_value=[pred]),
            patch.object(screen, "ti_filling_consistent", return_value=True) as check,
        ):
            for blind in (True, False):
                science.reference = None if blind else self.root / "reference.csv"
                result = screen.screen(science, requests, self.root, no_gap_model=not blind)[key]
                self.assertNotIn("gapped_prob", result)
                self.assertTrue(result["valence_balanced"] and result["broad_balance"])
                self.assertTrue(result["anion"])
                self.assertFalse(result["odd_primitive"])
                self.assertEqual(result["status"], "ready_for_relaxation")
            self.assertEqual(check.call_count, 2)
            self.assertNotIn("gapped_prob", screen.screen(science, requests, self.root)[key])

    def test_no_bonus_or_menu_signal_without_probability(self):
        """Check no bonus or menu signal without probability."""
        metrics = dict(
            valence_balanced=True,
            gapped_prob=None,
            live_joint_Ed_eV=-0.02,
            MP_Ed_eV=-0.03,
            nontrivial_probability=0.91,
            xbert_class="TI_or_TCI",
            max_site_muB=0.01,
        )
        base = oral_a.candidate_utility(metrics, self.cell, set())
        for p, balanced in ((0.499, True), (0.50, True), (0.99, False)):
            score = dict(metrics, gapped_prob=p, valence_balanced=balanced)
            self.assertAlmostEqual(oral_a.candidate_utility(score, self.cell, set()), base)
        entry = dict(
            physics=metrics,
            action_id="a",
            action=dict(operation="single_site", edits=[]),
            chem_features=[0.1, 0.2, 0.0, 0, 0, 0.1],
        )
        save(self.root / "cell.json", self.cell.as_dict())
        node = dict(root="r", path=str(self.root / "cell.json"), energy=None)
        menu = fast.compact_menu(
            dict(node=node, catalog=[(entry, self.cell)], count=1), dict(target_rows=[])
        )
        self.assertEqual(len(menu["actions"][0]), 15)
        self.assertEqual(menu["actions"][0][12], 1)

    def test_physical_subtiers_do_not_impute_missing_scores(self):
        """Check physical subtiers do not impute missing scores."""
        rows = [
            dict(primitive_Z=z, valence_balanced=c, broad_balance=b, gapped_prob=None)
            for z, c, b in [(3, True, True), (4, True, True), (6, False, True), (8, False, False)]
        ]
        self.assertEqual(
            settlement.electronic_subtiers(rows, no_gap_model=True),
            dict(
                odd_filling=1, even_common_balance=1, even_broad_balance_only=1, even_unbalanced=1
            ),
        )
        self.assertEqual(
            settlement.material_tier("TI_or_TCI", False), "gap_not_evaluated"
        )

    def test_contract_and_worker_policy(self):
        """Check contract and worker policy."""
        src, ref = self.root / "source.json", self.root / "ref.json"
        save(src, [self.cell.as_dict()])
        save(ref, [self.cell.as_dict()])
        run = self.root / "run"
        with (
            patch.object(runner, "resource_root", return_value=self.root),
            patch("arch_v2.generation_loop.PersistentPhysicsPool") as pool,
            patch("arch_v2.stage_a.batch_control.run_batch", return_value=False) as batch,
            patch("arch_v2.stage_a.intake.reference_scope", side_effect=AssertionError),
            patch(
                "arch_v2.terminal.verify_terminal",
                return_value=dict(
                    settled=True, release_eligible=True, settlement_seconds=0, wall_seconds=1
                ),
            ),
        ):
            runner.execute(run, False, False, src, ref, 10, selector="utility")
            self.assertIsInstance(batch.call_args.args[5], MPFormulas)
            self.assertEqual(batch.call_args.args[3], [])
            self.assertTrue(read(run / "contract.json")["no_gap_model"])
            self.assertTrue(pool.call_args.kwargs["no_gap_model"])
            self.assertIsNone(pool.call_args.args[1])
            self.assertTrue(read(run / "contract.json")["mp_blind"])
            runner.execute(run, False, True, selector="utility")
            runner.execute(run, False, True, selector="utility", no_gap_model=True)
        for reference, disabled in ((None, False), (ref, True), (ref, False)):
            workers = PersistentPhysicsPool(run, reference, {}, no_gap_model=disabled)
            with (
                patch("arch_v2.worker_pool.subprocess.Popen") as launch,
                patch.object(workers, "event"),
            ):
                workers.launch(0)
                self.assertEqual(
                    "--no-gap-model" in launch.call_args.args[0], True
                )
