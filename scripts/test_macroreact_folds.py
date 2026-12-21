"""Offline partition, process isolation and saved-structure matching contracts."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
import audit_macroreact_folds as audit
import macroreact_folds as folds
from arch_v2.macroreact import campaign, library, paths
from offline_tier import OfflineTierCase


# ===========================================================
#                     Isolated Folds Tests
# ===========================================================
class IsolatedFolds(OfflineTierCase):
    """Exercise isolated folds behavior in isolation."""
    @classmethod
    def setUpClass(cls):
        """准备同组用例共享的测试数据。"""
        super().setUpClass()
        # Synthetic families with the same population, unique-family count and coverage.
        sizes = [1] * 422 + [8] * 109 + [9] * 65
        ids = tuple(f"r{i:04d}" for i in range(sum(sizes)))
        families = dict(
            zip(
                ids,
                (j for j, size in enumerate(sizes) for _ in range(size)),
                strict=True,
            )
        )
        strata = {k: (i < 399, i < 195) for i, k in enumerate(ids)}
        held = {f"h{i}" for i in range(813)}
        cls.inputs = (ids, families, strata, held)
        cls.parts = folds.partition(ids, families, strata)
        cls.doc = folds.manifest("revision", *cls.inputs, cls.parts)

    def test_balanced_disjoint_partition(self):
        """Check balanced disjoint partition."""
        result = audit.split_check(self.doc, self.inputs)
        self.assertEqual(
            result,
            dict(
                union=1879, holdout=813, pair_overlap=[0] * 3, holdout_overlap=[0] * 3
            ),
        )
        rows = list(self.doc["folds"].values())
        self.assertEqual([r["seed"] for r in rows], [101, 202, 303])
        self.assertEqual([r["roots"] for r in rows], [627, 626, 626])
        self.assertEqual([r["clusters"] for r in rows], [315, 315, 314])
        self.assertTrue(all(r["old"] == 133 and r["large"] == 65 for r in rows))

    def test_reject_duplicate_overlap_and_wrong_seed(self):
        """Check reject duplicate overlap and wrong seed."""
        for field, value in (
            ("seed", 202),
            ("clusters", 1),
            ("name", "other"),
            ("holdout_overlap", 1),
        ):
            edited = deepcopy(self.doc)
            edited["folds"]["fold_0"][field] = value
            with self.assertRaises(ValueError):
                audit.split_check(edited, self.inputs)
        for root in (
            "h0",
            self.doc["folds"]["fold_1"]["root_ids"][0],
            self.doc["folds"]["fold_0"]["root_ids"][1],
        ):
            edited = deepcopy(self.doc)
            edited["folds"]["fold_0"]["root_ids"][0] = root
            with self.assertRaises(ValueError):
                audit.split_check(edited, self.inputs)

    def test_offline_launcher_environment_and_guard(self):
        """Check offline launcher environment and guard."""
        with patch.dict(
            os.environ,
            dict(API_KEY="fixture", MODEL="fixture", API_BASE_URL="fixture"),
            clear=True,
        ):
            for seed in folds.SEEDS:
                env = folds.environment(seed)
                self.assertFalse(set(env) & {"API_KEY", "MODEL", "API_BASE_URL"})
                self.assertEqual(env["PYTHONHASHSEED"], str(seed))
                self.assertEqual((env["DEVICE"], env["OMP_NUM_THREADS"]), ("cpu", "1"))
        fold = self.doc["folds"]["fold_1"]
        for profile, opts in (
            ("small", {}),
            ("1000", dict(live=True)),
            ("1000", dict(use_ranking=True)),
            ("1000", dict(task="x")),
        ):
            with self.assertRaises(ValueError):
                campaign.run_campaign(None, profile, fold=fold, **opts)

    def test_library_split_and_existing_run_guard(self):
        """Build and reopen a real, label-free Library before freezing and auditing."""
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        for attr in ("DATA_DIR", "CACHE_DIR"):
            self.enterContext(patch.object(paths, attr, root))
        seeds = json.loads((library.DATA / "seeds.json").read_text())["seeds"]
        keys = [r["id"] for r in seeds[:399]] + [f"r{i}" for i in range(399, 2320)]
        ids, families, strata, _ = self.inputs
        rows, representatives, clusters = {}, {}, {}
        for i, k in enumerate(keys):
            volume = 42 if i >= len(ids) else 32 if strata[ids[i]][1] else 20
            cell = Structure(Lattice.cubic(volume ** (1 / 3)), ["Ca"], [[0, 0, 0]])
            rows[k] = dict(
                mbid=k, n=1, chemsys="Ca", structure=cell.as_dict(),
                volume_per_atom=volume, periodic_rank=3, is_centrosymmetric=True,
                heavy_soc_count=0, has_tm_corner_sharing_triangles=False,
            )
            group = families[ids[i]] if i < len(ids) else i
            clusters[k] = representatives.setdefault(group, k)
        (root / "development.json").write_text(json.dumps(rows))
        (root / "proxy.json").write_text("{}")
        (root / "anonymous.json").write_text('{"rows": []}')
        (root / "phases.jsonl").touch()
        # Supply synthetic symmetry and family assignments only during cache creation.
        with (
            patch.object(library, "groups_for", return_value=([(0,)], library.TOLERANCES[0], 221)),
            patch.object(library.IndexedTracker, "primitive", return_value=None),
            patch.object(library.IndexedTracker, "lookup", side_effect=lambda k, *a, **kw: clusters[k]),
        ):
            lib = campaign.open_library(prepare=True)
        self.assertIsInstance(lib, library.Library)
        self.assertFalse(lib.index_info["hit"])
        actual = folds.inputs()
        self.assertEqual(actual[2], {k: (i < 399, i < 195) for i, k in enumerate(keys[:1879])})
        parts = folds.partition(*actual[:3])
        doc = folds.manifest("revision", *actual, parts)
        self.assertEqual(audit.split_check(doc)["union"], 1879)
        split = root / "splits.json"
        folds.write_new(split, doc)
        (root / "fold_2").mkdir()
        with (
            patch.object(folds, "BASE", root),
            patch.object(folds, "SPLIT", split),
            patch.object(folds, "revision", return_value="revision"),
            patch.object(folds.subprocess, "Popen", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "Existing"):
                folds.run()

    def test_fold_restricts_before_output_and_binds_seed(self):
        """Check fold restricts before output and binds seed."""
        from unittest.mock import Mock

        fold = self.doc["folds"]["fold_0"]
        lib = Mock(index_info={"hit": True})
        lib.editable.return_value = tuple(fold["root_ids"])
        lib.clusters = self.inputs[1]
        out = Path(self.enterContext(TemporaryDirectory())) / "run"
        with (
            patch.dict(os.environ),
            patch.object(campaign, "open_library", return_value=lib),
            patch.object(campaign, "revision_id", return_value="revision"),
            patch.object(campaign, "cruise", return_value={}) as cruise,
        ):
            campaign.run_campaign(out, "1000", fold=fold)
            lib.restrict_to_fold.assert_called_once()
            self.assertEqual(lib.restrict_to_fold.call_args.args[0], fold["root_ids"])
            contract = json.loads((out / "contract.json").read_text())
            self.assertEqual(contract["seed"], 101)
            self.assertEqual(contract["fold"], fold)
            self.assertFalse(contract["live"] or contract["use_ranking"])
            self.assertTrue(contract["shuffle_strata"])
            self.assertEqual(cruise.call_count, 1)

    def test_cross_fold_representatives_and_frameworks_are_distinct_metrics(self):
        """Check cross fold representatives and frameworks are distinct metrics."""
        def cell(symbol):
            """按母体编号恢复对应的晶胞。"""
            return Structure(
                Lattice.cubic(4), ["Ca", symbol], [[0, 0, 0], [0.5, 0.5, 0.5]]
            )

        result = audit.overlap(
            [
                ("a", "1", cell("Bi"), True),
                ("b", "1", cell("Bi"), True),
                ("c", "1", cell("Bi"), False),
                ("b", "2", cell("Sb"), True),
            ]
        )
        self.assertEqual(result["all"]["structures"]["union"], 2)
        self.assertEqual(result["all"]["structures"]["shared"], 1)
        self.assertEqual(result["all"]["strict"]["shared"], 0)
        self.assertEqual(result["pairs"]["a/b"]["structures"]["jaccard_pct"], 50)
        self.assertEqual(result["frameworks_after_dedup"], 1)
        self.assertEqual(result["all"]["direct_cross_pairs"], 3)

    def test_quarantine_requires_explicit_resolution(self):
        """Check quarantine requires explicit resolution."""
        root = Path(self.enterContext(TemporaryDirectory()))
        outcome = root / "outcome.json"
        row = dict(status="resource_quarantined", official_path=str(outcome))
        for timeout in (True, False):
            outcome.write_text(
                json.dumps(
                    dict(
                        status=row["status"],
                        reason="collapse",
                        official_timeout=timeout,
                    )
                )
            )
            self.assertEqual(audit.unresolved(row), timeout)
        self.assertTrue(audit.unresolved(dict(admission="unresolved_science")))
