"""Synthetic checks for the full-library controls. No models or API needed."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import menus
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from arch_v2.macroreact import campaign, frontier, recipe
from arch_v2.stage_a import fast, oral_a
from audit_macroreact_ablation import cumulative, retention
from macroreact_ablation import BASE, EXTRA, REPEATS, launch_env, preflight
from offline_tier import OfflineTierCase


# ===========================================================
#                       Crystal Fixtures
# ===========================================================
def cell():
    """按母体编号恢复对应的晶胞。"""
    return Structure(Lattice.cubic(4), ["Sb", "Sb"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def menu(n):
    """构造编辑菜单。"""
    raw = []
    scores = {}
    for i in range(n):
        k = str(i)
        raw.append(
            (
                dict(
                    edited_hash=k,
                    action=dict(operation="single_site"),
                    chem_features=[],
                    chem_score=0,
                ),
                cell(),
            )
        )
        scores[k] = dict(
            status="ready_for_relaxation",
            xbert_class="TSM",
            nontrivial_probability=0.95,
            max_site_muB=0.05,
            odd_primitive=False,
            static_hull_eV_per_atom=-0.05 + i * 0.002,
            static_energy_per_atom=-4,
            valence_balanced=False,
        )
    return raw, scores


# ===========================================================
#                        Controls Tests
# ===========================================================
class Controls(OfflineTierCase):
    """Exercise controls behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.enterContext(
            patch.dict(os.environ, TOPOMAT_ORAL_A="all", TOPOMAT_FAST=campaign.FAST)
        )
        self.gates = SimpleNamespace(
            hull=SimpleNamespace(
                lp_fallbacks=0, live_distance=lambda comp, energy, mp: mp
            ),
            hull_seconds=[],
            stats=Counter(),
        )

    def test_offline_profiles_only(self):
        """Check offline profiles only."""
        for kwargs in [
            dict(probe=True),
            dict(ablation="other"),
            dict(ablation="full", live=True),
            dict(ablation="full", fold={}),
            dict(ablation="full", task="x"),
        ]:
            with self.assertRaises(ValueError):
                campaign.run_campaign(Path("unused"), "1000", **kwargs)
        with self.assertRaises(ValueError):
            campaign.run_campaign(Path("unused"), "small", ablation="single_only")

    def test_two_axes_include_rejected_dispatches(self):
        """Check two axes include rejected dispatches."""
        attempts = [
            dict(
                candidate_id=f"D{i:06d}", admission="accepted" if i != 2 else "rejected"
            )
            for i in (1, 2, 3)
        ]
        rows = [
            dict(id="D000001", ordinary=True, strict=False, invest=False),
            dict(id="D000003", ordinary=True, strict=True, invest=True),
        ]
        curves = cumulative(attempts, rows)
        self.assertEqual(curves["formal"], [[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 1, 1]])
        self.assertEqual(curves["exports"], [[0, 0, 0], [1, 0, 0], [2, 1, 1]])
        with self.assertRaises(AssertionError):
            cumulative(attempts, list(reversed(rows)))

    def test_direct_parent_is_edit_input(self):
        """Check direct parent is edit input."""
        from structure_utils import fingerprint

        seed = cell()
        child = seed.copy()
        child.replace(0, "Bi")
        attempts = [
            dict(
                candidate_id=cid,
                parent_id=parent,
                parent_hash=fingerprint(c),
                input_path=cid,
                admission="accepted",
                action={"operation": "single_site", "edits": [{"sites": [0]}]},
            )
            for cid, parent, c in (("a", "seed", seed), ("b", "a", child))
        ]
        with patch(
            "audit_macroreact_ablation.read",
            side_effect=[
                [{"id": "seed", "structure": seed.as_dict()}],
                child.as_dict(),
            ],
        ):
            counts, split = retention(
                Path("."),
                attempts,
                [("x", "a", seed, True), ("x", "b", child, True)],
                {
                    "a": dict(strict=True, invest=False, saved_class="TSM"),
                    "b": dict(strict=True, invest=True, saved_class="TI_or_TCI"),
                },
            )
        self.assertEqual(counts["all"], dict(n=2, same=2, pct=100))
        self.assertEqual(split["one"], dict(n=1, same=1, T=1, I=1, TI_or_TCI=1, TSM=0))
        self.assertEqual(
            split["multiple"], dict(n=1, same=1, T=1, I=0, TI_or_TCI=0, TSM=1)
        )

    def test_single_no_topo_gate_probes_in_isolation(self):
        """Check single no topo gate probes in isolation."""
        self.assertEqual(
            campaign.ABLATIONS[:4], ("full", "single_only", "no_topo_gate", EXTRA)
        )
        with patch.object(Path, "exists", return_value=False), patch.object(
            Path, "is_file", return_value=True
        ), patch("macroreact_ablation.timed") as run, patch(
            "macroreact_ablation.check_probe", return_value={}
        ), patch(
            "macroreact_ablation.first_wave", return_value=[1]
        ) as wave:
            report = preflight((EXTRA,), None, launch=True)
        names = [EXTRA, REPEATS[EXTRA]]
        self.assertEqual(list(report), names)
        self.assertEqual(
            [c.args for c in run.call_args_list],
            [(EXTRA, BASE / "probe" / name, True) for name in names],
        )
        self.assertEqual(wave.call_count, 2)

    def test_fixed_environment(self):
        """Check fixed environment."""
        with patch.dict(os.environ, API_KEY="unused", MODEL="unused"):
            env = launch_env("full", BASE)
            self.assertNotIn("API_KEY", env)
            self.assertNotIn("MODEL", env)
            self.assertEqual(
                (env["OMP_NUM_THREADS"], env["PYTHONHASHSEED"], env["DEVICE"]),
                ("1", "7", "cpu"),
            )
            old = launch_env("legacy_physics", BASE)
            self.assertFalse(oral_a.active_flags(old["TOPOMAT_ORAL_A"]))
            self.assertNotEqual(
                old["MACROREACT_CACHE_DIR"], env["MACROREACT_CACHE_DIR"]
            )

    def test_single_only_before_geometry(self):
        """Check single only before geometry."""
        for single in (True, False):
            counts = Counter()
            with patch.object(
                recipe, "construct", wraps=recipe.construct
            ) as constructed:
                out = frontier.page(
                    cell(),
                    dict(spent=[], substitutions=0),
                    set(),
                    LazyMenuAndBucketMatcher(),
                    counts,
                    lambda: True,
                    single_only=single,
                )
            expected = {"single_site"} if single else {"single_site", "wyckoff_orbit"}
            self.assertEqual({r["family"] for r, c in out}, expected)
            self.assertEqual(
                {call.args[3] for call in constructed.call_args_list}, expected
            )

    def test_legacy_prescale(self):
        """Check legacy prescale."""
        with patch.dict(os.environ, TOPOMAT_ORAL_A="off"), patch(
            "arch_v2.macroreact.recipe.prescale", side_effect=AssertionError
        ):
            rows = frontier.page(
                cell(),
                dict(spent=[], substitutions=0),
                set(),
                LazyMenuAndBucketMatcher(),
                Counter(),
                lambda: True,
            )
            self.assertTrue(rows)
            self.assertTrue(
                all(
                    a["prescale"] == 1 and a["screen_hash"] == a["edited_hash"]
                    for a, c in rows
                )
            )

    def test_trivial_only_bypass_and_energy_order(self):
        """Check trivial only bypass and energy order."""
        raw, scores = menu(7)
        scores["0"].update(
            status="reject_trivial", xbert_class="trivial", nontrivial_probability=0.01
        )
        for i, status in enumerate(
            (
                "failed_xbert",
                "reject_magnetic_moment",
                "reject_static_energy",
                "reject_odd_electron_ti",
                "failed_symmetry",
            ),
            2,
        ):
            scores[str(i)]["status"] = status
        self.assertEqual(
            [a["edited_hash"] for a, c in menus.visible(raw, scores, self.gates)], ["1"]
        )
        shown = menus.visible(raw, scores, self.gates, topology=False)
        self.assertEqual([a["edited_hash"] for a, c in shown], ["0", "1"])
        self.assertEqual(scores["0"]["status"], "reject_trivial")
        self.assertEqual(
            fast.menu_stats(shown[:1], set(), 0, topology=False)["rich"], 1
        )
        self.gates.hull.live_distance = lambda *args: 0.21
        self.assertFalse(menus.visible(raw, scores, self.gates, topology=False))

    def test_random_before_shortlisting(self):
        """Check random before shortlisting."""
        raw, scores = menu(36)
        scores["3"]["status"] = "reject_magnetic_moment"

        def draw(seed):
            """按测试条件抽取样本。"""
            return [
                a["edited_hash"]
                for a, c in menus.visible(
                    raw, scores, self.gates, rng=random.Random(seed)
                )
            ]

        expected = [str(i) for i in range(36) if i != 3]
        random.Random(7).shuffle(expected)
        self.assertEqual(draw(7), expected[:8])
        self.assertNotEqual(draw(7), draw(8))
        self.assertGreater(max(map(int, draw(7))), 24)
        self.assertEqual(len(set(draw(7))), 8)
