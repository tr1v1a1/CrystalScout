"""Offline library, frontier and campaign contracts with a synthetic two-site seed."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import time
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import broad_menu, operators
from arch_v2.assets import read, save
from arch_v2.macroreact import (
    campaign,
    diagnostics,
    frontier,
    library,
    paths,
    ranking,
    recipe,
)
from arch_v2.stage_a.framework_plan import IndexedTracker, Reservations, geometry_key
from arch_v2.stage_a.physical_gates import FRAMEWORK_CAP, DynamicJointHull


# ===========================================================
#                       Crystal Fixtures
# ===========================================================
def cell():
    """按母体编号恢复对应的晶胞。"""
    return Structure(Lattice.cubic(4), ["Sb", "Sb"], [[0, 0, 0], [0.5, 0.5, 0.5]])


# ===========================================================
#                        Profiles Tests
# ===========================================================
class Profiles(TestCase):
    """Exercise profiles behavior in isolation."""
    def test_budgets(self):
        """Check budgets."""
        for name, expected in (
            ("small", (150, 200, 5, 24000, 6000, 750, 900, 120)),
            ("1000", (1000, 2000, 50, 240000, 60000, 5400, 7200, 2001)),
        ):
            p = campaign.PROFILES[name]
            limits = p.limits()
            self.assertEqual(
                (
                    limits.target_exports,
                    limits.formal_limit,
                    p.waves,
                    p.edits,
                    p.static,
                    limits.generation_seconds,
                    limits.wall_seconds,
                    p.rotate,
                ),
                expected,
            )
            self.assertEqual(limits.raw_limit, limits.formal_limit)
        self.assertFalse(any(campaign.NO_USAGE.values()))

    def test_cli(self):
        """Check CLI."""
        with (
            patch.object(campaign, "run_campaign", return_value={}) as run,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            for args, profile in (
                ([], "small"),
                (["--profile", "small"], "small"),
                (["--full-default"], "1000"),
                (["--profile", "1000"], "1000"),
            ):
                campaign.main(args)
                self.assertEqual(run.call_args.args[1], profile)
            for args in (
                ["--full-default", "--profile", "small"],
                ["--check-assets", "--run-dir", "unused"],
                ["--prepare-index", "--profile", "small"],
            ):
                with self.assertRaises(SystemExit):
                    campaign.main(args)
            self.assertEqual(run.call_count, 4)


# ===========================================================
#                        Library Tests
# ===========================================================
class LibraryTests(TestCase):
    """Exercise library tests behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.enterContext(patch.dict(os.environ))
        self.enterContext(patch.object(paths, "DATA_DIR", self.root))
        self.enterContext(patch.object(paths, "CACHE_DIR", self.cache))
        self.enterContext(patch.object(library, "DEVELOPMENT_SIZE", 1))
        tier = SimpleNamespace(
            allowed_elements=("Sb", "Bi"), substitutions={"Sb": ("Bi",)}
        )
        for mod in (library, operators, broad_menu):
            self.enterContext(patch.object(mod, "get_tier", return_value=tier))
        row = dict(
            mbid="example",
            structure=cell().as_dict(),
            n=2,
            volume_per_atom=32,
            prototype="bcc",
            space_group=229,
            chemsys="Sb",
            formula="Sb",
            periodic_rank=3,
            is_centrosymmetric=True,
            heavy_soc_count=2,
            has_tm_corner_sharing_triangles=False,
            e_hull_distance=0.01,
        )
        save(self.root / "development.json", dict(example=row))
        save(self.root / "anonymous.json", dict(rows=[]))
        save(self.root / "proxy.json", {})
        (self.root / "phases.jsonl").touch()

    def test_limits(self):
        """Check limits."""
        self.assertEqual(len(library.DOMAIN), 62)
        for n, volume, ok in ((32, 38, True), (33, 38, False), (32, 38.001, False)):
            self.assertEqual(library.eligible(dict(n=n, volume_per_atom=volume)), ok)

    def test_explicit_index_path_requires_preparation(self):
        """Check explicit index path requires preparation."""
        with patch.object(campaign, "PersistentPhysicsPool") as pool:
            with self.assertRaisesRegex(ValueError, "--prepare"):
                campaign.open_library()
            pool.assert_not_called()
        self.assertFalse((self.root / "output").exists())
        self.assertFalse(self.cache.exists())

    def test_index_round_trip_and_corruption(self):
        """Check index round trip and corruption."""
        lib = campaign.open_library(prepare=True)
        self.assertFalse(lib.index_info["hit"])
        self.assertEqual(lib.editable(), ("example",))
        self.assertEqual(lib.summary()["frameworks"], 1)
        index = self.cache / "index.json"
        start = index.stat().st_mtime_ns
        cached = campaign.open_library()
        self.assertTrue(cached.index_info["hit"])
        self.assertEqual(start, index.stat().st_mtime_ns)
        self.assertEqual(cached.seeds(cached.editable())[0]["orbits"], 1)
        bad = read(index)
        bad["edits"]["example"][0] = 3
        save(index, bad)
        with self.assertRaisesRegex(ValueError, "invalid index"):
            campaign.open_library()
        self.assertEqual(read(index), bad)
        self.assertFalse(campaign.open_library(prepare=True).index_info["hit"])

    def test_stale_source_and_split(self):
        """Check stale source and split."""
        campaign.open_library(prepare=True)
        save(self.root / "anonymous.json", dict(rows=[], version=2))
        with self.assertRaisesRegex(ValueError, "stale"):
            campaign.open_library()
        save(self.root / "proxy.json", {"unrelated":{}})
        with self.assertRaisesRegex(ValueError, "split"):
            campaign.open_library()

    def test_page(self):
        """Check page."""
        route = frontier.Route(None, time.time() + 60, 10, 10, {})
        base = cell()
        node = dict(spent=[], substitutions=0)
        pairs = frontier.page(
            base,
            node,
            set(),
            campaign.LazyMenuAndBucketMatcher(),
            route.stats,
            route.charge,
        )
        self.assertEqual(
            {r["family"] for r, _ in pairs}, {"wyckoff_orbit", "single_site"}
        )
        for r, child in pairs:
            self.assertTrue(recipe.legal(child))
            self.assertEqual(geometry_key(child), geometry_key(base))
            self.assertIn("Bi", child.symbol_set)
            node["spent"].append(frontier.stamp(r["action"]))
        self.assertEqual(route.used, 2)
        self.assertEqual(
            frontier.page(
                base,
                node,
                set(),
                campaign.LazyMenuAndBucketMatcher(),
                route.stats,
                route.charge,
            ),
            [],
        )

    def test_prepare_ranked_builds_index_then_reuses_ranking(self):
        """Check prepare ranked builds index then reuses ranking."""
        from arch_v2.macroreact.cli import parse_args

        with (
            patch.object(ranking, "load", side_effect=[{"missing": 1}, {"missing": 0}]),
            patch.object(ranking, "build", return_value={"missing": 0}) as build,
            redirect_stdout(StringIO()),
        ):
            for _ in range(2):
                campaign.execute(*parse_args(["--ranked"], prepare=True))
            self.assertTrue((self.cache / "index.json").is_file())
            build.assert_called_once()

    def test_ranking_requires_opt_in_and_complete_coverage(self):
        """Check ranking requires opt in and complete coverage."""
        with (
            patch.object(ranking, "build", side_effect=AssertionError),
            patch.object(ranking, "load", return_value={"missing": 1}) as load,
        ):
            campaign.open_library(prepare=True)
            campaign.open_library()
            load.assert_not_called()
            with self.assertRaisesRegex(ValueError, "--prepare --ranked"):
                campaign.open_library(ranked=True)
            load.assert_called_once()

    def test_mock_dispatch_and_empty_settlement(self):
        """Check mock dispatch and empty settlement."""
        campaign.open_library(prepare=True)
        self.check_dispatch(None)

    def test_cached_goal_without_credentials_or_model_calls(self):
        """Check cached goal without credentials or model calls."""
        lib = library.Library.from_geometry()
        filters = {"elements": ["Sb"]}
        pool_id = lib.search_library(filters)["pool_id"]
        task = "  Start from Sb. Require Bi.  "
        cache = recipe.RecipeCache(self.cache / "recipes_mp_full_tools", task.strip(), "fixture")
        goal = campaign.FinalGoal("any", recipe.ALL, elements=["Bi"])
        cache.store(filters, "local", recipe.Recipe(), goal, pool_id)
        get = os.environ.get

        def guarded(key, *args):
            """模拟受约束的调用。"""
            if key in ("API_BASE_URL", "API_KEY", "MODEL"):
                raise AssertionError("Offline credential read")
            return get(key, *args)

        with (
            patch.object(os.environ, "get", side_effect=guarded),
            patch.object(campaign, "Planner", side_effect=AssertionError),
            patch.object(ranking, "load", side_effect=AssertionError),
        ):
            self.check_dispatch(task)
        contract = read(self.root / "output" / "contract.json")
        self.assertEqual(contract["user_goal"], task)
        self.assertEqual(contract["final_goal"]["elements"], ["Bi"])
        self.assertEqual(contract["opening"]["filters"], filters)
        wave = read(self.root / "output" / "wave_01.json")
        self.assertEqual(wave["choice"]["reason"], "cached")
        self.assertGreater(wave["initial_reach"]["N_orbit"], 0)

    def check_dispatch(self, task):
        """核对派工请求。"""
        dest = self.root / "output"

        def local_worker(kind, jobs):
            """模拟本地执行进程。"""
            if kind == "candidate":
                return [dict(job["row"], status="rejected") for job in jobs]
            self.assertEqual(kind, "screen")
            score = dict(
                status="ready_for_relaxation",
                static_hull_eV_per_atom=-0.01,
                xbert_class="TSM",
                nontrivial_probability=0.95,
                max_site_muB=0.01,
                odd_primitive=False,
                static_energy_per_atom=-1,
                valence_balanced=True,
            )
            return [{r["hash"]: score for r in chunk} for chunk in jobs]

        with (
            # The synthetic Sb-only parent would have all edits vetoed by real MP.
            patch("arch_v2.stage_a.batch_gates.DynamicJointHull", return_value=DynamicJointHull({})),
            patch.object(campaign, "open_library", side_effect=AssertionError),
            patch.object(campaign, "revision_id", return_value="fixture"),
            patch.object(campaign, "PersistentPhysicsPool") as pool,
        ):
            pool.return_value.__enter__.return_value.map.side_effect = local_worker
            result = campaign.run_campaign(dest, task=task)
        pool.assert_called_once()
        self.assertIsNone(pool.call_args.args[1])
        self.assertTrue(read(dest / "contract.json")["mp_blind"])
        self.assertEqual(pool.call_args.kwargs, dict(workers=7, rotate=120))
        self.assertGreater(result["F"], 0)
        self.assertEqual(result["N"], 0)
        self.assertTrue(result["settled"])
        self.assertFalse(result["release_eligible"])
        self.assertFalse(any(read(dest / "api_usage.json").values()))
        self.assertEqual(
            read(dest / "contract.json")["online_budget"], dict(calls=0, token_upper=0)
        )
        self.assertEqual(read(dest / "wave_01.json")["counts"]["F"], result["F"])
        self.assertEqual(read(dest / "result.json")["calls"], 0)


# ===========================================================
#                       Scheduling Tests
# ===========================================================
class Scheduling(TestCase):
    """Exercise scheduling behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.base = cell()
        self.key = geometry_key(self.base)
        self.raw = IndexedTracker({})
        self.prim = self.raw.primitive(self.key, self.base)
        self.plan = Reservations([self.raw])
        gates = SimpleNamespace(
            parent=lambda n: (self.key, self.prim, self.base), planning=self.plan
        )
        self.lib = SimpleNamespace(rotation=lambda ids, *args: ids)
        self.node = dict(id="a", root="a", depth=0)
        self.state = dict(formal=0, healthy=[], nodes=[self.node])
        self.ctl = SimpleNamespace(
            g=self.state,
            gates=gates,
            allowance=lambda root, n: n,
            formulas=set(),
            seen=None,
            stats=Counter(),
            known_formulas=set(),
            online_ed_shift=0,
        )
        self.limits = campaign.PROFILES["small"].limits()

    def wave(self, previous=None):
        """构造批次输入。"""
        route = frontier.Route(self.lib, time.time() + 60, 10, 10, {})
        route.bind(["a"], self.state, [], previous)
        return route

    def test_permanent(self):
        """Check permanent."""
        for _ in range(FRAMEWORK_CAP):
            self.raw.add(self.base)
        route = self.wave()
        with patch.object(frontier, "page") as page:
            self.assertEqual(route.plan(self.ctl, {}, None, self.limits, 1), {})
            page.assert_not_called()
        self.assertEqual(route.full, {"a"})
        self.assertFalse(self.wave(route).queue)
        self.assertEqual(route.used, 0)

    def test_temporary(self):
        """Check temporary."""
        ticket = self.plan.reserve(self.key, self.prim, FRAMEWORK_CAP)
        route = self.wave()
        with patch.object(frontier, "page", return_value=[]) as page:
            self.assertEqual(route.plan(self.ctl, {}, None, self.limits, 1), {})
            page.assert_not_called()
            self.assertIn("a", route.waiting)
            self.plan.refund(ticket, ticket.remaining)
            self.state["nodes"].append(dict(id="b", root="b", depth=0))
            new = frontier.Route(self.lib, time.time() + 60, 10, 10, {})
            new.bind(["b", "a"], self.state, [], route)
            new.plan(self.ctl, {}, None, self.limits, 1)
            self.assertEqual(
                [call.args[1]["id"] for call in page.call_args_list], ["a", "b"]
            )
            self.assertEqual(new.stats["retry_open"], 1)
            self.assertFalse(new.waiting)

    def test_static_and_edit_limits(self):
        """Check static and edit limits."""
        route = frontier.Route(None, time.time() + 60, 1, 1, {})
        self.assertTrue(route.charge())
        self.assertFalse(route.charge())
        plans = {
            0: dict(
                node=self.node,
                raw=[(dict(screen_hash=k), self.base) for k in ("one", "one", "two")],
            )
        }
        route.reserve_static(plans, {})
        self.assertEqual(len(plans[0]["raw"]), 2)
        self.assertEqual(route.pending["a"][0][0]["screen_hash"], "two")

    def test_queue_continuation(self):
        """Check queue continuation."""
        items = list(
            frontier.queue_order(
                {"single_site": iter(range(16)), "co_substitution": iter(range(16, 32))}
            )
        )
        self.assertEqual(items[:4], [16, 0, 17, 1])
        self.assertEqual(sorted(items), list(range(32)))

    def test_balanced_floor(self):
        """Check balanced floor."""
        refs = [({"Sb": 1}, -2, "Sb", "a"), ({"Bi": 1}, -4, "Bi", "b")]
        result = diagnostics.decompose({"Sb": 1, "Bi": 1}, refs)
        self.assertEqual(result["floor_eV_atom"], -3)
        self.assertEqual(result["residual"], 0)
