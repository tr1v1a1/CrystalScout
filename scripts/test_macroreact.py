"""Small deterministic checks for the new contracts. No physics or live requests."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import random
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

from arch_v2.assets import read, save
from arch_v2.compiler_agent.protocol import RESERVE, body_size
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from arch_v2.macroreact import library, paths
from arch_v2.macroreact.diagnostics import hard_events, wave_summary
from arch_v2.macroreact.frontier import Route
from arch_v2.macroreact.goals import FinalGoal
from arch_v2.macroreact.library import Library
from arch_v2.macroreact.planner import Planner, needs_decision, prefix, tools
from arch_v2.macroreact.recipe import Recipe, RecipeCache, compile_recipe, expand, page
from arch_v2.physics.edit_geometry import editing_copy, groups_for, view
from arch_v2.stage_a.common import DATA


# ===========================================================
#                 Configuration and Constants
# ===========================================================
NARROW = dict(centro=True, heavy=True, rank_min=2, any_elements=["Bi", "Sb", "Te"])


# ===========================================================
#                        Atlas Fixture
# ===========================================================
def atlas_fixture():
    """准备材料库样本。"""
    if paths.data_file("development.json").is_file():
        return Library()
    lib = object.__new__(Library)
    cell = Structure(Lattice.cubic(4), ["Ca", "Bi"], [[0] * 3, [0.5] * 3])
    lib.rows = {
        str(k): dict(
            n=2,
            volume_per_atom=32,
            chemsys="Bi-Ca",
            structure=cell.as_dict(),
            periodic_rank=3,
            space_group=221,
            is_centrosymmetric=True,
            heavy_soc_count=1,
            has_tm_corner_sharing_triangles=False,
            e_hull_distance=0,
            formula="CaBi",
            prototype="bcc",
            gap_pbe=0.0,
        )
        for k in range(100)
    }
    lib._atlas = library.blake2b(b"fixture")
    lib.gaps = {k: int(k) % 2 for k in lib.rows}
    lib.tags = {}
    lib.pools = {}
    lib.ranking = {}
    lib.orbits = {}
    return lib


# ===========================================================
#                         Macro Tests
# ===========================================================
class MacroTests(TestCase):
    """Exercise macro tests behavior in isolation."""
    def test_local_index_reuse_and_invalidation(self):
        """Check local index reuse and invalidation."""
        atlas = atlas_fixture()
        key = atlas.select(NARROW)[0][0]
        row = atlas.rows[key]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cache = path / "index.json"

            # Use a one-root fixture so this test never populates the real index.
            def load():
                """读取并核对已有记录的适用条件。"""
                lib = object.__new__(Library)
                lib.rows = {key: row}
                lib.orbits = {}
                lib.require_index = False
                lib._atlas = library.blake2b(
                    (path / "development.json").read_bytes(), digest_size=16
                )
                lib.seeds([key])
                return lib

            save(path / "development.json", {key: row})
            save(path / "anonymous.json", dict(rows=[]))
            with (
                patch.object(paths, "CACHE_DIR", path),
                patch.object(paths, "DATA_DIR", path),
            ):
                first = load()
                self.assertFalse(first.index_info["hit"])
                with patch.object(library, "groups_for", side_effect=AssertionError):
                    again = load()
                    self.assertTrue(again.index_info["hit"])
                    self.assertEqual(first.index, again.index)
                    self.assertEqual(first.orbits, again.orbits)
                save(
                    path / "anonymous.json",
                    dict(rows=[["development", key, row["structure"]]]),
                )
                self.assertFalse(load().index_info["hit"])
                save(path / "development.json", {key: dict(row, version=2)})
                self.assertFalse(load().index_info["hit"])
                with patch.object(library, "TOLERANCES", (0.1,)):
                    self.assertFalse(load().index_info["hit"])
                cache.write_text("{")
                self.assertFalse(load().index_info["hit"])

    def test_isolated_root_rotation(self):
        """Check isolated root rotation."""
        atlas = atlas_fixture()
        subset = atlas.select({})[0][:100]
        atlas.index = {"clusters": {k: i // 3 for i, k in enumerate(subset)}}
        atlas.orbits = dict.fromkeys(subset, 1)

        def order():
            """确定本轮访问候选的先后顺序。"""
            return list(atlas.rotation(subset, Counter(), {}))

        normal = order()
        self.assertEqual(normal, order())
        with self.assertRaises(ValueError):
            atlas.restrict_to_fold(["unknown"], random.Random(101))
        atlas.restrict_to_fold(subset, random.Random(101))
        self.assertEqual(atlas.select({})[0], subset)
        pool = atlas.search_library({})
        self.assertEqual(atlas.pools[pool["pool_id"]], subset)
        first = order()
        atlas.shuffle_rng = random.Random(101)
        self.assertEqual(first, order())
        atlas.shuffle_rng = random.Random(202)
        second = order()
        self.assertNotEqual(first, second)
        for result in (first, second):
            self.assertCountEqual(normal, result)
            self.assertEqual(len({atlas.clusters[k] for k in result[:34]}), 34)

    def test_rescue_gate(self):
        """Check rescue gate."""
        counts = Counter(F=40, G=28, sg_pairs=40, inv_pairs=40, sg_change=25)

        def events(
            c=counts, last=counts, top=(), pressure=0, alerts=None, stop="wave_limit"
        ):
            """收集事件记录。"""
            return hard_events(c, last, top, pressure, alerts, stop, 40)

        healthy = dict(
            hard_events=events(last=Counter(F=40, G=35)), flags=["priority_spent"]
        )
        self.assertTrue(needs_decision(0, None))
        self.assertFalse(needs_decision(1, healthy))
        # No budget or transport exists on this instance. The gate must return before either.
        saved = Planner.__new__(Planner).choose(
            1, None, dict(mode="local"), healthy, []
        )
        self.assertEqual(saved["mode"], "local")
        self.assertEqual(events(top=[["Bi", 5]], pressure=9), [])
        self.assertEqual(events(Counter(F=40, G=19)), [])
        self.assertEqual(
            events(Counter(F=40, G=0), Counter(F=40, G=0)), ["switch_required"]
        )
        for flag, actual in [
            ("supply", events(Counter(F=8, G=7), stop="screen_or_edit_cap")),
            ("supply", events(Counter(F=0, G=0), stop="no_dispatchable_page")),
            ("yield_drop", events(Counter(F=40, G=18))),
            ("phase", events(top=[["Ca11Sb10", 5]], pressure=10)),
            ("inversion", events(Counter(F=40, G=28, inv_pairs=10, inv_loss=5))),
            ("symmetry", events(Counter(F=40, G=28, sg_pairs=10, sym_loss=5))),
            ("geometry", events(alerts={"volume_per_atom": [9, 10]})),
        ]:
            self.assertEqual(actual, [flag])
            self.assertTrue(needs_decision(1, dict(hard_events=actual)))

    def test_phase_filter_on_edits(self):
        """Check phase filter on edits."""
        fields = tools()[2]["parameters"]["properties"]["search_spec"]["properties"]
        self.assertEqual(fields["avoid"]["items"]["type"], "string")
        self.assertIn("avoid_phases", fields)
        cell = Structure(Lattice.cubic(4), ["Ca", "Bi"], [[0] * 3, [0.5] * 3])

        def edits(recipe):
            """提取编辑记录。"""
            stats = Counter()
            pairs = page(
                cell,
                dict(spent=[], substitutions=0),
                "orbit",
                recipe,
                set(),
                LazyMenuAndBucketMatcher(),
                stats,
                lambda: True,
            )
            return {c.composition.reduced_formula for _, c in pairs}, stats

        before, _ = edits(Recipe())
        rule = Recipe(avoid_phases=["Ca11Sb10", "HfTe2"])
        after, stats = edits(rule)
        self.assertIn("CaSb", before)
        self.assertNotIn("CaSb", after)
        self.assertTrue(after)
        self.assertEqual(before - after, {"CaSb"})
        self.assertGreater(stats["recipe_avoid_phase"], 0)
        self.assertEqual(rule.exclusion(["Hf", "Te", "Ti"]), "recipe_avoid_phase")
        self.assertIsNone(rule.exclusion(["Hf", "Sb"]))
        self.assertEqual(Recipe(avoid=["Sb"]).exclusion(["Hf", "Sb"]), "recipe_avoid")
        with self.assertRaises(ValueError):
            Recipe(avoid_phases=["Xx9"])

    def test_clean_and_fallback(self):
        """Check clean and fallback."""
        cell = Structure(
            Lattice.cubic(4),
            ["Sb", "Sb"],
            [[0] * 3, [0.5] * 3],
            site_properties={"magmom": [None, 0.02], "tag": [2, 3]},
        )
        clean = editing_copy(cell)
        self.assertNotIn("magmom", clean.site_properties)
        self.assertIn("magmom", cell.site_properties)
        self.assertEqual(clean.site_properties["tag"], [2, 3])
        self.assertTrue(all(view(clean)["site_has_inversion"]))
        calls = []

        def lookup(c, tol):
            """按当前输入和作用域解析名称。"""
            calls.append(tol)
            if tol == 0.1:
                raise ValueError()
            if tol == 0.2:
                return SimpleNamespace(equivalent_atoms=[0, 0], number=229)

        self.assertEqual(groups_for(cell, lookup=lookup), ([(0, 1)], 0.2, 229))
        self.assertEqual(calls, [0.1, 0.01, 0.2])
        expanded, mapping = expand(cell, "ordered_2x")
        self.assertEqual((len(expanded), mapping), (4, [0, 0, 1, 1]))

    def test_recipe_and_cache(self):
        """Check recipe and cache."""
        lib = atlas_fixture()
        ids, _ = lib.select(NARROW)
        if paths.data_file("development.json").is_file():
            self.assertEqual(sum(lib.positive(k) for k in ids), 11)
        excluded = set(read(DATA / "excluded_formulas.json"))
        spec = dict(
            predicate='def predicate(parent, action, child):\n    return child["num_sites"] <= 32'
        )
        recipe, report = compile_recipe(
            spec, lib, ids[:4], "local", excluded, lambda: True
        )
        self.assertGreater(report["hits"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            cache = RecipeCache(Path(tmp), "case", "test")
            filters = dict(NARROW, sg=[lib.rows[ids[0]]["space_group"]] * 2)
            pid = "p_fixture"
            goal = FinalGoal("any", spec["predicate"])
            cache.store(filters, "local", recipe, goal, pid)
            self.assertIsNone(RecipeCache(Path(tmp), "case", "new").inspect())
            cached_goal, first = cache.inspect()
            self.assertEqual(cached_goal, goal)
            self.assertEqual(first["recipe_id"], recipe.id)
        with self.assertRaises(ValueError):
            Recipe(
                predicate="def predicate(parent, action, child):\n    import os\n    return True"
            )

    def test_caps_and_empty_wave(self):
        """Check caps and empty wave."""
        self.assertEqual(prefix(opening=True)["input"], prefix()["input"])
        for opening in (True, False):
            self.assertLess(
                body_size(dict(prefix(opening=opening), max_output_tokens=1800)),
                RESERVE,
            )
        r = Route(None, float("inf"), 1, 1, {})
        self.assertTrue(r.charge())
        self.assertFalse(r.charge())
        r.stats.update(geometry_checked=5, reject_volume_per_atom=5)
        plans = {
            0: dict(
                node={"id": "a"},
                raw=[(dict(screen_hash=str(i)), None) for i in range(3)],
            )
        }
        r.reserve_static(plans, {})
        self.assertEqual(len(plans[0]["raw"]), 1)
        goal = FinalGoal("any", Recipe().predicate)
        a = wave_summary(r, [], dict(target_rows=[]), [], goal, [160, 22000, 6000, 720])
        self.assertIn("geometry", a["flags"])
        b = wave_summary(
            r, [], dict(target_rows=[]), [a], goal, [160, 22000, 6000, 720]
        )
        self.assertIn("switch_required", b["flags"])
