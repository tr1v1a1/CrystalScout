"""Offline integration checks for blind route decisions and terminal-only scoring."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
from collections import Counter
from contextlib import redirect_stderr
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from pymatgen.core import Lattice, Structure

from arch_v2 import campaign_state
from arch_v2.assets import read, save
from arch_v2.compiler_agent import sandbox
from arch_v2.compiler_agent.protocol import RESERVE, body_size, compact
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from arch_v2.macroreact import campaign, library, paths, planner
from arch_v2.macroreact.cli import parse_args, recipe_dir
from arch_v2.macroreact.decision_protocol import validate_call
from arch_v2.macroreact.decision_tools import DecisionTools
from arch_v2.macroreact.frontier import Route, eligible_nodes
from arch_v2.macroreact.goals import FinalGoal
from arch_v2.macroreact.mp_search import MPFormulas, composition
from arch_v2.macroreact.portfolio import Portfolio, deep_first, supply_summary
from arch_v2.macroreact.recipe import ALL, MODES, Recipe, expand, page
from arch_v2.macroreact.supply import inspect_frontier, seats
from arch_v2.macroreact.tool_usage import contributions, write_usage
from arch_v2.physics.edit_geometry import view
from arch_v2.physics_worker import Science
from arch_v2.stage_a import oral_a
from arch_v2.stage_a.batch_gates import BatchGates
from arch_v2.stage_a.framework_plan import Reservations
from arch_v2.stage_a.physical_gates import DynamicJointHull
from structure_utils import structure_digest


# ===========================================================
#                       Crystal Fixtures
# ===========================================================
def cell():
    """按母体编号恢复对应的晶胞。"""
    return Structure(Lattice.orthorhombic(4, 3.8, 4.1), ["Ca", "Bi"], [[0] * 3, [0.5] * 3])


def wire(obj):
    """构造工具协议记录。"""
    return json.loads(compact(obj))


def query_args(pool, mode="local", **spec):
    """组装查询参数。"""
    return dict(
        pool_id=pool,
        operator_mode=mode,
        recipe=dict(wire(asdict(Recipe())), **spec),
        sample_limit=10,
    )


# ===========================================================
#                      Wave Ledger Tests
# ===========================================================
class WaveLedger(TestCase):
    """Exercise wave ledger behavior in isolation."""
    def test_full_campaign_preserves_recent_attempts_and_budget(self):
        """Check full campaign preserves recent attempts and budget."""
        rows = []
        for wave in range(1, 51):
            rows.append(["pafa61ccafcf2", "local", "r29794e143595", wave % 41])
            ledger = dict(left=[2000, 240000, 60000, 5400], tried=rows[:], avoid=["FeO"])
            campaign.bound_ledger(ledger, 300)
            ledger["calls_left"] = 75 - wave
            campaign.bound_ledger(ledger, 300)
            self.assertLessEqual(len(compact(ledger).encode()), 300)
            self.assertEqual(len(ledger["tried"]) + ledger.get("earlier_waves", 0), wave)
            self.assertEqual(ledger["tried"][-1][-2:], rows[-1][-2:])
            self.assertEqual(len(rows), wave)
            self.assertEqual(ledger["left"], [2000, 240000, 60000, 5400])


# ===========================================================
#                       Decisions Tests
# ===========================================================
class Decisions(TestCase):
    """Exercise decisions behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"TOPOMAT_ORAL_A": "all"}, clear=True))
        self.enterContext(patch.object(paths, "DATA_DIR", self.folder))
        self.enterContext(patch.object(paths, "CACHE_DIR", self.folder / "cache"))
        self.enterContext(patch.object(library, "DEVELOPMENT_SIZE", 1))
        root = cell()
        root.add_site_property("historical_label", [17, 42])
        save(
            self.folder / "development.json",
            dict(
                private_id=dict(
                    mbid="private_id",
                    structure=root.as_dict(),
                    gap_pbe=0.81,
                    e_hull_distance=-22,
                    topology="private_label",
                )
            ),
        )
        self.lib = library.Library.from_geometry()
        self.pool = self.lib.search_library({})["pool_id"]
        self.ids = self.lib.editable()
        self.state = campaign_state.initial_state(self.folder, self.lib.seeds(self.ids))
        self.state["mp_blind"] = True
        self.node = self.state["nodes"][0]
        self.route = Route(self.lib, float("inf"), 1000, 1000, {})
        hull = DynamicJointHull({composition("Ca"): -1, composition("Bi"): -3})
        with patch("arch_v2.stage_a.batch_gates.DynamicJointHull", return_value=hull):
            self.gates = BatchGates()
        self.gates.planning = Reservations((self.gates.raw, self.gates.input, self.gates.final))
        self.mp = MPFormulas(hull)
        self.route.context(self.state, LazyMenuAndBucketMatcher(), self.mp, None, gates=self.gates)
        self.decisions = DecisionTools()
        self.decisions.bind(self.route, 1)

    def invoke(self, name, **kwargs):
        """根据已验证的工具名执行本地决策操作。"""
        return self.decisions.invoke(name, kwargs, self.pool)

    def test_real_geometry_only_no_history(self):
        """Check real geometry only no history."""
        self.assertEqual(self.ids, ("root_0001",))
        self.assertEqual(self.lib.tags, {})
        self.assertEqual(len(self.lib.search_library({})["examples"][0]), 2)
        seeds = self.lib.seeds(self.ids)
        for marker in ("private_id", "private_label", "historical_label", "gap pbe", "-22"):
            self.assertNotIn(marker, compact(seeds))
        self.assertIsNone(seeds[0]["e_hull_distance"])
        for forbidden in (dict(dual_ti=False), dict(min_gap=0.5)):
            with self.assertRaises(ValueError):
                self.lib.search_library(forbidden)
        self.state["mp_blind"] = False
        with self.assertRaisesRegex(ValueError, "MP-only"):
            self.decisions.bind(self.route, 2)
        self.assertFalse("CaBi" in self.mp)
        self.assertTrue("Ca2" in self.mp)

    def test_strict_schema_budget_and_limits(self):
        """Check strict schema budget and limits."""
        def walk(schema):
            """遍历嵌套结构。"""
            if schema.get("type") == "object":
                self.assertEqual(set(schema["properties"]), set(schema["required"]))
                self.assertIs(schema["additionalProperties"], False)
                for value in schema["properties"].values():
                    walk(value)
            for option in schema.get("anyOf", []):
                walk(option)
            if "items" in schema:
                walk(schema["items"])

        self.assertEqual(
            [t["name"] for t in planner.tools()],
            ["search_library", "probe_route", "compile_recipe", "inspect_frontier",
             "configure_strategy", "run_route"],
        )
        self.assertIn("child_continue", compact(planner.tools()))
        for opening in (False, True):
            body = planner.prefix(opening=opening, enhanced=True, blind=True)
            self.assertEqual(compact(body), compact(planner.prefix()))
            self.assertLess(body_size(dict(body, max_output_tokens=1800)), RESERVE - 2500)
            for tool in body["tools"]:
                self.assertIs(tool["strict"], True)
                walk(tool["parameters"])
        for name, args in (
            ("probe_route", dict(query_args(self.pool), sample_limit=True)),
            ("probe_route", dict(query_args(self.pool), sample_limit=65)),
            ("probe_route", dict(query_args(self.pool), extra=0)),
            ("probe_route", query_args(self.pool, "unknown")),
            ("probe_route", query_args(self.pool, gap=1.1)),
            ("query_phase_risk", dict(elements=["Ca"] * 7, formulas=[])),
            ("inspect_failures", dict(wave_from=None, wave_to=None, gate="trivial", limit=-1)),
            ("inspect_frontier", dict(sort="private", limit=2)),
            (
                "query_precedents",
                dict(operation="any", crystal_system="other", elements=[], limit=1),
            ),
            ("configure_strategy", dict(preset="gap_proxy", reason="x", threshold=100)),
            ("configure_strategy", dict(preset="unlimited", reason="x")),
            ("guess", {}),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_call(body["tools"], name, args)
        self.assertEqual(self.decisions.history, [])
        reply = planner.bounded_reply({"samples": [{"field": "碲" * 160}] * 10})
        self.assertLessEqual(len(compact(reply).encode()), 2000)
        self.assertTrue(reply["truncated"])

    def test_shared_wave_and_rollover_only_on_exhaustion(self):
        """Check shared wave and rollover only on exhaustion."""
        mode = "ordered_2x_c"
        mix = Portfolio("local", 0, mode, 7)
        self.assertEqual(mix.target, {"local": 4, mode: 3})
        self.assertTrue(mix.guarded)
        self.assertEqual(Portfolio(mode, None, None, 7).target, mix.target)
        self.assertEqual(Portfolio(mode, None, None, 1).target[mode], 1)
        self.assertEqual(Portfolio("local", None, None, 8).target, {"local": 8})
        self.assertEqual(Portfolio("local", 0.625, mode, 8).target, {"local": 5, mode: 3})
        with self.assertRaises(ValueError):
            Portfolio("local", -1, mode, 7)
        held = Counter()
        self.assertEqual(mix.next(mix.target, set(), held), ("local", 4))
        held["local"] = 2
        self.assertEqual(mix.next(mix.target, set(), held), (mode, 3))
        mix.spent.update({"local": 2, mode: 3})
        held.clear()
        self.assertEqual(mix.next({mode}, set(), held), (None, 0))
        self.assertEqual(mix.next({mode}, {"local"}, held), (mode, 2))
        mix.spent[mode] += 2
        self.assertEqual(mix.next({mode}, {"local"}, held), (None, 0))
        rows = [
            {"operator_mode": route, "candidate_id": i, "admission": "accepted"}
            for i, route in enumerate(mix.spent.elements())
        ]
        labels = {i: {"target_hit": True, "invest": i == 0} for i in range(7)}
        report = mix.report(rows, labels)
        self.assertEqual(report["actual"][mode]["F"], 5)
        self.assertEqual(report["actual"]["local"]["I_proxy"], 1)
        with self.assertRaises(ValueError):
            mix.report(rows[1:], labels)

    def test_paired_menus_allow_one_parent_per_remaining_mixed_seat(self):
        """Check paired menus allow one parent per remaining mixed seat."""
        from arch_v2.stage_a.batch_control import paired_capacity

        mixed = Portfolio("local", 0.625, "ordered_2x_b", 8)
        self.assertEqual(paired_capacity(4, 8, 8, mixed), 8)
        self.assertEqual(paired_capacity(2, 8, 8, mixed), 4)
        self.assertEqual(paired_capacity(4, 8, 10, mixed), 6)
        self.assertEqual(paired_capacity(4, 8, 8), 6)
        self.assertEqual(paired_capacity(4, 8, 8, Portfolio("local", None, None, 8)), 6)

    def test_cached_supply_is_scoped_to_unspent_passes(self):
        """Check cached supply is scoped to unspent passes."""
        def sample(name, op, ed, matrix=None):
            """生成测试样本。"""
            return {
                "screen_hash": name, "action": {"operation": op, "matrix": matrix},
                "physics": {"MP_Ed_eV": ed, "live_joint_Ed_eV": ed},
            }, None

        samples = [
            sample("s", "single_site", -0.01),
            sample("c", "co_substitution", -0.04),
            sample("o", "wyckoff_orbit", -0.025),
            sample("b", "single_site", -0.03, [1, 2, 1]),
        ]
        self.assertEqual(sorted(samples, key=deep_first)[:2], samples[1:3])
        self.decisions.remember_supply(self.node, samples)
        self.node["spent"].append(campaign_state.stamp(samples[0][0]["action"]))
        supply = supply_summary(self.decisions, self.pool)
        self.assertEqual(supply["local"], [2, 2, -32.5, 1])
        self.assertEqual(supply["ordered_2x"], [1, 1, -30, 1])
        self.assertEqual(supply["axes_abc"], [0, 1, 0])

    def test_probe_is_read_only_real_and_sandboxed(self):
        """Check probe is read only real and sandboxed."""
        before = compact(self.state)
        with (
            patch.object(campaign, "PersistentPhysicsPool", side_effect=AssertionError),
            patch("arch_v2.stage_a.intake.reference_scope", side_effect=AssertionError),
        ):
            answer = self.invoke("probe_route", **query_args(self.pool))
            self.assertGreater(answer["feasible"], 0)
            self.assertLessEqual(answer["checked"], 10)
            self.assertEqual(answer["parents"], 1)
            self.assertEqual(answer["root_families"], 1)
            self.assertEqual(answer["physics"], "not run")
            self.assertIn("edit", answer["samples"][0])
            rejected = self.invoke(
                "probe_route", **query_args(self.pool, predicate=ALL.replace("True", "False"))
            )
            self.assertEqual(rejected["feasible"], 0)
            self.assertGreater(rejected["blocked"]["predicate"], 0)
            for code in ("open('private')", "child.__class__", "1/0 > 0", "1"):
                with self.subTest(code=code), self.assertRaises(sandbox.Rejected):
                    self.invoke(
                        "probe_route", **query_args(self.pool, predicate=ALL.replace("True", code))
                    )
        self.assertEqual(before, compact(self.state))
        self.assertFalse(self.route.stats)
        self.assertEqual(self.route.used, 0)
        self.assertFalse(self.gates.planning.counts)
        self.assertFalse(self.gates.raw.structures)
        self.assertFalse(self.route.seen.buckets)
        self.assertIsNone(self.route.book)

    def test_quota_frontier_and_fail_closed_probe(self):
        """Check quota frontier and fail closed probe."""
        c = cell()
        self.gates.raw.add(c)
        key, prim, occupied, room = seats(self.gates, c)
        self.assertEqual((occupied, room), (1, 4))
        ticket = self.gates.planning.reserve(key, prim, 4)
        row = inspect_frontier(self.route, self.pool, "crowded", 1)["rows"][0]
        self.assertEqual((row["committed"], row["in_flight"], row["room"]), (1, 4, 0))
        self.assertTrue(set(MODES) <= row["plans"].keys())
        self.assertFalse(row["plans"]["local"])
        blocked = self.invoke("probe_route", **query_args(self.pool))
        self.assertEqual(blocked["feasible"], 0)
        self.assertGreater(blocked["blocked"]["quota"], 0)
        self.gates.planning.refund(ticket, 1)
        self.assertEqual(self.invoke("probe_route", **query_args(self.pool))["feasible"], 1)
        self.assertEqual(seats(self.gates, c)[-1], 1)
        self.assertGreater(
            inspect_frontier(self.route, self.pool, "room", 1)["rows"][0]["plans"]["local"], 0
        )

    def test_precise_formula_and_directed_pair(self):
        """Check precise formula and directed pair."""
        r = Recipe(avoid_formulas=["Ca2Bi2"], avoid_swaps=["Ca>Sr"])
        self.assertEqual(r.exclusion(["Bi", "Ca"], formula="CaBi"), "recipe_avoid_formula")
        self.assertIsNone(r.exclusion(["Ca", "Bi"], formula="Ca2Bi"))
        for left, right, outcome in (("Ca", "Sr", "recipe_avoid_swap"), ("Sr", "Ca", None)):
            self.assertEqual(
                r.exclusion([right], {"edits": [{"from": left, "to": right}]}), outcome
            )
        self.assertEqual(r.id, Recipe(avoid_swaps=["Ca>Sr"], avoid_formulas=["CaBi"]).id)
        self.assertEqual(Recipe().id, "r6672aa3ff9c5")
        for swap in ("Ca>Ca", "Ca>Bogus", "Ca>Sr>Ba", "Ca-Sr"):
            with self.assertRaises(ValueError):
                Recipe(avoid_swaps=[swap])
        sample = self.invoke("probe_route", **query_args(self.pool))["samples"][0]
        limited = self.invoke(
            "probe_route", **query_args(self.pool, avoid_formulas=[sample["formula"]])
        )
        self.assertGreater(limited["blocked"]["recipe_avoid_formula"], 0)
        self.assertNotIn(sample["formula"], [r["formula"] for r in limited["samples"]])

    def test_ordered_axes_geometry_and_ancestry(self):
        """Check ordered axes geometry and ancestry."""
        c = cell()
        for mode, axis in (
            ("ordered_2x", 0),
            ("ordered_2x_b", 1),
            ("ordered_2x_c", 2),
            ("ordered_2x_shortest", 1),
        ):
            doubled, mapping = expand(c, mode)
            self.assertEqual(len(doubled), 4)
            self.assertEqual([s.specie for s in doubled], [c[i].specie for i in mapping])
            self.assertAlmostEqual(doubled.lattice.abc[axis], c.lattice.abc[axis] * 2)
            pairs = page(
                c,
                self.node,
                mode,
                Recipe(),
                self.mp,
                self.route.seen,
                Counter(),
                lambda: True,
                limit=2,
            )
            self.assertTrue(pairs)
            for item, child in pairs:
                action = item["action"]
                self.assertEqual(action["matrix"].index(2), axis)
                self.assertEqual(action["source"], [mapping[i] for i in action["images"]])
                self.assertEqual(len(child), 4)
                self.assertTrue(view(child)["space_group"])
            self.assertTrue(self.invoke("probe_route", **query_args(self.pool, mode))["feasible"])
        self.node["expanded"] = True
        blocked = self.invoke("probe_route", **query_args(self.pool, "ordered_2x_c"))
        self.assertEqual(blocked["blocked"]["supercell_size_or_ancestry"], 1)
        self.assertEqual(blocked["feasible"], 0)
        c.make_supercell([2, 2, 2])
        self.assertEqual(len(expand(c, "ordered_2x_c")[0]), 32)
        c.make_supercell([2, 1, 1])
        with self.assertRaisesRegex(ValueError, "16"):
            expand(c, "ordered_2x_b")
        collision = Structure(Lattice.cubic(4), ["Ca", "Bi"], [[0] * 3, [0.001] * 3])
        with self.assertRaises(ValueError):
            expand(collision, "ordered_2x_b")

    def child(self):
        """构造子节点。"""
        dest = self.folder / "relaxed.json"
        final = cell()
        final.scale_lattice(final.volume * 1.03)
        save(dest, final.as_dict())
        child = dict(self.node, id="child", depth=1, substitutions=1, spent=[])
        self.state["nodes"].append(child)
        self.state["healthy"].append(
            dict(
                id="child",
                root=self.ids[0],
                input_path=child["path"],
                final_path=str(dest),
                final_sha256=structure_digest(read(dest)),
            )
        )
        self.state["target_rows"].append(
            dict(
                candidate_id="child",
                root_id=self.ids[0],
                target_hit=False,
                topology=dict(predicted_class="TSM"),
                quality_passed=True,
                Ed=0.01,
            )
        )
        return child

    def test_continuation_requires_eligible_admission_and_binds_final(self):
        """Check continuation requires eligible admission and binds final."""
        args = query_args(self.pool, "child_continue")
        self.assertEqual(self.invoke("probe_route", **args)["status"], "empty")
        child = self.child()
        result = self.invoke("probe_route", **args)
        self.assertGreater(result["feasible"], 0)
        self.assertTrue(
            all(r["parent"] == "child" and r["op"] != "single_site" for r in result["samples"])
        )
        rule = Recipe()
        self.assertTrue(self.route.compile(rule, self.ids, "child_continue")[0])
        self.route.bind_goal(dict(pool_id=self.pool, mode="child_continue"), rule, None)
        self.assertEqual(list(self.route.queue), ["child"])
        self.assertAlmostEqual(
            self.route.book.parents["child", False].cell.volume, cell().volume * 1.03
        )
        node = self.route.active_nodes()[0]
        self.assertIs(child["spent"], node["spent"])
        first, _ = self.route.planned_page(node, self.gates, self.route.seen)
        self.assertTrue(first)
        final = Structure.from_dict(read(node["path"]))
        for _, c in first:
            self.assertEqual(view(c)["space_group"], view(final)["space_group"])
        for k, v in (("depth", 3), ("substitutions", 4), ("retired", True)):
            with patch.dict(child, {k: v}):
                self.assertFalse(eligible_nodes(self.state, self.ids, "child_continue"))
        for replacement in (
            dict(Ed=0.051),
            dict(quality_passed=False),
            dict(topology=dict(predicted_class="trivial")),
        ):
            with patch.dict(self.state["target_rows"][0], replacement):
                self.assertFalse(eligible_nodes(self.state, self.ids, "child_continue"))
        self.state["healthy"][0]["final_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "admitted relaxed"):
            self.invoke("probe_route", **args)

    def test_continuation_respects_live_quota_and_seen_structures(self):
        """Check continuation respects live quota and seen structures."""
        self.child()
        args = query_args(self.pool, "child_continue")
        rule = Recipe()
        self.route.compile(rule, self.ids, "child_continue")
        self.route.bind_goal(dict(pool_id=self.pool, mode="child_continue"), rule, None)
        node = self.route.active_nodes()[0]
        pairs, _ = self.route.planned_page(node, self.gates, self.route.seen)
        self.assertTrue(pairs)
        for i, (_, child) in enumerate(pairs):
            self.route.seen.add(str(i), child)
        result = self.invoke("probe_route", **args)
        self.assertGreater(result["blocked"]["reject_seen_structure"], 0)
        self.route.seen = LazyMenuAndBucketMatcher()
        for _ in range(5):
            self.gates.final.add(cell())
        self.assertEqual(self.invoke("probe_route", **args)["feasible"], 0)
        self.assertFalse(self.route.book.identities([node], ("orbit", "pair", "compensate")))

    def test_diagnostic_filling_independent_of_static_gate(self):
        """Check diagnostic filling independent of static gate."""
        c = cell()
        c.make_supercell([2, 1, 1])
        report = oral_a.diagnostic_filling(c)
        self.assertEqual(report["status"], "failed")
        for v in report["symprec_A"].values():
            self.assertEqual(v["primitive_Z"], 103)
            self.assertFalse(v["even"])
        for second, expected in (
            ((220, 4), "failed"),
            ((1, 3), "failed"),
            ((1, 4), "passed"),
            (ValueError(), "unknown"),
        ):
            with patch.object(oral_a, "_primitive_filling", side_effect=[(1, 2), second]) as check:
                got = oral_a.diagnostic_filling(c)
                self.assertEqual(got["status"], expected)
                self.assertEqual([r.args[1] for r in check.call_args_list], [0.10, 0.01])
                if second == (220, 4):
                    self.assertTrue(got["symprec_A"]["0.01"]["sg220_exception"])
        with patch.object(oral_a, "_primitive_filling", side_effect=[(1, 2), (220, 4)]):
            self.assertTrue(oral_a.ti_filling_consistent(c))

    def test_blind_worker_uses_stability_only_and_no_strict_eligibility(self):
        """Check blind worker uses stability only and no strict eligibility."""
        science = object.__new__(Science)
        science.reference = None
        science.evaluator = Mock()
        observer = Mock(rows=[dict(official_valid=True, official_hull_eV_per_atom=-0.07)])
        entry, summary = science.evaluate_search("test", observer)
        observer.evaluate.assert_called_once_with(["test"])
        science.evaluator.evaluate.assert_not_called()
        science.evaluator.calculate_sun.assert_not_called()
        self.assertTrue(summary["mp_stable"])
        self.assertIsNone(entry["official_hit"])
        topology = dict(structure_sha256="bound", predicted_class="TSM")
        entry.update(
            candidate_id="one",
            root_id=self.ids[0],
            quality_passed=True,
            topology=topology,
            final=dict(json="final", sha256="bound"),
            science=dict(structure_sha256="bound"),
        )
        path = self.folder / "result.json"
        save(path, dict(entry=entry, status="pass"))
        row = dict(
            status="pass",
            official_path=str(path),
            candidate_id="one",
            root_id=self.ids[0],
            input_path="file",
            input_sha256="input",
            substitutions=4,
        )
        with patch("aligned_quality.target_eligibility", side_effect=AssertionError):
            campaign_state.settle(
                self.state,
                [row],
                5,
                self.folder,
                Mock(decide=lambda *_: "accepted"),
                lambda *_: dict(unknown=0, rows=[dict(invest=False)]),
            )
        self.assertTrue(self.state["target_rows"][0]["target_hit"])
        self.assertTrue(read(self.folder / "invest_batch.json")["search_proxy_only"])
        self.assertEqual(self.state["book"][self.ids[0]]["hits"], 1)

    def record_final(self, cid, success):
        """登记终评结果。"""
        c = cell()
        raw_path = self.folder / (cid + "_raw.json")
        final_path = self.folder / (cid + "_final.json")
        save(raw_path, c.as_dict())
        if not success:
            c.translate_sites([1], [0.14, 0.07, 0.02])
        save(final_path, c.as_dict())
        save(final_path.with_name("static_prediction.json"), dict(m=[-0.08, 0.01]))
        action = dict(operation="wyckoff_orbit", edits=[{"from": "Sb", "to": "Bi", "sites": [1]}])
        row = dict(
            candidate_id=cid,
            root_id=self.ids[0],
            parent_id=self.ids[0],
            action=action,
            admission="accepted",
            prescreen=dict(MP_Ed_eV=-0.01, max_site_muB=0.05),
            raw_path=str(raw_path),
        )
        entry = dict(
            official_hull_eV_per_atom=-0.02 if success else 0.12,
            final=dict(json=str(final_path), sha256=structure_digest(read(final_path))),
            topology=dict(predicted_class="TSM" if success else "trivial"),
        )
        self.decisions.settle(row, entry, success)
        return row, entry

    def test_live_phase_diagnostics_and_exact_denominators(self):
        """Check live phase diagnostics and exact denominators."""
        mp = self.mp
        self.assertNotIn("CaBi", mp)
        self.assertAlmostEqual(mp.floor("CaBi")["floor_eV_atom"], -2)
        self.gates.hull.add(composition("CaBi"), -3)
        self.assertNotIn("CaBi", mp)
        self.assertEqual(mp.floor("CaBi")["phases"][0]["id"], "live")
        self.assertAlmostEqual(mp.floor("CaBi", live=False)["floor_eV_atom"], -2)
        action = dict(operation="single_site", edits=[{"from": "Sb", "to": "Bi", "sites": [1]}])
        for i, status in enumerate(
            ("reject_static_energy", "reject_magnetic_moment", "ready_for_relaxation")
        ):
            item = dict(screen_hash=str(i), action=action, family="single_site")
            if i == 2:
                self.decisions.pending_dynamic[str(i)] = 0.32
            score = dict(status=status, static_hull_eV_per_atom=0.21, max_site_muB=0.12)
            for _ in range(2):
                self.decisions.observe(self.node, item, cell(), score)
        self.record_final("ok", True)
        self.record_final("miss", False)
        out = self.invoke("query_phase_risk", elements=[], formulas=["Ca2Bi2"])["results"][0]
        self.assertEqual(out["screened"], 3)
        self.assertEqual((out["settled"], out["proxy_hits"]), (2, 1))
        self.assertEqual(set(out["rejection_rates"].values()), {0.3333})
        self.assertEqual(out["joint"]["floor_eV_atom"], -3)
        self.assertEqual(out["mp"]["floor_eV_atom"], -2)
        phase = self.invoke("query_phase_risk", elements=["Bi", "Ca"], formulas=[])["results"][0]
        self.assertEqual(phase["formation_eV_atom"][0], (-1.0, "CaBi", "live"))
        self.assertEqual(mp.strongest({"Ca"})[0], (-1.0, "CaBi", "live"))
        for elements, formulas in (([], []), (["Ca"], ["Bi"]), (["Bogus"], []), ([], ["Bogus2"])):
            with self.assertRaises(ValueError):
                self.invoke("query_phase_risk", elements=elements, formulas=formulas)
        for gate in (
            "static_energy",
            "magnetic",
            "dynamic",
            "trivial",
            "inversion_lost",
            "group_change",
            "final_energy",
            "filling",
        ):
            samples = self.invoke("inspect_failures", wave_from=1, wave_to=1, gate=gate, limit=1)[
                "samples"
            ]
            self.assertEqual(len(samples), 1, gate)
            self.assertIn(gate, samples[0]["gates"])
            self.assertIn("competitors", samples[0])
            self.assertEqual(samples[0]["parent"], self.ids[0])
            if gate == "inversion_lost":
                self.assertEqual(samples[0]["inversion"], [True, False])
                self.assertEqual(samples[0]["final_max_muB"], 0.08)
                self.assertEqual(samples[0]["final_ed"], 0.12)
                self.assertEqual(samples[0]["static_ed"], -0.01)
                self.assertEqual(set(samples[0]["final_filling"]["symprec_A"]), {"0.10", "0.01"})
        with self.assertRaises(ValueError):
            self.invoke("inspect_failures", wave_from=1, wave_to=2, gate="any", limit=2)

    def test_history_never_falls_back_to_development_bank(self):
        """Check history never falls back to development bank."""
        def query(operation="any"):
            """模拟前沿查询。"""
            return self.invoke(
                "query_precedents",
                operation=operation,
                crystal_system="orthorhombic",
                elements=["Ca"],
                limit=2,
            )["samples"]

        self.assertFalse(hasattr(campaign_state, "packed_bank"))
        self.assertEqual(query(), [])
        self.record_final("a", False)
        row, entry = self.record_final("b", True)
        self.assertEqual([r["id"] for r in query("wyckoff_orbit")], ["b", "a"])
        self.assertEqual(query("single_site"), [])
        entry["final"]["sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "Unbound"):
            self.decisions.settle(row, entry, True)
        fresh = DecisionTools()
        fresh.bind(self.route, 1)
        self.assertEqual(fresh.query_precedents("any", "any", [], 4)["samples"], [])

    def test_preset_ranking_and_ledger(self):
        """Check preset ranking and ledger."""
        known = {cell().composition.reduced_formula}
        other = cell()
        other.replace(0, "Sr")

        def ordered(mode):
            """构造按给定顺序排列的样本。"""
            report = self.invoke("configure_strategy", preset=mode, reason="paired test")
            self.assertNotIn("gap_proxy", report)
            candidates = []
            for c, e, g in ((cell(), -0.02, 0.1), (other, -0.01, 0.95)):
                score = dict(
                    live_joint_Ed_eV=e,
                    gapped_prob=g,
                    nontrivial_probability=0.92,
                    xbert_class="TI_or_TCI",
                )
                candidates.append((dict(physics=score), c))
            self.decisions.rank(candidates, known)
            return candidates[0][1].composition.reduced_formula

        self.assertEqual(ordered("conservative"), "CaBi")
        with self.assertRaises(ValueError):
            ordered("gap_proxy")
        self.assertEqual(ordered("diversity"), "SrBi")
        ordered("rescue")
        self.assertEqual(self.decisions.history[-1]["soft_tail_eV_atom"], 0.095)
        self.assertEqual(
            [r["before"] for r in self.decisions.history],
            ["balanced", "conservative", "diversity"],
        )
        self.assertEqual(self.route.used, 0)
        self.assertFalse(self.state["healthy"])
        self.assertEqual(self.mp.floor("CaBi")["floor_eV_atom"], -2)

    def planner(self, calls, *, max_calls=12):
        """构造测试用的规划器。"""
        folder = self.folder / "decisions"
        folder.mkdir()
        sequence = iter(calls)
        seen = []
        measured = None

        def simulate(body):
            """模拟决策流程。"""
            nonlocal measured
            self.assertLessEqual(body_size(body, measured), RESERVE)
            self.assertEqual(body["reasoning"], {"effort": "low"})
            item = next(sequence)
            output = []
            for name, args in item if isinstance(item, list) else [item]:
                seen.append(name)
                output.append(
                    dict(
                        type="function_call",
                        call_id="call_" + str(len(seen)),
                        name=name,
                        arguments=compact(args),
                    )
                )
            measured = (compact(body), len(body["input"]), 20)
            return dict(
                model="fixture",
                status="completed",
                output=output,
                usage=dict(input_tokens=20, output_tokens=4, total_tokens=24),
            )

        with (
            patch.dict(os.environ, MODEL="fixture", REASONING_EFFORT="low"),
            patch.object(planner, "https_transport", return_value=simulate),
        ):
            return planner.Planner(
                folder,
                self.lib,
                self.mp,
                "Nontrivial crystals",
                live=True,
                decisions=self.decisions,
                blind=True,
                call_limit=max_calls,
            )

    def requests(self):
        """读取请求记录。"""
        rule = Recipe()
        fields = planner.tools(enhanced=True)[0]["parameters"]["properties"]["filters"][
            "properties"
        ]
        filters = {k: [] if k in ("elements", "any_elements") else None for k in fields}
        search = ("search_library", dict(filters=filters))
        compile_call = (
            "compile_recipe",
            dict(
                operator_mode="orbit",
                search_spec=wire(asdict(rule)),
                final_goal=wire(asdict(FinalGoal("any", ALL))),
            ),
        )
        run = (
            "run_route",
            dict(
                operator_mode="orbit",
                pool_id=self.pool,
                recipe_id=rule.id,
                wave_budget=40,
                reason="tested on eligible parents",
            ),
        )
        return search, compile_call, run

    def test_scripted_tools_first_pass_recovery_and_terminal_attribution(self):
        """Check scripted tools first pass recovery and terminal attribution."""
        search, compile_call, run = self.requests()
        p = self.planner(
            [
                search,
                ("probe_route", query_args(self.pool, predicate=ALL.replace("True", "open('x')"))),
                ("probe_route", query_args(self.pool, "orbit")),
                ("configure_strategy", dict(preset="diversity", reason="more families")),
                compile_call,
                run,
                ("inspect_frontier", dict(sort="room", limit=1)),
                ("configure_strategy", {"preset":"balanced","reason":"recheck supply"}),
                ("compile_recipe", dict(compile_call[1], final_goal=None)),
                run,
            ]
        )
        start = dict(mode="local", pool_id=self.pool, recipe_id=None)
        choice = p.choose(0, self.route, start, None, [])
        self.assertEqual(choice["mode"], "orbit")
        self.assertEqual(p.usage()["calls"], 6)
        self.assertEqual(p.final_goal, FinalGoal("any", ALL))
        self.assertEqual(p.usage()["valid_decisions"], 5)
        self.assertEqual(p.usage()["timed_requests"], 6)
        posts = sorted(p.budget.root.glob("*/post_reserved.json"))
        first, second = (read(f)["body"] for f in posts[:2])
        for post in posts:
            inputs = read(post)["body"]["input"]
            self.assertEqual(inputs[:2], first["input"][:2])
            self.assertEqual(
                sum(
                    "Nontrivial crystals" in item.get("content", "") for item in inputs
                ),
                1,
            )
        self.assertEqual(first["tools"], second["tools"])
        self.assertEqual(first["input"], second["input"][: len(first["input"])])
        self.decisions.bind(self.route, 2)
        previous = dict(
            hard_events=["phase"],
            flags=[],
            dossier={},
            ledger={},
            route=[self.pool, "orbit", Recipe().id],
        )
        p.choose(1, self.route, choice, previous, [previous])
        self.assertEqual(p.usage()["calls"], 10)
        self.assertEqual(p.usage()["tokens"], 240)
        for post in p.budget.root.glob("*/post_reserved.json"):
            body = read(post)["body"]
            self.assertEqual(compact(body["tools"]), compact(first["tools"]))
            self.assertEqual(body["input"][0], first["input"][0])
        summary = write_usage(self.folder, self.decisions, self.state)
        self.assertEqual(read(self.folder / "summary/tool_usage.json"), summary)
        self.assertIsNone(summary["terminal"])
        self.assertEqual(summary["calls"], 10)
        self.assertAlmostEqual(sum(r["share"] for r in summary["tools"].values()), 1)
        probes = summary["tools"]["probe_route"]
        self.assertEqual(probes["sandbox_pass_rate"], 0.5)
        self.assertFalse(probes["first_sandbox_ok"])
        self.assertEqual(summary["probe"]["corrected_before_run"], 1)
        self.assertEqual(summary["strategy_history"][0]["after"], "diversity")
        for name, item in summary["tools"].items():
            if name != "probe_route":
                self.assertEqual(item["success_rate"], 1, name)
        records = [
            dict(candidate_id=i, operator_mode=m, action=dict(matrix=a))
            for i, m, a in (
                ("first", "ordered_2x_shortest", [1, 2, 1]),
                ("second", "ordered_2x_c", [1, 1, 2]),
                ("third", "child_continue", None),
            )
        ]
        finals = [dict(id="first", T=True), dict(id="third", T=False)]
        counts = contributions(records, finals)
        self.assertEqual(counts["ordered_all"]["F"], 2)
        self.assertEqual(counts["axis_b"]["T_share"], 1)
        self.assertEqual(counts["axis_c"]["N"], 0)
        self.assertEqual(counts["child_continue"]["N_share"], 0.5)
        with self.assertRaises(ValueError):
            contributions(records, [dict(id="unbound", T=True)])

    def test_midpoint_parallel_calls_are_rejected_then_corrected_in_budget(self):
        """Check midpoint parallel calls are rejected then corrected in budget."""
        search, compile_call, run = self.requests()
        frontier = ("inspect_frontier", dict(sort="crowded", limit=6))
        failures = ("configure_strategy", {"preset":"rescue","reason":"skipped"})
        p = self.planner(
            [search, compile_call, run, [frontier, failures], frontier, run], max_calls=6
        )
        start = dict(mode="local", pool_id=self.pool, recipe_id=None)
        choice = p.choose(0, self.route, start, None, [])
        self.decisions.bind(self.route, 2)
        previous = dict(
            hard_events=[],
            flags=[],
            dossier={},
            ledger={},
            panel_review=True,
            route=[self.pool, "orbit", Recipe().id],
        )
        with patch.object(self.decisions, "invoke", wraps=self.decisions.invoke) as invoke:
            after = p.choose(1, self.route, choice, previous, [previous])
        invoke.assert_called_once_with("inspect_frontier", frontier[1], self.pool)
        self.assertEqual(after["reason"], run[1]["reason"])
        self.assertEqual(p.usage()["calls"], 6)
        self.assertEqual(p.usage()["tokens"], 6 * 24)
        posts = sorted(p.budget.root.glob("*/post_reserved.json"))
        body = read(posts[4])["body"]
        self.assertFalse(body["parallel_tool_calls"])
        self.assertIn("correction", json.loads(body["input"][-1]["content"]))
        self.assertNotIn("correction", json.loads(read(posts[5])["body"]["input"][-1]["content"]))
        usage = write_usage(self.folder, self.decisions, self.state)
        self.assertEqual(usage["calls"], 5)
        self.assertEqual(usage["transport_or_decode_failures"], 1)
        self.assertEqual(usage["rejected_batches"], 1)
        self.assertEqual(usage["tools"]["inspect_frontier"]["accepted"], 1)
        self.assertEqual(usage["tools"]["configure_strategy"]["calls"], 0)
        for name in ("inspect_frontier", "configure_strategy"):
            self.assertEqual(usage["tools"][name]["skipped_in_batches"], 1)

    def test_repeated_batch_does_not_apply_strategy_or_repeat_correction(self):
        """Check repeated batch does not apply strategy or repeat correction."""
        strategy = ("configure_strategy", dict(preset="rescue", reason="must never execute"))
        batch = [strategy, self.requests()[0]]
        p = self.planner([batch, batch, self.requests()[0]], max_calls=6)
        start = dict(mode="local", pool_id=self.pool, recipe_id=None)
        self.assertIsNone(p.choose(0, self.route, start, None, []))
        self.assertEqual(p.usage()["calls"], 2)
        self.assertEqual(self.decisions.preset, "balanced")
        self.assertFalse(self.decisions.history)
        posts = sorted(p.budget.root.glob("*/post_reserved.json"))
        self.assertNotIn("must never execute", compact(read(posts[1])["body"]))
        usage = write_usage(self.folder, self.decisions, self.state)
        self.assertEqual(usage["calls"], 0)
        self.assertEqual(usage["rejected_batches"], 2)

    def test_batch_on_last_request_cannot_extend_budget(self):
        """Check batch on last request cannot extend budget."""
        search, compile_call, _ = self.requests()
        p = self.planner([[search, compile_call]], max_calls=1)
        start = dict(mode="local", pool_id=self.pool, recipe_id=None)
        self.assertIsNone(p.choose(0, self.route, start, None, []))
        self.assertEqual(p.usage()["calls"], 1)
        self.assertIsNone(p.final_goal)
        self.assertFalse(planner.parallel_names([{"type": "message"}, {}], p.base["tools"]))
        unknown = dict(type="function_call", name="unknown")
        self.assertFalse(planner.parallel_names([unknown, unknown], p.base["tools"]))

    def test_blind_gap_filters_rejected_before_probe_compile_or_replay(self):
        """Check blind gap filters rejected before probe compile or replay."""
        with self.assertRaises(ValueError):
            Recipe(gap=0.01)
        self.assertTrue(Recipe().accepts({}))
        with self.assertRaises(ValueError):
            self.invoke("probe_route", **query_args(self.pool, gap=0.01))
        self.assertEqual(self.route.used, 0)
        self.assertNotIn("gap_proxy", planner.INSTRUCTIONS)
        for enhanced in (False, True):
            tools = planner.prefix(opening=True, enhanced=enhanced, blind=True)["tools"]
            _, (_, args), _ = self.requests()
            validate_call(tools, "compile_recipe", args)
            args["search_spec"]["gap"] = 0.01
            with self.assertRaises(ValueError):
                validate_call(tools, "compile_recipe", args)
            cache = campaign.RecipeCache(
                self.folder / recipe_dir(True, enhanced, True), "q", "revision"
            )
            goal = FinalGoal("any", ALL)
            with self.assertRaises(ValueError):
                cache.store({}, "local", Recipe(gap=0.01), goal, self.pool)
            cache.store({}, "local", Recipe(), goal, self.pool)
            stale = read(cache.path)
            stale["opening"]["spec"]["gap"] = 0.01
            save(cache.path, stale)
            self.assertIsNone(cache.inspect())

    def test_block_final_gap_proxy_and_cross_arm_cache(self):
        """Check block final gap proxy and cross arm cache."""
        search, compile_call, run = self.requests()
        compile_call[1]["final_goal"]["min_gap"] = 0.50
        p = self.planner([search, compile_call], max_calls=2)
        choice = p.choose(
            0, self.route, dict(mode="local", pool_id=self.pool, recipe_id=None), None, []
        )
        self.assertIsNone(choice)
        self.assertIsNone(p.final_goal)
        self.assertIn("Invalid min_gap", p.transcript.read_text())
        self.assertEqual(
            len({recipe_dir(True, t, panel) for t in (True, False) for panel in (True, False)}), 4
        )
        self.assertEqual(recipe_dir(False, False, False), "recipes")

    def test_offline_cache_miss_never_opens_physics_or_transport(self):
        """Check offline cache miss never opens physics or transport."""
        with (
            patch.object(campaign, "open_library", side_effect=AssertionError),
            patch.object(library.Library, "from_geometry", side_effect=AssertionError),
            patch.object(planner, "https_transport", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(ValueError, "No online request"):
                campaign.run_campaign(
                    self.folder / "missing", task="new", panel_pilot=True, decision_tools=True
                )
        _, opts = parse_args(["--goal", "sample", "--panel-pilot", "--decision-tools"])
        self.assertTrue(opts.mp_blind)
        self.assertFalse(opts.live)
        self.assertEqual(campaign.PROFILES["panel"].limits().formal_limit, 80)
        with redirect_stderr(StringIO()):
            for flags in (
                ["--decision-tools"],
                ["--panel-pilot"],
                ["--goal", "x", "--mp-blind", "--ranked"],
            ):
                with self.assertRaises(SystemExit):
                    parse_args(flags)

    def test_two_arms_use_same_panel_and_budget_without_api(self):
        """Check two arms use same panel and budget without API."""
        for enabled in (False, True):
            dest = self.folder / str(enabled)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("arch_v2.stage_a.intake.reference_scope", side_effect=AssertionError),
                patch.object(campaign, "Planner", side_effect=AssertionError),
                patch.object(campaign, "PersistentPhysicsPool") as workers,
                patch.object(campaign, "finish_and_audit", return_value={}),
                patch.object(
                    campaign,
                    "run_route",
                    return_value=dict(
                        counts={}, flags=[], dossier=dict(raw=0), ledger={}, stop="route_exhausted"
                    ),
                ),
            ):
                path = paths.CACHE_DIR / recipe_dir(True, True, True)
                recipe = campaign.RecipeCache(path, "test", campaign.revision_id())
                recipe.store({}, "local", Recipe(), FinalGoal("any", ALL), self.pool)
                with patch.object(library.Library, "from_geometry", return_value=self.lib):
                    result = campaign.run_campaign(
                        dest, task="test", panel_pilot=True, mp_blind=enabled
                    )
                self.assertIsNone(workers.call_args.args[1])
                self.assertIsInstance(campaign.run_route.call_args.args[4], MPFormulas)
                self.assertEqual(result["usage"]["calls"], 0)
                self.assertEqual(result["usage"]["token_upper"], 0)
                self.assertTrue(result["mp_blind"])
                self.assertEqual(read(dest / "contract.json")["wave_limit"], 2)
                self.assertEqual(read(dest / "summary/tool_usage.json")["calls"], 0)
        self.assertEqual(
            read(self.folder / "True/seeds.json"), read(self.folder / "False/seeds.json")
        )

    def test_blind_terminal_reference_only_stays_in_denominator(self):
        """Check blind terminal reference only stays in denominator."""
        from arch_v2.stage_a import settlement

        path = self.node["path"]
        sha = structure_digest(read(path))
        entry = dict(
            candidate_id="id",
            root_id=self.node["root"],
            final=dict(json=path, sha256=sha),
            official_valid=True,
            original_energy_eV_per_atom=-2.5,
            official_hull_eV_per_atom=-0.5,
            reference_novelty=dict(reference_rows=5000, composition_novel=False),
            official_hit=False,
            target_hit=False,
            topology=dict(predicted_class="TSM"),
        )
        common = dict(id="id", final_sha256=sha)
        args = (
            [entry],
            [dict(candidate_id="id")],
            [dict(common, invest=False)],
            [common],
            dict(target_ids=[]),
            "reference",
        )

        def hull():
            """构造凸包样本。"""
            return DynamicJointHull({composition("Ca"): -1, composition("Bi"): -3})

        with (
            patch.object(settlement, "DynamicJointHull", side_effect=hull),
            patch.object(settlement, "load_model", return_value=[None]),
            patch.object(settlement, "moments", return_value=(None, 0.01)),
            patch.object(settlement, "reference_scope", return_value=({"CaBi"}, 5000)),
        ):
            with self.assertRaises(AssertionError):
                settlement.terminal_rows(*args)
            _, rows, _ = settlement.terminal_rows(*args, mp_blind=True)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["reference_only"])
            self.assertNotIn("gapped_prob", rows[0])
            self.assertFalse(any(rows[0][name] for name in ("ordinary", "strict", "invest")))
            self.assertEqual(rows[0]["final_filling"]["status"], "failed")
            entry["official_hit"] = True
            with self.assertRaises(AssertionError):
                settlement.terminal_rows(*args, mp_blind=True)

    def test_blind_cache_scope_separates_preset_and_terminal_constraints(self):
        """Check blind cache scope separates preset and terminal constraints."""
        root = self.folder / "cache"
        enhanced = campaign.RecipeCache(root / recipe_dir(True, True, True), "q", "revision")
        old = campaign.RecipeCache(root / recipe_dir(True, False, True), "q", "revision")
        self.assertNotEqual(enhanced.key, old.key)
        goal = FinalGoal("any", ALL)
        enhanced.store({}, "ordered_2x_c", Recipe(), goal, self.pool, preset="rescue")
        self.assertEqual(enhanced.inspect()[1]["preset"], "rescue")
        with self.assertRaises(ValueError):
            old.store({}, "ordered_2x_c", Recipe(), goal, self.pool)
        with self.assertRaises(ValueError):
            enhanced.store({}, "orbit", Recipe(), FinalGoal("any", ALL, min_gap=0.5), self.pool)
        old.path.parent.mkdir()
        old.path.write_bytes(enhanced.path.read_bytes())
        self.assertIsNone(old.inspect())

    def test_midpoint_review_and_early_predicate_evidence(self):
        """Check midpoint review and early predicate evidence."""
        self.assertFalse(planner.needs_decision(1, dict(hard_events=[])))
        self.assertTrue(planner.needs_decision(1, dict(hard_events=[], panel_review=True)))
        rule = Recipe(predicate=ALL.replace("True", "False"))
        self.route.focused = True
        compiled, reply = self.route.compile(rule, self.ids, "orbit")
        self.assertIsNone(compiled)
        self.assertEqual(reply["status"], "empty")
        sample = self.invoke(
            "inspect_failures", wave_from=None, wave_to=None, gate="predicate", limit=1
        )["samples"][0]
        self.assertEqual(sample["parent"], self.node["id"])
        self.assertEqual(sample["operation"], "wyckoff_orbit")
        self.assertIn("formula", sample)
