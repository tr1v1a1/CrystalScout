"""Offline contracts using synthetic cells, temporary files, and scripted tool results."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError, asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from pymatgen.core import Lattice, Structure

from arch_v2 import ballots
from arch_v2.assets import read, save
from arch_v2.compiler_agent import sandbox
from arch_v2.macroreact import campaign as app
from arch_v2.macroreact import (
    diagnostics,
    paths,
    ranking,
)
from arch_v2.macroreact import planner as planning
from arch_v2.macroreact.goals import FinalGoal
from arch_v2.macroreact.recipe import ALL, Recipe, RecipeCache, compile_recipe


# ===========================================================
#                 Configuration and Constants
# ===========================================================
PRED = 'def predicate(parent, action, child):\n    return child["abc"][0] < 5'


# ===========================================================
#                       Crystal Fixtures
# ===========================================================
def cell(a, symbol="Bi"):
    """按母体编号恢复对应的晶胞。"""
    return Structure(Lattice.cubic(a), ["Ca", symbol], [[0] * 3, [0.5] * 3])


def labels(p="TI_or_TCI", c="TI_or_TCI"):
    """生成样本标签。"""
    return {
        name: dict(predicted_class=tag, probabilities={})
        for name, tag in (("primitive", p), ("conventional", c))
    }


def response(name, **kwargs):
    """模拟服务响应。"""
    call = dict(
        type="function_call", call_id="offline", name=name, arguments=json.dumps(kwargs)
    )
    return dict(status="completed", output=[call])


# ===========================================================
#                       Contracts Tests
# ===========================================================
class Contracts(TestCase):
    """Exercise contracts behavior in isolation."""
    def test_sandbox_rejects_nonpublic_operations(self):
        """Check sandbox rejects nonpublic operations."""
        for code in (
            "child.keys()",
            "open('file')",
            "child.__class__",
            "predicate({}, {}, {})",
            "globals()",
        ):
            with self.assertRaises(sandbox.Rejected):
                sandbox.validate_code(ALL.replace("True", code))
        with self.assertRaises(sandbox.Rejected):
            sandbox.evaluate(ALL.replace("True", "1"), {}, {}, {})
        with self.assertRaises(sandbox.Rejected):
            sandbox.evaluate(ALL.replace("True", "len(range(50000)) > 0"), {}, {}, {})
        with self.assertRaises(sandbox.Rejected):
            sandbox.evaluate(
                ALL.replace("True", "len(parent) == 0"), {}, {}, {}, final_only=True
            )

    def test_explicit_live_guard_precedes_configuration(self):
        """Check explicit live guard precedes configuration."""
        with patch.object(os.environ, "get", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "--live"):
                planning.https_transport(live=False)
            with self.assertRaisesRegex(ValueError, "--live"):
                app.Planner(None, None, set(), "text", live=False)

    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rule = FinalGoal(
            "TI_or_TCI", PRED, elements=["Bi"], sg=[195, 230], centro=True, rank=3
        )

    def test_terminal_only_language_and_freeze(self):
        """Check terminal only language and freeze."""
        spec = asdict(self.rule)
        spec["elements"] = ["Bi"]
        g = FinalGoal.from_tool(spec)
        spec["elements"].append("Sb")
        self.assertEqual(g.elements, ("Bi",))
        with self.assertRaises(FrozenInstanceError):
            g.channel = "any"
        for name in ("parent", "action"):
            with self.assertRaisesRegex(ValueError, "child only"):
                FinalGoal("any", ALL.replace("True", f"len({name}) > 0"))
        with self.assertRaisesRegex(ValueError, "Numeric"):
            Recipe(predicate=ALL.replace("True", "max([0] + [1]) > 0"))
        self.assertTrue(
            sandbox.evaluate(ALL.replace("True", "max([], default=0) == 0"), {}, {}, {})
        )
        for opts in (
            dict(sg=[230, 1]),
            dict(rank=4),
            dict(centro=1),
            dict(elements=["Xx"]),
        ):
            with self.assertRaises(ValueError):
                FinalGoal("any", ALL, **opts)

    def test_final_judgement_and_fixed_presets(self):
        """Check final judgement and fixed presets."""
        with patch.object(
            diagnostics, "network", return_value={"periodic_rank": 3}
        ) as net:
            target = diagnostics.target
            self.assertTrue(target(cell(4), labels(), self.rule))
            self.assertFalse(target(cell(6), labels(), self.rule))
            self.assertFalse(target(cell(4, "Sb"), labels(), self.rule))
            self.assertFalse(target(cell(4), labels(c="TSM"), self.rule))
            self.assertIsNone(target(cell(4), labels(p=None), self.rule))
            self.assertTrue(
                target(
                    cell(4),
                    labels(),
                    FinalGoal(
                        "TI_or_TCI",
                        ALL,
                        elements=["Bi"],
                        sg=[195, 230],
                        centro=True,
                        rank=3,
                    ),
                )
            )
            self.assertTrue(
                target(
                    cell(4, "Sb"),
                    labels(),
                    FinalGoal(
                        "TI_or_TCI",
                        ALL,
                        centro=True,
                        rank_min=2,
                        heavy=True,
                        any_elements=["Bi", "Sb", "Te"],
                    ),
                )
            )
            errors = []
            bad = FinalGoal("any", ALL.replace("True", 'child["abc"][8] > 0'))
            self.assertIsNone(target(cell(4), labels(), bad, errors=errors))
            self.assertTrue(errors)
            with self.assertRaisesRegex(ValueError, "Final predicate failed"):
                bad.check_example(cell(4))
            self.assertIsNone(target(cell(4), labels(), None))
            net.return_value = {"periodic_rank": 2}
            self.assertFalse(target(cell(4), labels(), self.rule))

    def test_actual_saved_cells_rejudged_even_for_non_strict_rows(self):
        """Check actual saved cells rejudged even for non strict rows."""
        root = self.dir
        t = root / "terminal_batch"
        t.mkdir()
        entries, audit, dual, rows = [], [], [], []
        source = root / "raw.json"
        save(source, cell(4).as_dict())
        for i, a in enumerate((6, 4, 4)):
            cid = f"x{i}"
            dest = root / f"final{i}.json"
            save(dest, cell(a).as_dict())
            entries.append(
                dict(candidate_id=cid, final=dict(json=str(dest), sha256=cid))
            )
            dual.append(dict(labels(), id=cid, final_sha256=cid))
            rows.append(dict(candidate_id=cid, raw_path=str(source), root_id="parent"))
            audit.append(
                dict(
                    id=cid,
                    root="parent",
                    formula="CaBi",
                    framework=cid,
                    strict=i != 2,
                    ordinary=True,
                    invest=False,
                    final_sha256=cid,
                    gapped_prob=0.1,
                    mp_Ed=-0.01,
                )
            )
        save(root / "records.json", rows)
        save(t / "target_metrics.json", dict(entries=entries))
        save(t / "dual_cells.json", dual)
        save(root / "waterfree_candidate_audit.json", audit)
        save(
            root / "terminal_framework_gate.json",
            dict(
                clusters=3,
                max_exports=1,
                terminal_within_online_cap=True,
                odd_ids=[],
                exploded_ids=[],
            ),
        )
        with (
            patch.object(
                diagnostics,
                "verify_terminal",
                return_value=dict(
                    total_structures=3,
                    completed=True,
                    Y_S=3,
                    Y_T=2,
                    Y_T_invest=1,
                    settled=True,
                    release_eligible=True,
                ),
            ),
            patch.object(diagnostics, "audit_nonempty"),
            patch.object(diagnostics, "network", return_value={"periodic_rank": 3}),
        ):

            def audit_run():
                """核查测试运行记录。"""
                return diagnostics.finish_and_audit(
                    root,
                    dict(formal=3, records=[root / "records.json"]),
                    None,
                    0,
                    "healthy_target",
                    self.rule,
                    set(),
                )

            self.assertEqual(audit_run()["G"], 1)
            finals = read(root / "finals.json")
            self.assertEqual([r["goal_match"] for r in finals], [False, True, True])
            self.assertEqual([r["G"] for r in finals], [False, True, False])
            dual[1]["final_sha256"] = "other"
            save(t / "dual_cells.json", dual)
            with self.assertRaisesRegex(ValueError, "structure versions"):
                audit_run()

    def test_planner_separates_filters_and_rejects_terminal_rewrite(self):
        """Check planner separates filters and rejects terminal rewrite."""
        lib = Mock(pools={"p": ("root",)}, blind=False)
        lib.search_library.return_value = dict(roots=1, pool_id="p")
        lib.cell.return_value = cell(6, "Sb")
        route = SimpleNamespace(
            deadline=float("inf"),
            charge=lambda: True,
            required=set(),
            compile=lambda recipe, *args: (
                recipe,
                dict(status="ok", recipe_id=recipe.id),
            ),
        )
        with (
            patch.dict(os.environ, {"MODEL": "offline"}, clear=True),
            patch.object(
                planning,
                "https_transport",
                return_value=Mock(side_effect=AssertionError),
            ),
            patch.object(planning, "CompilerBudget"),
        ):
            planner = app.Planner(
                self.dir, lib, set(), "Start with Sb. End with Bi.", live=True
            )
        planner.budget.usage.return_value = dict(calls=0)
        rule = Recipe(channel="TSM")
        choice = dict(mode="local", pool_id="p", recipe_id=rule.id, spec=asdict(rule))
        planner.budget.post.side_effect = [
            response("search_library", filters={
                **{k: None for k in planning.tools()[0]["parameters"]["properties"]["filters"]["properties"]},
                "elements": ["Sb"], "any_elements": [], "centro": False,
            }),
            response(
                "compile_recipe",
                operator_mode="local",
                search_spec=asdict(rule),
                final_goal=asdict(self.rule),
            ),
            response(
                "run_route",
                operator_mode="local",
                pool_id="p",
                recipe_id=rule.id,
                wave_budget=40,
                reason="start",
            ),
            response(
                "compile_recipe",
                operator_mode="pair",
                search_spec=asdict(rule),
                final_goal=asdict(FinalGoal("any", ALL)),
            ),
            response(
                "compile_recipe", operator_mode="pair", search_spec=asdict(rule),
                final_goal=asdict(self.rule),
            ),
            response(
                "run_route",
                operator_mode="pair",
                pool_id="p",
                recipe_id=rule.id,
                wave_budget=40,
                reason="switch",
            ),
        ]
        first = planner.choose(0, route, choice, None, [])
        self.assertEqual(first["filters"]["elements"], ["Sb"])
        self.assertEqual(route.required, {"Bi"})
        self.assertEqual(planner.final_goal, self.rule)
        info = dict(dossier={}, ledger={}, hard_events=["supply"], flags=[])
        second = planner.choose(
            1, route, first, info, [dict(route=["p", "local", rule.id])]
        )
        self.assertEqual(second["mode"], "pair")
        self.assertEqual(planner.final_goal, self.rule)
        self.assertIn("frozen", planner.transcript.read_text())
        self.assertIn("final_goal", planner.base["tools"][2]["parameters"]["properties"])
        for call in planner.budget.post.call_args_list:
            self.assertLessEqual(planning.body_size(call.args[4]), app.RESERVE)

    def test_cache_identity_revalidation_and_corruption(self):
        """Check cache identity revalidation and corruption."""
        cache = RecipeCache(self.dir, " Sb root ", "commit")
        self.assertIsNone(cache.inspect())
        cache.store({"elements": ["Sb"]}, "orbit", Recipe(), self.rule, "pool")
        self.assertIn("miss", cache.status)
        self.assertIn("Stored validated opening", cache.status)
        record = RecipeCache(self.dir, "Sb root", "commit").inspect()
        self.assertEqual(record[0], self.rule)
        self.assertIsNone(RecipeCache(self.dir, "Sb root", "other").inspect())
        self.assertIsNone(
            RecipeCache(self.dir, "Sb root", "commit", ranked=True).inspect()
        )
        lib = Mock(pools={"pool": ["one"]})
        lib.search_library.return_value = dict(pool_id="pool", roots=1)
        lib.cell.return_value = cell(6, "Sb")
        route = Mock(lib=lib)
        route.compile.return_value = (Recipe(), {"status": "ok"})
        self.assertEqual(cache.load(record, route)["reason"], "cached")
        self.assertEqual(route.required, {"Bi"})
        self.assertIn("revalidated", cache.status)
        lib.search_library.return_value = dict(pool_id="changed", roots=1)
        self.assertIsNone(cache.load(record, route))
        self.assertIn("pool changed", cache.status)
        doc = read(cache.path)
        del doc["final_goal"]
        save(cache.path, doc)
        self.assertIsNone(cache.inspect())
        cache.path.write_text("{")
        self.assertIsNone(cache.inspect())
        self.assertIn("invalid", cache.status)
        with self.assertRaisesRegex(ValueError, "requires|blocks"):
            compile_recipe(
                dict(avoid_phases=["Bi"]),
                lib,
                ["root"],
                "local",
                set(),
                lambda: True,
                route=SimpleNamespace(required={"Bi"}),
            )

    def test_warm_cache_miss_never_builds_during_dispatch(self):
        """Check warm cache miss never builds during dispatch."""
        with (
            patch.object(paths, "require_bundle"),
            patch.object(app, "Library") as library_cls,
        ):
            from unittest.mock import PropertyMock

            type(library_cls.return_value).index = PropertyMock(
                side_effect=ValueError("--prepare-index")
            )
            with self.assertRaisesRegex(ValueError, "--prepare-index"):
                app.open_library()
            library_cls.assert_called_once_with(require_index=True)

    def test_opening_cannot_fall_back_to_an_unconstrained_goal(self):
        """Check opening cannot fall back to an unconstrained goal."""
        lib = Mock(pools={"p": ("root",)})
        lib.search_library.return_value = dict(roots=1, pool_id="p")
        route = SimpleNamespace(
            deadline=float("inf"), charge=lambda: True, required=set()
        )
        with (
            patch.dict(os.environ, {"MODEL": "offline"}, clear=True),
            patch.object(
                planning,
                "https_transport",
                return_value=Mock(side_effect=AssertionError),
            ),
            patch.object(planning, "CompilerBudget"),
        ):
            planner = app.Planner(self.dir, lib, set(), "test", live=True)
        planner.budget.usage.return_value = dict(calls=0)
        wrong = response(
            "compile_recipe", operator_mode="local", search_spec=asdict(Recipe())
        )
        planner.budget.post.side_effect = [
            response("search_library", filters={
                **{k: None for k in planning.tools()[0]["parameters"]["properties"]["filters"]["properties"]},
                "elements": [], "any_elements": [],
            }),
            wrong,
            wrong,
        ]
        result = planner.choose(
            0, route, dict(mode="local", pool_id="p", recipe_id="r"), None, []
        )
        self.assertIsNone(result)
        self.assertIsNone(planner.final_goal)
        self.assertIn("final_goal", planner.transcript.read_text())

    def test_offline_miss_and_missing_assets_fail_before_dispatch(self):
        """Check offline miss and missing assets fail before dispatch."""
        with (
            patch.object(paths, "CACHE_DIR", self.dir),
            patch.object(paths, "DATA_DIR", self.dir),
            patch.dict(os.environ, {"DEVELOPMENT_DIR": str(self.dir)}),
            patch.object(app, "PersistentPhysicsPool", side_effect=AssertionError),
            patch.object(planning, "https_transport", side_effect=AssertionError),
            patch.object(app, "revision_id", return_value="frozen"),
        ):
            for flags, expected in [
                (["--goal", "missing"], "--live"),
                (["--profile", "1000"], "development.json"),
                (["--goal", " ", "--live"], "empty"),
                (["--goal", "something", "--refresh-recipe"], "explicit"),
                (["--goal", "something", "--liv"], "unrecognized"),
                (["--full-default", "--live"], "offline"),
                (["--prepare-index", "--live"], "alone"),
            ]:
                err = StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                    app.main(flags)
                self.assertEqual(cm.exception.code, 2)
                self.assertIn(expected, err.getvalue())
            text = StringIO()
            with redirect_stdout(text):
                app.main(["--goal", "missing", "--cache-info"])
            self.assertIn("miss", json.loads(text.getvalue())["status"])
            self.assertEqual(list(self.dir.iterdir()), [])

    def test_profiles_and_ranking_isolation(self):
        """Check profiles and ranking isolation."""
        with (
            patch.object(app, "run_campaign", return_value={}) as run,
            patch.object(ranking, "load", side_effect=AssertionError),
            patch.object(ranking, "build", side_effect=AssertionError),
            redirect_stdout(StringIO()),
        ):
            for flags in (
                ["--use-ranking"],
                ["--full-default", "--use-ranking"],
                ["--goal", "text", "--profile", "small"],
            ):
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    app.main(flags)
            app.main(["--goal", "text", "--live", "--refresh-recipe", "--use-ranking"])
            self.assertTrue(run.call_args.kwargs["live"])
            self.assertTrue(run.call_args.kwargs["use_ranking"])
            self.assertTrue(run.call_args.kwargs["refresh"])
        self.assertEqual(
            app.PROFILES["small"].limits(),
            app.Limits(
                target_exports=150,
                formal_limit=200,
                raw_limit=200,
                generation_seconds=750,
                wall_seconds=900,
            ),
        )
        self.assertEqual(app.PROFILES["1000"].limits().formal_limit, 2000)
        self.assertEqual(app.PROFILES["goal"].limits().formal_limit, 160)

    def test_control_loop_offline_default_and_cached_goal(self):
        """Check control loop offline default and cached goal."""
        cache = RecipeCache(self.dir / "recipes_mp_full_tools", "Sb root", "frozen")
        cache.store({"elements": ["Sb"]}, "local", Recipe(), self.rule, "p")
        lib = Mock(pools={"p": ("root",)}, index_info={"hit": True}, blind=True, ranking={}, tags={})
        lib.editable.return_value = ("root",)
        lib.summary.return_value = {"editable": 1}
        lib.seeds.return_value = []
        lib.search_library.return_value = dict(pool_id="p", roots=1)
        lib.cell.return_value = cell(6, "Sb")
        for arm, task in [("default", None), ("goal", "Sb root")]:
            run = self.dir / arm
            state = dict(formal=0, healthy=[], **{k: 0 for k in ballots.COUNTERS})
            wave = dict(
                counts={},
                flags=[],
                dossier=dict(raw=0),
                ledger={},
                stop="route_exhausted",
            )
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(app, "revision_id", return_value="frozen"),
                patch.object(paths, "CACHE_DIR", self.dir),
                patch.object(app.Library, "from_geometry", return_value=lib) as opened,
                patch("arch_v2.stage_a.intake.reference_scope", side_effect=AssertionError),
                patch.object(app, "BatchGates"),
                patch.object(app, "Planner", side_effect=AssertionError),
                patch.object(planning, "https_transport", side_effect=AssertionError),
                patch.object(app, "PersistentPhysicsPool"),
                patch.object(app.state_io, "initial_state", return_value=state),
                patch.object(app.state_io, "commit"),
                patch.object(app.Route, "bind"),
                patch.object(app.Route, "bind_goal"),
                patch.object(
                    app.Route, "compile", return_value=(Recipe(), dict(status="ok"))
                ),
                patch.object(app, "run_route", return_value=wave) as dispatch,
                patch.object(
                    app,
                    "finish_and_audit",
                    return_value=dict(F=0, N=0, T=0, G=None, completed=False),
                ) as settle,
                redirect_stdout(StringIO()),
            ):
                result = app.run_campaign(run, task=task)
            opened.assert_called_once_with(panel=False)
            self.assertEqual(result["usage"]["calls"], 0)
            self.assertEqual(result["usage"]["tokens"], 0)
            contract = read(run / "contract.json")
            self.assertEqual(contract["requests"], 0)
            self.assertEqual(settle.call_args.args[4], "route_exhausted")
            self.assertIs(settle.call_args.args[5], dispatch.call_args.args[12])
            if task:
                self.assertEqual(contract["user_goal"], task)
                self.assertEqual(contract["final_goal"]["elements"], ["Bi"])
                self.assertEqual(contract["opening"]["filters"]["elements"], ["Sb"])
                self.assertEqual(settle.call_args.args[5], self.rule)
            else:
                self.assertIsNone(contract["final_goal"])
                self.assertNotIn("opening", contract)
