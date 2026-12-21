"""Offline tests of necessary predicates, reservation lifetimes and independent labels."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2.assets import save
from arch_v2.compiler_agent import sandbox
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from arch_v2.macroreact import paths, ranking
from arch_v2.macroreact.campaign import Planner, Route
from arch_v2.macroreact.frontier import Edit, Frontier, Parent, formula, plan_row
from arch_v2.macroreact.recipe import Recipe
from arch_v2.physics.crystal_primitives import public_row
from arch_v2.physics.edit_geometry import resolve, view
from arch_v2.stage_a.batch_gates import BatchGates
from arch_v2.stage_a.framework_plan import Reservations, geometry_key
from offline_tier import OfflineTierCase
from test_macroreact import atlas_fixture


# ===========================================================
#                 Configuration and Constants
# ===========================================================
PREFIX = "def predicate(parent, action, child):\n    "


# ===========================================================
#                      Predicate Fixtures
# ===========================================================
def host():
    """构造测试宿主。"""
    return Structure(Lattice.cubic(4.5), ["Ca", "Sb"], [[0] * 3, [0.5] * 3])


def fixture():
    """准备隔离的测试输入。"""
    route = Route(None, float("inf"), 100, 100, {})
    route.mode = "orbit"
    route.book = Frontier(route, Recipe())
    node = dict(id="root", root="root", depth=0, spent=[], substitutions=0)
    cell = host()
    route.book.parents["root", False] = Parent(cell, 0.1, 221, view(cell))
    route.book.by_node["root"]["orbit"] = [
        Edit("orbit", {}, str(i), i, []) for i in range(37)
    ]
    return route, node, cell


# ===========================================================
#                        Pushdown Tests
# ===========================================================
class PushdownTests(OfflineTierCase):
    """Exercise pushdown tests behavior in isolation."""
    def test_zero_false_rejections(self):
        """Check zero false rejections."""
        parent = host()
        left, primitive = view(parent), resolve(parent)[2].mapping_to_primitive
        texts = [
            "if 83 not in child['Z'] or not child['is_centrosymmetric']:\n        return False\n    return min_pair_ratio(child) > 0",
            "if child['volume'] > 0:\n        return 83 in child['Z']\n    return False",
            "return not (child['space_group'] == 221) or child['primitive_electrons'] % 2 == 1",
            "return child['volume'] < 0 or 83 in child['Z']",
            "return len(child) > 10",
            "return all(x > 0 for x in child['Z']) and 'Ca' in child['symbols']",
            "return child['site_has_inversion'][0] and 83 in child['Z']",
            """if child['volume'] > 0:
        x = True
    else:
        x = False
    return x""",
        ]
        codes = [PREFIX + t for t in texts]
        partial, full = [], []
        for kind in ("single_site", "wyckoff_orbit"):
            for atom in ("Bi", "Ca", "As", "P"):
                child = parent.copy()
                child.replace(1, atom)
                p = plan_row(left, kind, ["Ca", atom], primitive)
                if kind == "single_site" or atom == "Ca":
                    self.assertNotIn("space_group", p["child"])
                    self.assertNotIn("primitive_electrons", p["child"])
                else:
                    self.assertEqual(
                        p["child"]["primitive_electrons"],
                        view(child)["primitive_electrons"],
                    )
                partial.append(p)
                full.append(public_row(left, kind, view(child)))
        a = sandbox.run_many(codes, partial, partial=True)
        b = sandbox.run_many(codes, full)
        self.assertGreater(sum(v is False for row in a for v in row), 8)
        for approx, exact in zip(a, b):
            for v, w in zip(approx, exact):
                if v is not None:
                    self.assertIs(v, w)
            self.assertIsNone(approx[4])
            self.assertIsNone(approx[7])
        self.assertIsNone(a[0][0])
        self.assertIs(a[2][0], False)
        self.assertNotIn(
            "space_group", plan_row(left, "wyckoff_orbit", ["Ca", "Bi"])["child"]
        )

    def test_reference_and_phase(self):
        """Check reference and phase."""
        for symbols in (
            ["O", "O"],
            ["Ca", "Sb"],
            ["H", "H", "O", "O"],
            ["Sc", "Rh", "Rh", "Bi"],
        ):
            cell = Structure(
                Lattice.cubic(5), symbols, [[i / 5] * 3 for i in range(len(symbols))]
            )
            self.assertEqual(
                formula(tuple(sorted(Counter(symbols).items()))),
                cell.composition.reduced_formula,
            )
        route, n, cell = fixture()
        route.excluded = {"CaBi"}
        book = Frontier(route, Recipe(avoid=["Mg"], avoid_phases=["CaAs"]))
        book._scan(n, cell, False)
        self.assertGreater(route.stats["early_reference"], 0)
        self.assertGreater(route.stats["recipe_avoid_phase"], 0)
        self.assertGreater(route.stats["recipe_avoid"], 0)
        self.assertEqual(route.used, 0)

    def test_reservation_refund_and_permanent_skip(self):
        """Check reservation refund and permanent skip."""
        r, n, c = fixture()
        g = BatchGates()
        g.planning = Reservations([g.raw, g.input, g.final])
        k = geometry_key(c)
        ticket = g.planning.reserve(k, g.raw.primitive(k, c), 5)
        self.assertEqual(r.planned_page(n, g, None)[1], "temporary")
        self.assertEqual(len(r.book.window(n, r.mode)), 37)
        g.planning.refund(ticket, 5)
        with patch.object(r.book, "take", return_value=[]) as take:
            self.assertEqual(r.planned_page(n, g, None)[1], "open")
            take.assert_called_once()
        self.assertEqual(r.stats["retry_open"], 1)
        for _ in range(5):
            g.raw.add(c)
        self.assertEqual(r.planned_page(n, g, None)[1], "permanent")
        self.assertFalse(r.book.window(n, r.mode))
        self.assertEqual(r.used, 0)
        r.gates = g
        r.state = dict(healthy=[], outer_rounds=[], book={"root": {}}, target_rows=[])
        with patch(
            "arch_v2.macroreact.frontier.physical_protection",
            return_value={"root": {"available": 1}},
        ):
            r.book.closed.clear()
            self.assertEqual(r.book.counts([n])["N_orbit"], 0)

    def test_cursor_and_budget(self):
        """Check cursor and budget."""
        r, n, _ = fixture()
        with patch.object(r.book, "build", return_value=None):
            r.book.take(n, "orbit", None)
            self.assertEqual((r.used, r.stats["empty_with_next"]), (36, 1))
            self.assertEqual(r.book.window(n, "orbit")[0].key, "36")
            r.cap = 36
            r.book.take(n, "orbit", None)
            self.assertEqual(len(r.book.window(n, "orbit")), 1)
            r.cap += 1
            r.book.take(n, "orbit", None)
            self.assertFalse(r.book.window(n, "orbit"))
        self.assertFalse(r.book.counts([n])["N_orbit"])
        r.book.cut = True
        self.assertIsNone(r.book.counts([n])["N_pair"])

    def test_action_identity_and_guard(self):
        """Check action identity and guard."""
        r, n, c = fixture()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "cell.json"
            save(p, c.as_dict())
            nodes = [dict(n, id=k, root=k, path=str(p)) for k in ("a", "b", "dead")]
            nodes[-1]["depth"] = 3
            r.context(dict(nodes=nodes), LazyMenuAndBucketMatcher(), set(), {})
            spec = Recipe()
            self.assertEqual(
                r.compile(spec, ["a"], "orbit", ["a", "b"])[1]["status"], "narrowed"
            )
            self.assertTrue(r.compile(spec, ["a"], "orbit", ["a", "dead"])[0])
            self.assertTrue(r.compile(spec, ["b"], "orbit", ["a"])[0])

    def test_expansion_and_required_composition_limits(self):
        """Check expansion and required composition limits."""
        r, n, c = fixture()
        r.required = {"Bi"}
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "cell.json"
            save(p, c.as_dict())
            nodes = [
                dict(n, id="new", path=str(p)),
                dict(n, id="old", expanded=True, path=str(p)),
            ]
            r.excluded = set()
            r.book.extend(nodes)
            self.assertGreater(r.stats["early_required"], 0)
            self.assertGreater(r.book.counts(nodes[:1])["N_ordered_2x"], 0)
            self.assertEqual(r.book.counts(nodes[1:])["N_ordered_2x"], 0)
            from arch_v2.macroreact.recipe import expand

            c.make_supercell([3, 3, 1])
            with self.assertRaisesRegex(ValueError, "16"):
                expand(c, "ordered_2x")

    def test_switch_preserves_consumed_actions_by_rule(self):
        """Check switch preserves consumed actions by rule."""
        r, n, _ = fixture()
        r.recipe = r.book.rule
        with patch.object(r.book, "build", return_value=None):
            r.book.take(n, "orbit", None)
        nxt = Route(None, float("inf"), 100, 100, {})
        nxt.context({}, None, set(), {}, previous=r)
        book = Frontier(nxt, r.recipe)
        book.by_node = r.book.by_node
        self.assertEqual(book.counts([n])["N_orbit"], 1)
        self.assertEqual([e.key for e in book.order(n, "local")], ["36"])
        changed = Frontier(nxt, Recipe(channel="TSM"))
        changed.by_node = r.book.by_node
        self.assertEqual(changed.counts([n])["N_orbit"], 37)

    def test_isolated_batches(self):
        """Check isolated batches."""
        r, n, c = fixture()
        book = Frontier(r, Recipe(predicate=PREFIX + "return 83 in child['Z']"))
        left = view(c)
        row = plan_row(left, "single_site", ["Ca", "As"])
        start = monotonic()
        with patch.object(
            sandbox.subprocess, "run", wraps=sandbox.subprocess.run
        ) as proc:
            for i in range(97):
                book.pending.append((str(i), None, row))
                if len(book.pending) == 48:
                    book._flush()
            book._flush()
            self.assertEqual(proc.call_count, 3)
        print(
            "isolated",
            r.stats["plan_rows"],
            proc.call_count,
            round(monotonic() - start, 4),
        )
        self.assertEqual(r.stats["early_predicate"], 97)

    def test_ranking_invalidated_without_mutating_tags(self):
        """Check ranking invalidated without mutating tags."""
        lib = atlas_fixture()
        old = lib.tags.copy()
        unknown = lib.select(dict(unknown_only=True))
        ids = ranking.sources(lib)
        self.assertEqual(ids, list(unknown[0]))
        if paths.data_file("development.json").is_file():
            self.assertEqual(len(ids), 1550)
        k = ids[0]
        with (
            TemporaryDirectory() as tmp,
            patch.object(ranking.assets, "XB", Path(tmp)),
            patch.object(ranking.assets, "WEIGHTS", Path(tmp) / "model.pth"),
        ):
            ranking.assets.WEIGHTS.write_bytes(b"weights")
            (Path(tmp) / "xbert_topology_screen.py").write_text("# fixture")
            file = Path(tmp) / "rank.json"
            save(
                file,
                dict(
                    binding=ranking.binding(lib, ids),
                    labels={k: ["TI_or_TCI"] * 2, ids[1]: [None, None]},
                ),
            )
            self.assertEqual(ranking.load(lib, file)["loaded"], 1)
            self.assertEqual(lib.select(dict(unknown_only=True)), unknown)
            self.assertEqual(old, lib.tags)
            self.assertFalse(lib.positive(k))
            ranking.assets.WEIGHTS.write_bytes(b"changed")
            self.assertEqual(ranking.load(lib, file)["loaded"], 0)
            ranking.assets.WEIGHTS.write_bytes(b"weights")
            self.assertEqual(ranking.load(lib, file)["loaded"], 1)
            lib.rows[k]["structure"]["sites"][0]["abc"][0] += 0.01
            self.assertEqual(ranking.load(lib, file)["loaded"], 0)

    def test_six_calls_include_failures(self):
        """Check six calls include failures."""
        import os

        def fail(body):
            """模拟必须处理的失败路径。"""
            raise ValueError("transport")

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"MODEL": "local"}, clear=True),
            patch("arch_v2.macroreact.planner.https_transport", return_value=fail),
        ):
            planner = Planner(Path(tmp), None, set(), "test", live=True, call_limit=6)
            statuses = [
                planner.budget.post(
                    0, 0, i, 0, dict(model="local", max_output_tokens=1), fail
                )["status"]
                for i in range(7)
            ]
            self.assertEqual(statuses, ["transport_error"] * 6 + ["budget_unavailable"])
            self.assertEqual(planner.usage()["calls"], 6)
