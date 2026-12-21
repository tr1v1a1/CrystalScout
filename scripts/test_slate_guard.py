"""Offline only. Synthetic geometries, fake service and real ordered ticket checks."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import random
from collections import Counter
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import campaign_state
from arch_v2.assets import read, save
from arch_v2.compiler_agent.protocol import RESERVE, compact
from arch_v2.lazy_matcher import LazyMenuAndBucketMatcher
from arch_v2.macroreact import campaign
from arch_v2.macroreact import slate_session as api
from arch_v2.macroreact.cli import parse_args
from arch_v2.macroreact.slate_features import Drift, features, nearest_contact, strain
from arch_v2.macroreact.slate_guard import (
    Board,
    SlateGuard,
    shuffle,
    valid_static,
    validate,
)
from arch_v2.stage_a.batch_gates import BatchGates
from arch_v2.stage_a.dispatch import allocate
from arch_v2.stage_a.framework_plan import Reservations, geometry_key
from arch_v2.stage_a.physical_gates import DynamicJointHull
from structure_utils import fingerprint


# ===========================================================
#                      Exchange Fixtures
# ===========================================================
def example():
    """生成换席样本。"""
    with patch(
        "arch_v2.stage_a.batch_gates.DynamicJointHull",
        return_value=DynamicJointHull({}),
    ):
        gates = BatchGates()
    gates.reserved = gates.raw.fork()
    gates.planning = Reservations((gates.raw, gates.input, gates.final))
    gates.stats = Counter()
    plans = {}
    replies = {}
    profiles = {}
    rng = random.Random(1)
    for k in range(8):
        root = f"root_{k:04d}"
        profiles[root] = dict(sg=1, prototype=root)
        catalog = []
        coords = [[rng.random() for _ in range(3)] for _ in range(k + 2)]
        for idx, element in enumerate(("Ge", "Sn")):
            cell = Structure(Lattice.cubic(6), [element] + ["Si"] * (k + 1), coords)
            ed = (
                (0.11 - 0.02 * k if k < 3 else -0.03)
                if not idx
                else (-0.05 if k >= 3 else 0.07)
            )
            item = dict(
                action_id=str(idx),
                family="wyckoff_orbit",
                edited_hash=fingerprint(cell),
                action=dict(
                    operation="wyckoff_orbit",
                    edits=[{"from": "C", "to": element, "sites": [0]}],
                ),
                physics=dict(
                    status="ready_for_relaxation",
                    lineage=dict(prototype="1:1a"),
                    MP_Ed_eV=ed,
                    live_joint_Ed_eV=ed,
                    static_energy_per_atom=ed,
                    xbert_class="TSM",
                    nontrivial_probability=0.90,
                    max_site_muB=0.02,
                    odd_primitive=False,
                ),
            )
            catalog.append((item, cell))
        key = geometry_key(cell)
        gates.raw.structures[key] = cell
        plans[k] = dict(
            node=dict(root=root, id=root, spent=[]),
            root=dict(root_id=root),
            count=1,
            catalog=catalog,
            ticket=gates.planning.reserve(key, cell, 1),
            operator_mode="local",
        )
        replies[k] = dict(ids=["0", "1"])
    book = SimpleNamespace(closed=set(), windows={})
    ctx = SimpleNamespace(
        seen=LazyMenuAndBucketMatcher(),
        gates=gates,
        known_formulas=set(),
        formulas=set(),
        profiles=profiles,
        allowance=lambda root, n: n,
        g={"raw": 0},
        route=SimpleNamespace(lanes=lambda: {"local": SimpleNamespace(book=book)}),
    )
    return plans, replies, ctx


# ===========================================================
#                     Slate Physics Tests
# ===========================================================
class SlatePhysics(TestCase):
    """Exercise slate physics behavior in isolation."""
    def test_periodic_contact(self):
        """Check periodic contact."""
        cell = Structure(
            Lattice.cubic(10), ["Si", "Ge"], [[0.05, 0.5, 0.5], [0.9, 0.5, 0.5]]
        )
        self.assertAlmostEqual(
            nearest_contact(cell, [0], 1.0), 1.5 / (1.11 + 1.20), places=5
        )
        single = Structure(Lattice.cubic(3), ["Si"], [[0, 0, 0]])
        self.assertAlmostEqual(nearest_contact(single, [0], 0.9), 2.7 / 2.22, places=5)

    def test_signed_multisite_strain(self):
        """Check signed multisite strain."""
        changes = [
            {"from": "Si", "to": "Ge", "sites": [0, 1]},
            {"from": "Ge", "to": "Si", "sites": [2, 3]},
        ]
        self.assertGreater(strain(changes[0])["radius_pct"], 0)
        self.assertEqual(strain(changes[1])["period"], -1)
        self.assertEqual(strain(changes[1])["group"], 0)
        p, _, _ = example()
        a = dict(
            p[2]["catalog"][0][0],
            action=dict(operation="co_substitution", edits=changes),
        )
        c = Structure(
            Lattice.cubic(5),
            ["Ge", "Ge", "Si", "Si"],
            [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]],
        )
        f = features(a, c, "1r2")
        self.assertEqual((f["net"], f["op"], f["z"]), (0, "C", 32))
        changes[0]["sites"] = [0]
        self.assertLess(features(a, c, "1r2")["net"], 0)
        changes[0]["sites"] = [2]
        with self.assertRaises(ValueError):
            features(a, c, "1r2")

    def test_static_exclusion_and_insulator_check(self):
        """Check static exclusion and insulator check."""
        p, _, _ = example()
        a, c = p[0]["catalog"][0]
        self.assertTrue(valid_static(a, c, set()))
        self.assertFalse(valid_static(a, c, {c.composition.reduced_formula}))
        for key, value in [
            ("status", "reject_trivial"),
            ("MP_Ed_eV", 0.201),
            ("max_site_muB", 0.1),
            ("xbert_class", "trivial"),
            ("nontrivial_probability", float("nan")),
        ]:
            b = dict(a, physics=dict(a["physics"], **{key: value}))
            self.assertFalse(valid_static(b, c, set()))
        a["physics"]["xbert_class"] = "TI_or_TCI"
        with patch(
            "arch_v2.macroreact.slate_guard.ti_filling_consistent", return_value=False
        ):
            self.assertFalse(valid_static(a, c, set()))
        a["physics"]["odd_primitive"] = True
        self.assertFalse(valid_static(a, c, set()))

    def test_drift_observes_admitted_only(self):
        """Check drift observes admitted only."""
        p, _, _ = example()
        rec = p[0]["catalog"][0][0]
        rows = [
            dict(
                root_id="r",
                candidate_id=i,
                admission="accepted",
                action=rec["action"],
                prescreen=dict(MP_Ed_eV=0),
            )
            for i in "abcd"
        ]
        rows[-1]["admission"] = "rejected"
        rows[2]["prescreen"]["MP_Ed_eV"] = -0.07
        drift = Drift()
        drift.observe(3, rows, {"a": 0.005, "b": -0.03, "c": -0.04}, {"r": "1r1"})
        self.assertEqual(
            (drift.totals["W"], drift.blow["W"], drift.sink["W"]), (3, 2, 1)
        )
        t = drift.summary(4, dict(a="CaMg", b="AlSi", c="GeAs"))
        self.assertIn("w3 n3 B2", t)
        self.assertIn("D1 AlSi", t)
        self.assertIn("C>Ge 3/2/1", t)
        self.assertNotIn("Eall", t)
        self.assertIn(
            "EW 1/1/0 2/1/1 0/0/0",
            drift.summary(4, dict(a="CaMg", b="AlSi", c="GeAs"), opening=True),
        )

    def test_drift_bins_include_upper_edges_and_use_only_measured_events(self):
        """Check drift bins include upper edges and use only measured events."""
        drift = Drift()
        self.assertEqual(drift.energy_bands(), "")
        for i, e in enumerate((-0.025, 0, 0.010, 0.030, 0.060, 0.061)):
            drift.history[1].append(("B", 0.1, 0.1 - e, str(i), "O", "A>B", "r", e))
        self.assertEqual(
            drift.energy_bands().splitlines(),
            [
                "Eall" + " 1/1/0" * 6,
                "EO" + " 1/1/0" * 6,
            ],
        )

    def test_reserve_never_seeds_new_parent(self):
        """Check reserve never seeds new parent."""
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            state = dict(
                healthy=[],
                nodes=[],
                target_rows=[],
                mp_blind=True,
                joint_hits=Counter(),
                book={"r": {"hits": 0}},
            )
            rows = []
            for i in ("a", "b"):
                path = folder / (i + ".json")
                science = dict(structure_sha256=i)
                entry = dict(
                    candidate_id=i,
                    root_id="r",
                    search_proxy_only=True,
                    final={"sha256": i, "json": "x"},
                    official_valid=True,
                    mp_stable=True,
                    quality_passed=True,
                    science=science,
                    topology=dict(science, predicted_class="TSM"),
                    official_hull_eV_per_atom=-0.04,
                    official_hit=True,
                )
                save(path, dict(entry=entry, status="pass"))
                rows.append(
                    dict(
                        candidate_id=i,
                        root_id="r",
                        depth=1,
                        official_path=str(path),
                        input_path="f",
                        input_sha256=i,
                        substitutions=1,
                        status="pass",
                    )
                )
            rows[0]["slate_swap"] = "B0001_02"
            gate = Mock()
            gate.decide.return_value = "accepted"
            campaign_state.settle(
                state,
                rows,
                2,
                folder,
                gate,
                lambda r, h: dict(unknown=[], rows=[dict(invest=True)] * 2),
            )
            self.assertEqual(len(state["healthy"]), 2)
            self.assertEqual([x["id"] for x in state["nodes"]], ["b"])


# ===========================================================
#                     Slate Tickets Tests
# ===========================================================
class SlateTickets(TestCase):
    """Exercise slate tickets behavior in isolation."""
    def test_deterministic_unordered_pairs(self):
        """Check deterministic unordered pairs."""
        choices = [((n, "a"), (n, "b")) for n in range(5)]
        pool, groups = shuffle(choices, 1, 1)
        self.assertEqual((pool, groups), shuffle(choices, 1, 1))
        self.assertNotEqual(pool, shuffle(choices, 1, 2)[0])
        self.assertEqual(
            {frozenset(pool[i] for i in g) for g in groups},
            {frozenset(v) for v in choices},
        )
        self.assertTrue(any(pool[i][1] == "b" for i, _ in groups))
        self.assertTrue(any(pool[i][1] == "a" for i, _ in groups))

    def test_strict_validation(self):
        """Check strict validation."""
        for wrong in (
            None,
            {},
            [],
            [0],
            [False, 1],
            [0, 0],
            [0, 3],
            [-1, 1],
            [4, 1],
            [1, 2, 3],
        ):
            with self.assertRaises(ValueError):
                validate(wrong, [[0, 3], [1, 2]])
        self.assertEqual(validate([1, 3], [[0, 3], [1, 2]]), {1, 3})

    def test_dry_cross_parent_keeps_route_and_core(self):
        """Check dry cross parent keeps route and core."""
        p, r, c = example()
        before = c.gates.planning.counts.copy()
        board = Board(p, r, c, 0.5)
        pairs = board.options()
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(i[0] != j[0] for i, j in pairs))
        self.assertGreaterEqual(
            len(board.baseline) - len(pairs), 0.70 * len(board.baseline)
        )
        plans, replies, _, expected = board.trial(pairs)
        self.assertTrue(all((n, "0") in expected for n in range(3, 8)))
        self.assertEqual(c.gates.planning.counts, before)
        self.assertFalse(c.seen.buckets)
        self.assertTrue(
            all(
                not v["node"]["spent"] and v["ticket"].remaining == 1
                for v in p.values()
            )
        )
        actual = allocate(plans, replies, c.gates, c.seen, c.known_formulas, 0.5, 0)
        self.assertEqual(actual.keys(), expected)
        self.assertEqual(len(actual.choices), 8)

    def test_static_core_is_locked_before_looking_for_alternatives(self):
        """Check static core is locked before looking for alternatives."""
        p, r, c = example()
        # Three positive energies, but at F=8 only two may be reviewed.
        # The riskiest seat has no legal alternative on its own lane.
        p[0]["operator_mode"] = "ordered_2x_shortest"
        p[0]["catalog"] = p[0]["catalog"][:1]
        r[0]["ids"] = ["0"]
        board = Board(p, r, c, 0.5)
        self.assertEqual(board.risk, [(0, "0"), (1, "0")])
        self.assertEqual(board.core, {(k, "0") for k in range(2, 8)})
        self.assertEqual([i for i, _ in board.options()], [(1, "0")])
        self.assertIsNone(board.trial([((2, "0"), (3, "1"))]))
        self.assertIn((2, "0"), board.baseline)

    def test_framework_and_root_cap_and_no_route_transfer(self):
        """Check framework and root cap and no route transfer."""
        p, r, c = example()
        p[0]["operator_mode"] = "ordered_2x_shortest"
        board = Board(p, r, c, 0.5)
        self.assertIsNone(board.trial([((0, "0"), (4, "1"))]))
        self.assertFalse(board.trial([((1, "0"), (4, "1")), ((2, "0"), (4, "1"))]))
        c.allowance = lambda root, n: 1
        self.assertIsNone(board.trial([((1, "0"), (4, "1"))]))
        self.assertTrue(all(i[0] == j[0] for i, j in Board(p, r, c, 0.5).options()))
        c.allowance = lambda root, n: n
        key = p[4]["ticket"].parent_key
        c.gates.final.membership[key] = key
        c.gates.final.counts[key] = 4
        self.assertIsNone(Board(p, r, c, 0.5).trial([((1, "0"), (4, "1"))]))

    def test_sibling_hull_and_same_batch_collision(self):
        """Check sibling hull and same batch collision."""
        p, r, c = example()
        p[4]["catalog"][1][0]["physics"]["live_joint_Ed_eV"] = 0.006
        self.assertIsNone(Board(p, r, c, 0.5).trial([((1, "0"), (4, "1"))]))
        c.seen.add("old", p[3]["catalog"][1][1])
        self.assertIsNone(Board(p, r, c, 0.5).trial([((1, "0"), (3, "1"))]))

    def test_failure_or_partial_never_spends_ticket(self):
        """Check failure or partial never spends ticket."""
        p, r, c = example()
        for result in (TimeoutError(), [1], [-1, -1], None):
            channel = Mock(call_limit=10)
            if isinstance(result, Exception):
                channel.choose.side_effect = result
            else:
                channel.choose.return_value = result
            guard = SlateGuard(channel)
            guard.start_wave(1)
            with TemporaryDirectory() as d:
                a, b, swaps, keys = guard.review(Path(d), 1, p, r, c, 0.5)
                self.assertIs(a, p)
                self.assertIs(b, r)
                self.assertFalse(swaps)
                self.assertEqual(keys, [(n, "0") for n in range(8)])
                self.assertFalse(c.route.lanes()["local"].book.closed)
                self.assertEqual(channel.choose.call_count, 1)

    def test_anon_choice_and_counterfactual(self):
        """Check anon choice and counterfactual."""
        p, r, c = example()
        channel = Mock(call_limit=2)

        def choose(packet):
            """根据当前输入和已有反馈确定下一次选择。"""
            self.assertEqual(
                set(packet), {"wave", "batch", "groups", "candidates", "drift"}
            )
            for forbidden in (
                "risk",
                "rank",
                "utility",
                "original",
                "slot",
                "action_id",
                "sha",
                "slate_swap",
            ):
                self.assertNotIn(forbidden, compact(packet))
            return [
                min(group, key=lambda j: int(packet["candidates"][j].split()[-3]))
                for group in packet["groups"]
            ]

        channel.choose.side_effect = choose
        guard = SlateGuard(channel)
        guard.start_wave(1)
        with TemporaryDirectory() as d:
            a, b, swaps, keys = guard.review(Path(d), 1, p, r, c, 0.5)
            self.assertEqual(len(swaps), 2)
            self.assertEqual(len(read(Path(d) / "slate.json")["swaps"]), 2)
            self.assertEqual(len(list(Path(d).glob("B*.json"))), 2)
            self.assertEqual(
                allocate(a, b, c.gates, c.seen, c.known_formulas, 0.5, 0).keys(), keys
            )

    def test_skip_cold_prefix_empty_and_small(self):
        """Check skip cold prefix empty and small."""
        p, r, c = example()
        g = SlateGuard(Mock(call_limit=3), after_wave=20)
        with TemporaryDirectory() as d:
            g.start_wave(20)
            self.assertIsNone(g.review(Path(d), 1, p, r, c, 0.5)[-1])
            g.start_wave(21)
            self.assertFalse(
                g.review(
                    Path(d),
                    2,
                    {k: p[k] for k in range(5)},
                    {k: r[k] for k in range(5)},
                    c,
                    0.5,
                )[2]
            )
            for v in p.values():
                v["catalog"][0][0]["physics"]["MP_Ed_eV"] = 0.0
            self.assertFalse(g.review(Path(d), 3, p, r, c, 0.5)[2])
            g.channel.choose.assert_not_called()

    def test_r4_cli_boundaries(self):
        """Check R4 CLI boundaries."""
        for args in (
            ["--r4-panel", "80", "--ranked"],
            ["--r4-panel", "200", "--goal", "x"],
            ["--r4-panel", "1000", "--wake"],
            ["--r4-panel", "200", "--inspect"],
            ["--live"],
        ):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args)
        _, args = parse_args(["--r4-panel", "1000"])
        self.assertTrue(args.mp_blind and args.decision_tools and not args.live)
        for options in (
            dict(live=True),
            dict(guard=object()),
            dict(task="x"),
            dict(profile="1000"),
        ):
            with self.assertRaises(ValueError):
                campaign.run_campaign(None, r4_exports=1000, **options)


# ===========================================================
#                     Slate Protocol Tests
# ===========================================================
class SlateProtocol(TestCase):
    """Exercise slate protocol behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.sent = []

    def packet(self, i=1):
        """构造本轮换席请求。"""
        return dict(
            wave=1 + i // 3,
            batch=i,
            groups=[[0, 2], [1, 3]],
            candidates=["SiGe 221/1r5 W C>Si*1,45,0,0,1 208 110 32 -8 -6 M89"] * 4,
            drift="W 7/1/0",
        )

    def fake(self, body):
        """以本地替身模拟外部调用。"""
        self.sent.append(deepcopy(body))
        i = len(self.sent)
        inp = 3000 + 500 * (i - 1)
        return dict(
            model="mock",
            status="completed",
            usage=dict(
                input_tokens=inp,
                output_tokens=30,
                total_tokens=inp + 30,
                input_tokens_details=dict(cached_tokens=inp - 640 if i > 1 else 0),
                output_tokens_details=dict(reasoning_tokens=1),
            ),
            output=[
                dict(
                    type="function_call",
                    call_id=f"c{i}",
                    name=api.FUNCTION,
                    arguments=compact(dict(indices=[2, 1])),
                )
            ],
        )

    def client(self, name="p", send=None, **kw):
        """创建测试客户端。"""
        return api.SlateSession(
            self.root / name, "mock", "low", send or self.fake, **kw
        )

    def test_three_calls_in_one_conversation(self):
        """Check three calls in one conversation."""
        c = self.client(precheck=True)
        for i in range(1, 4):
            self.assertEqual(c.choose(self.packet(i)), [1, 2])
        self.assertEqual(len(self.sent), 3)
        for i, body in enumerate(self.sent):
            self.assertNotIn("text", body)
            self.assertNotIn("enum", compact(body["tools"]))
            self.assertEqual(len(body["tools"]), 1)
            self.assertEqual(body["tools"][0]["name"], api.FUNCTION)
            self.assertFalse(body["parallel_tool_calls"])
            self.assertEqual(body["input"][0]["role"], "developer")
            self.assertEqual(body["input"][1]["role"], "user")
            self.assertEqual(len(body["input"]), 2 + 2 * i)
            self.assertEqual(
                compact(dict(body, input=[])), compact(dict(self.sent[0], input=[]))
            )
            if i:
                self.assertEqual(
                    compact(body["input"][:-2]), compact(self.sent[i - 1]["input"])
                )
                self.assertEqual(body["input"][-2]["type"], "function_call")
                self.assertEqual(body["input"][-1]["type"], "function_call_output")
                self.assertEqual(body["input"][-1]["call_id"], f"c{i}")
        usage = c.finish()
        self.assertEqual(usage["calls"], 3)
        self.assertEqual(usage["input_tokens"] - usage["cached_input_tokens"], 4280)
        self.assertEqual(usage["output_tokens"], 90)
        self.assertEqual(usage["compactions"], 0)

    def test_repeat_and_limits(self):
        """Check repeat and limits."""
        c = self.client(call_limit=1)
        c.choose(self.packet())
        for n in (1, 2):
            with self.assertRaises(RuntimeError):
                c.choose(self.packet(n))
        self.assertEqual(len(self.sent), 1)
        for k, opts in enumerate((dict(outputs=api.OUTPUT - 1), dict(uncached=100))):
            limited = self.client(str(k), **opts)
            with self.assertRaises(RuntimeError):
                limited.choose(self.packet())
            self.assertEqual(limited.usage()["calls"], 0)
        for opts in (dict(outputs=20001), dict(uncached=90001), dict(call_limit=61)):
            with self.assertRaises(ValueError):
                self.client(**opts)

    def test_unmetered_failure_closes_session(self):
        """Check unmetered failure closes session."""
        send = Mock(side_effect=TimeoutError("offline"))
        c = self.client(send=send)
        with self.assertRaises(ValueError):
            c.choose(self.packet())
        with self.assertRaises(RuntimeError):
            c.choose(self.packet(2))
        self.assertEqual(send.call_count, 1)
        self.assertEqual(c.usage()["unknown_usage"], 1)
        self.assertEqual(c.usage()["token_upper"], RESERVE)

    def test_one_strict_call_bad_output_cannot_be_replayed(self):
        """Check one strict call bad output cannot be replayed."""
        def wrong(body):
            """构造不符合约束的响应。"""
            doc = self.fake(body)
            doc["output"] *= 2
            return doc

        c = self.client(send=wrong)
        with self.assertRaises(ValueError):
            c.choose(self.packet())
        self.assertEqual(c.usage()["calls"], 1)
        self.assertFalse(c.history)

    def test_preflight_conservative_input_bound(self):
        """Check preflight conservative input bound."""
        c = self.client(precheck=True)
        c.choose(self.packet())
        body = c.request(self.packet(2))
        bound = api.input_bound(body, c.budget.measured)
        self.assertGreater(bound, 3000)
        self.assertLess(bound, 6000)
        body["model"] = "changed"
        self.assertGreater(api.input_bound(body, c.budget.measured), bound)
        packet = self.packet(2)
        packet["drift"] = "x" * 5900
        with self.assertRaises(RuntimeError):
            c.choose(packet)
        self.assertEqual(len(self.sent), 1)

    def test_hysteresis_evacuates_whole_middle_turns(self):
        """Check hysteresis evacuates whole middle turns."""
        c = self.client()
        for i in range(1, 7):
            c.choose(self.packet(i))
        previous, n, _ = c.budget.measured
        c.budget.measured = (previous, n, RESERVE - 300)
        current = self.packet(7)
        remaining = RESERVE - len(compact(c.request(current)).encode())
        self.assertGreater(remaining, 0)
        current["drift"] += "x" * (remaining + 1)
        # The cut only occurs once the full serialized request exceeds RESERVE.
        b = c.request(current)
        self.assertEqual(c.compactions, 1)
        self.assertEqual(len(b["input"]), 4)
        self.assertEqual(b["input"][1]["content"], api.notice(self.packet(6)))
        self.assertEqual(b["input"][2]["call_id"], b["input"][3]["call_id"])

    def test_absence_of_input_filler(self):
        """Check absence of input filler."""
        text = api.developer()["content"]
        self.assertLess(len(text.encode()), 10000)
        self.assertEqual(
            len([line for line in text.splitlines() if line.startswith("Si ")]), 1
        )
        self.assertNotIn("fast.utility", text)
