"""Fast search invariants, including online ballot accounting and frozen geometry."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pymatgen.core import Lattice, Structure

import _runtime as _runtime
from arch_v2 import ballots
from arch_v2.assets import read, save
from arch_v2.stage_a import fast
from arch_v2.stage_a.diagnostics import _component_edges


# ===========================================================
#                   Candidate Pair Fixtures
# ===========================================================
def pair(symbol, energy=-0.03, prob=0.97):
    """构造用于比较的候选对。"""
    cell = Structure(Lattice.cubic(4), [symbol], [[0, 0, 0]])
    rating = dict(
        live_joint_Ed_eV=energy,
        MP_Ed_eV=energy,
        nontrivial_probability=prob,
        valence_balanced=True,
        max_site_muB=0.01,
        xbert_class="TI_or_TCI",
    )
    return (
        dict(
            physics=rating,
            edited_hash=symbol,
            action_id="original",
            chem_score=0.1,
            chem_features=[0.1, 0.1, 0, 0, 22, 0.2],
            action=dict(
                operation="wyckoff_orbit",
                edits=[{"from": "Ti", "to": symbol, "sites": [0]}],
            ),
        ),
        cell,
    )


# ===========================================================
#                         Fast Checks
# ===========================================================
class FastChecks(unittest.TestCase):
    """Exercise fast checks behavior in isolation."""
    def test_session_uses_configured_ca_without_sending(self):
        """Check session uses configured ca without sending."""
        with TemporaryDirectory() as folder:
            bundle = Path(folder) / "bundle.pem"
            bundle.touch()
            for name in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
                env = {"CRYSTAL_HTTPS_PROXY": "", name: str(bundle)}
                with patch.dict(os.environ, env, clear=True):
                    with ballots.api_session("https://offline.invalid") as session:
                        self.assertFalse(session.trust_env)
                        self.assertEqual(session.verify, str(bundle))

    def test_catalog_control_separates_parents_and_costs(self):
        """Check catalog control separates parents and costs."""
        cfg = dict(api_provider_mode="catalog_control")
        ids = ["a003", "a000", "a002", "b000", "b002", "b001"]
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            for rank, expected in [
                ({"a": 1, "b": 2}, ["a003", "b000", "b002"]),
                (2, ["a003", "a000"]),
            ]:
                args = ({}, ids, rank, dest, cfg)
                r = ballots.catalog_ballot(*args, None, None)
                self.assertEqual(r["ids"], expected)
                self.assertEqual(read(dest / "choice.json"), r)
                self.assertTrue(all(r[k] == 0 for k in ballots.COUNTERS))
                with self.assertRaises(ValueError):
                    ballots.catalog_ballot(*args, "live", None)
            with self.assertRaises(ValueError):
                ballots.catalog_ballot({}, ids, 1, dest, {}, None, None)
            self.assertFalse(list(dest.glob("post_*")))

    def test_random_ballot_replays_without_changing_visible_menu(self):
        """Check random ballot replays without changing visible menu."""
        ids = [f"{tag}{i:03d}" for tag in "ab" for i in range(12)]
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "decision_03"
            dest.mkdir()

            def pick(seed):
                """选取匹配的记录。"""
                cfg = dict(api_provider_mode="catalog_control", selector="random", seed=seed)
                row = ballots.catalog_ballot(
                    {}, ids, {"a": 6, "b": 4}, dest, cfg, None, None
                )
                self.assertFalse(any(row[k] for k in ballots.COUNTERS))
                return row["ids"]

            first = pick(101)
            self.assertNotEqual(first, pick(202))
            self.assertEqual(first, pick(101))
            self.assertEqual(len(set(first)), 10)
            self.assertEqual("".join(k[0] for k in first), "aaaaaabbbb")
            self.assertTrue(set(first) <= set(ids))
            self.assertEqual(ids, sorted(ids))

    def test_local_requests_advance_pacing_without_online_usage(self):
        """Check local requests advance pacing without online usage."""
        import time

        from arch_v2.generation_loop import Limits, stop_reason

        state = dict(healthy=[], raw=0, formal=0, token_upper=0, calls=0)
        self.assertEqual(ballots.scheduling_calls(state), 0)
        state["local_rankings"] = 9
        self.assertEqual(ballots.scheduling_calls(state), 9)
        self.assertIsNone(stop_reason(state, Limits(calls=10), time.time()))
        self.assertEqual(stop_reason(state, Limits(calls=9), time.time()), "calls_limit")
        self.assertEqual(state["calls"], 0)
        self.assertEqual(ballots.scheduling_calls({"calls": 17}), 17)

    def test_flags(self):
        """Check flags."""
        self.assertFalse(fast.flags("none"))
        self.assertEqual(fast.flags("all"), fast.OPTIONS)
        for spec in ("fast", "pair", "compact,pair,"):
            with self.assertRaises(ValueError):
                fast.flags(spec)

    def test_shifts_and_formula_count(self):
        """Check shifts and formula count."""
        pool = [
            pair("Zr", -0.01),
            pair("Zr", -0.022),
            pair("Hf", -0.03, 0.70),
            pair("Si", -0.05),
            pair("Sn", 0.007),
        ]
        result = fast.menu_stats(pool, {"Si"}, -0.01)
        self.assertEqual((result["usable"], result["rich"]), (2, 1))
        self.assertEqual(fast.capacity(4, result), 2)
        self.assertEqual(fast.capacity(0, result), 0)
        stats = fast.menu_stats([pair("Si", -0.01)], set(), 0.0)
        self.assertEqual(stats["rich"], 0)
        for room in range(1, 5):
            self.assertEqual(fast.capacity(room, dict(usable=6, rich=4)), room)
            self.assertEqual(fast.capacity(room, dict(usable=0, rich=0)), 1)

    def test_shortlist_preserves_evidence_and_diversity(self):
        """Check shortlist preserves evidence and diversity."""
        raw = [
            pair(s, -0.04 + i * 0.001)
            for i, s in enumerate("Al Cu Ti Ir V Mn Ge Sn La Ce Hf Zr".split())
        ]
        raw[-1][0]["action"]["operation"] = "single_site"
        chosen = fast.shortlist(raw, set(), 0.0)
        self.assertEqual(len(chosen), 8)
        self.assertIn("Zr", [a["edited_hash"] for a, c in chosen])
        self.assertTrue(all(a["action_id"] == "original" for a, c in raw))
        self.assertEqual(fast.shortlist([], set(), 0), [])
        self.assertEqual(
            fast.shortlist([pair("Ti", -0.04, 0.6), pair("Al", -0.03)], set(), 0)[0][0][
                "edited_hash"
            ],
            "Al",
        )

    def test_released_hints(self):
        """Check released hints."""
        node = dict(energy=-0.06)
        menu = [pair("Ti", -0.02), pair("V", 0.030)]
        menu[0][0]["action_id"] = "a000"
        self.assertAlmostEqual(fast.priority(node), -0.06)
        fast.remember(dict(node=node, catalog=menu), ["a000"])
        self.assertEqual(node["remaining_estimate"], 0.03)
        self.assertGreater(fast.priority(node), 0)

    def test_paired_schema_and_receipts(self):
        """Check paired schema and receipts."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "parent.json", pair("Ti")[1].as_dict())
            plans = {
                k: dict(
                    node=dict(path=root / "parent.json", energy=-0.025, root=str(k)),
                    catalog=[pair("Zr"), pair("Hf"), pair("Al")],
                    count=1,
                )
                for k in (1, 7)
            }
            body, ids, rank = fast.prepare_group(
                [1, 7],
                plans,
                {"target_rows": []},
                root / "request",
                dict(default_reasoning_effort="medium", default_model="test"),
            )
            schema = body["text"]["format"]["schema"]
            self.assertTrue(body["text"]["format"]["strict"])
            self.assertEqual(schema["required"], ["a", "b"])
            self.assertEqual(
                schema["properties"]["b"]["items"]["enum"], ["b000", "b001", "b002"]
            )
            self.assertEqual(read(root / "request/intent.json")["requested"], rank)
            self.assertEqual(
                [x["logical_slot"] for x in read(root / "request/visible_menu.json")],
                [1, 1, 1, 7, 7, 7],
            )
            valid = ballots.parse_ballot(
                dict(a=["a002", "a000"], b=["b000"]), ids, rank
            )
            original = dict(
                ids=valid,
                status="valid",
                calls=1,
                tokens=107,
                unknown_usage=0,
                token_upper=107,
                retries=0,
            )
            result = fast.split_reply(original, [1, 7], plans)
            self.assertEqual(result[1]["ids"], ["a002", "a000"])
            self.assertEqual(result[7]["ids"], ["b000"])
            for k in ballots.COUNTERS:
                self.assertEqual(sum(x[k] for x in result.values()), original[k])
            for bad in (
                {"a": ["a000"]},
                {"a": ["a002", "a002"], "b": ["b001"]},
                {"a": ["b001"], "b": ["a002"]},
                {"a": [], "b": ["b001"]},
            ):
                with self.assertRaises(ValueError):
                    ballots.parse_ballot(bad, ids, rank)
            fail = fast.split_reply(
                dict(
                    original,
                    ids=[],
                    tokens=0,
                    unknown_usage=1,
                    token_upper=ballots.RESERVE,
                ),
                [1, 7],
                plans,
            )
            self.assertTrue(all(not part["ids"] for part in fail.values()))
            self.assertEqual(sum(part["unknown_usage"] for part in fail.values()), 1)
            single, ids, rank = fast.prepare_group(
                [1],
                plans,
                {"target_rows": []},
                root / "single",
                dict(default_reasoning_effort="medium", default_model="test"),
            )
            self.assertEqual(
                ballots.parse_ballot({"action_ids": ["a001"]}, ids, rank), ["a001"]
            )
            self.assertEqual(
                json.loads(single["input"].splitlines()[-1])["menus"]["a"]["execute"], 1
            )

    def test_negative_parent_energy_is_not_a_late_probe(self):
        """Check negative parent energy is not a late probe."""
        from collections import Counter
        from types import SimpleNamespace

        from arch_v2.stage_a.batch_control import FastMenuController

        k = "root"
        node = dict(id=k, retired=False, depth=0, energy=-0.06)
        state = dict(root_id=k)
        ctl = SimpleNamespace(
            g=dict(
                joint_hits={k: 0},
                target_rows=[],
                outer_rounds=[],
                book={k: dict(attempts=0)},
            ),
            by_root={k: [node]},
            profiles={k: dict(prototype="a")},
            probes=Counter(),
            busy=set(),
            fast={"priority"},
            guard=SimpleNamespace(remaining=lambda *args: 1),
            select_frontier=lambda *args, prefer_descendant: (
                (state, prefer_descendant),
                0,
            ),
        )

        def pick():
            """选取匹配的记录。"""
            chosen, _, why = FastMenuController.fair_choose(
                ctl, [state], 0, [], [], {"ordinary_sun": {k: 0}}, "fair_rotation"
            )
            return chosen[1], why["selection_rule"], ctl.probes[k]

        self.assertEqual(pick(), (False, "v2_fair_rotation", 0))
        ctl.g["outer_rounds"].append(
            dict(allocation=[dict(root_id=k, initialization=True, attempts=1)])
        )
        node["energy"] = 0.060
        self.assertEqual(pick(), (True, "v2_late_probe", 1))

    def test_usage_components(self):
        """Check usage components."""
        z = ballots.normalized_usage(
            dict(
                input_tokens=42,
                output_tokens=20,
                total_tokens=62,
                input_tokens_details=dict(cached_tokens=32),
                output_tokens_details=dict(reasoning_tokens=15),
            )
        )
        self.assertEqual(
            (z["total_tokens"], z["cached_input_tokens"], z["reasoning_tokens"]),
            (62, 32, 15),
        )

    def test_component_union(self):
        """Check component union."""
        rows = [(i, pair("Si")[1]) for i in range(5)]
        rows.append((5, Structure(Lattice.orthorhombic(2, 4, 8), ["Si"], [[0, 0, 0]])))
        for stride in (1, 2, 4):
            reach = {0}
            edges = [
                e for k in range(stride) for e in _component_edges((rows, k, stride))
            ]
            for _ in rows:
                for i, j in edges:
                    if i in reach or j in reach:
                        reach.update((i, j))
            self.assertEqual(reach, set(range(5)))
