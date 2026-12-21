"""Offline checks for reusable prompts, strict ballots and per-POST accounting."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import _runtime as _runtime
from arch_v2 import ballots, menus
from arch_v2.macroreact import planner


# ===========================================================
#                      Ballot Cache Tests
# ===========================================================
class BallotCache(unittest.TestCase):
    """Exercise ballot cache behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.config = dict(
            default_model="fixture",
            default_reasoning_effort="none",
            api_base_url="https://offline.invalid",
            api_provider_mode="external_llm_api",
            request_timeout_seconds=1,
        )

    def prepare(self, name, count, gap=None):
        """准备任务所需的输入。"""
        folder = self.root / name
        prompt = json.dumps(dict(parent=name, published=[count], actions=[[gap]]))
        catalog = [(dict(action_id=f"a{i:03d}"), None) for i in range(count)]
        return ballots.prepare_ballot(
            folder, prompt, catalog, min(6, count), self.config
        )

    def test_static_prefix_and_exact_schema(self):
        """Check static prefix and exact schema."""
        a, _ = self.prepare("A", 2)
        b, ids = self.prepare("B", 8, 0.25)
        self.assertEqual(a["instructions"].encode(), b["instructions"].encode())
        self.assertEqual(a["prompt_cache_key"], b["prompt_cache_key"])
        self.assertNotEqual(a["input"], b["input"])
        self.assertNotIn("0.25", b["instructions"])
        for body, n in ((a, 2), (b, 8)):
            fmt = body["text"]["format"]
            self.assertTrue(fmt["strict"])
            schema = fmt["schema"]["properties"]["action_ids"]
            self.assertEqual(schema["items"]["enum"], ids[:n])
            self.assertEqual(schema["maxItems"], min(n, 6))
            self.assertIn("published", json.loads(body["input"]))
        with self.assertRaises(ValueError):
            self.prepare("A", 8)

    def test_whitelist_length_and_duplicates(self):
        """Check whitelist length and duplicates."""
        ids = ["a000", "a001", "a002"]
        for labels in ([], ids, ["a003"], ["a000", "a000"], [1], ["b000"]):
            with self.assertRaises(ValueError):
                ballots.parse_ballot(dict(action_ids=labels), ids, 2)

    def test_features_round_trip_without_gap(self):
        """Check features round trip without gap."""
        for balanced in (0, 1):
            values = [
                -0.0154321,
                1,
                0.9999999,
                0.5,
                0.1234,
                1.0,
                0,
                41.121,
                0.125,
                -0.012345,
                balanced,
                0.33333,
            ]
            row = menus.action_row("a000", "single_site", [], values)
            self.assertEqual(row[:3], ["a000", "s", []])
            decoded = [
                v / s if v is not None else None
                for v, s in zip(row[3], menus.FEATURE_SCALES, strict=True)
            ]
            self.assertEqual(decoded, values)

    def send(self, path, responses):
        """将请求交给配置的服务并返回响应。"""
        body, ids = self.prepare(path, 2)
        session = MagicMock()
        session.__enter__.return_value = session
        session.post.side_effect = responses
        budget = ballots.Budget(
            dict(calls=0, token_upper=0),
            SimpleNamespace(calls=5, tokens=100000),
            self.root / path,
        )
        with patch.object(ballots, "api_session", return_value=session):
            result = ballots.send_ballot(
                body, ids, 2, self.root / path, self.config, "fixture", budget
            )
        self.assertIn("prompt_cache_key", body)
        return result, [call.kwargs["json"] for call in session.post.call_args_list]

    def test_unsupported_cache_key_is_omitted_and_billed_conservatively(self):
        """Check unsupported cache key is omitted and billed conservatively."""
        reject = MagicMock(status_code=400)
        reject.json.return_value = dict(error=dict(param="prompt_cache_key"))
        valid = MagicMock(status_code=200)
        valid.json.return_value = dict(
            status="completed",
            model="fixture",
            usage=dict(input_tokens=15, output_tokens=5, total_tokens=20),
            output=[
                dict(
                    type="message",
                    content=[dict(type="output_text", text='{"action_ids":["a000"]}')],
                )
            ],
        )
        result, requests = self.send("one", [reject, valid])
        self.assertEqual(result["ids"], ["a000"])
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["token_upper"], ballots.RESERVE + 20)
        self.assertEqual(result["unknown_usage"], 1)
        self.assertEqual(
            requests[1],
            {k: v for k, v in requests[0].items() if k != "prompt_cache_key"},
        )
        _, more = self.send("next", [valid])
        self.assertNotIn("prompt_cache_key", more[0])

    def test_other_schema_error_is_not_retried(self):
        """Check other schema error is not retried."""
        reject = MagicMock(status_code=400)
        reject.json.return_value = dict(error=dict(param="text.format.schema"))
        result, requests = self.send("bad", [reject])
        self.assertTrue(result["fatal"])
        self.assertEqual(len(requests), 1)

    def test_leader_does_not_serialize_the_batch(self):
        """Check leader does not serialize the batch."""
        barrier = Barrier(4, timeout=3)

        def concurrent(i):
            """并发执行测试请求。"""
            barrier.wait()
            return i

        with ThreadPoolExecutor(max_workers=4) as threads:
            futures = ballots.submit_batch(
                threads, concurrent, [(i,) for i in range(4)]
            )
            self.assertEqual([f.result() for f in futures], list(range(4)))

    def test_planner_tool_order_and_prefix(self):
        """Check planner tool order and prefix."""
        for settings in ({}, {"blind": True}, {"blind": True, "enhanced": True}):
            first = planner.prefix(opening=True, **settings)
            next_turn = planner.prefix(**settings)
            self.assertEqual(first["input"], next_turn["input"])
            self.assertEqual(planner.compact(first), planner.compact(next_turn))
            self.assertEqual([t["name"] for t in first["tools"]], [
                "search_library", "probe_route", "compile_recipe", "inspect_frontier",
                "configure_strategy", "run_route",
            ])
            self.assertIn("final_goal", first["tools"][2]["parameters"]["properties"])

    def test_overlapping_requests_and_warm_denominators(self):
        """Check overlapping requests and warm denominators."""
        def post(start, end, n, cached):
            """记录请求尝试并在预算允许时调用传输层。"""
            return {
                "started": start,
                "finished": end,
                "usage": {
                    "input_tokens": n,
                    "cached_input_tokens": cached,
                    "output_tokens": 1,
                },
            }

        rows = [
            post(0, 4, 300, 0),
            post(1, 3, 100, 50),
            post(3, 5, 200, 100),
            post(9, 10, 400, 150),
        ]
        result = ballots.request_metrics(rows, 2)
        self.assertEqual(result["cache_hit_rate"], 0.3)
        self.assertEqual(result["cache_request_hit_rate"], 0.75)
        self.assertEqual(result["warm_requests"], 2)
        self.assertEqual(result["warm_cache_hit_rate"], 250 / 600)
        self.assertEqual(result["uncached_input_per_valid_decision"], 350)
        self.assertEqual(result["latency_p50_s"], 2)
        self.assertEqual(result["latency_p95_s"], 4)
        self.assertEqual(result["request_seconds"], 9)
        self.assertEqual(result["api_wall_seconds"], 6)

    def test_missing_receipt_does_not_count_as_a_miss(self):
        """Check missing receipt does not count as a miss."""
        rows = [
            {"started": 1, "finished": 2, "usage": {"input_tokens": 40}},
            {"usage": None},
        ]
        result = ballots.request_metrics(rows, 1)
        self.assertEqual(result["missing_cache_usage"], 2)
        self.assertEqual(result["timed_requests"], 1)
        for field in (
            "cached_input_tokens",
            "cache_hit_rate",
            "cache_request_hit_rate",
            "warm_cache_hit_rate",
            "uncached_input_per_valid_decision",
            "api_wall_seconds",
        ):
            self.assertIsNone(result[field])
        self.assertIsNone(ballots.request_metrics([], 0)["cache_hit_rate"])

    def test_pending_batch_recovers_each_ballot_post_once(self):
        """Check pending batch recovers each ballot post once."""
        folder = self.root / "decision_0001"
        folder.mkdir()
        state = {"calls": 0, "token_upper": 0}
        limits = SimpleNamespace(calls=3, tokens=100000)
        current = ballots.Budget(state, limits, self.root)
        attempt = folder / "post_00"
        self.assertTrue(current.reserve(attempt / "post_reserved.json", False))
        current.finish(
            attempt / "post_finished.json",
            {
                "calls": 1,
                "token_upper": 50,
                "status": "valid",
                "started": 1,
                "finished": 3,
                "usage": {
                    "input_tokens": 40,
                    "cached_input_tokens": 30,
                    "output_tokens": 10,
                },
            },
        )
        recovered = ballots.Budget(state, limits, self.root)
        self.assertEqual(recovered.posts, current.posts)
        receipt = ballots.request_metrics(recovered.posts, 1)
        self.assertEqual(receipt["requests"], 1)
        self.assertEqual(receipt["uncached_input_per_valid_decision"], 10)

    def test_oversized_turn_keeps_anchor_review_and_matched_calls(self):
        """Check oversized turn keeps anchor review and matched calls."""
        anchor = {"role": "user", "content": "original goal"}
        review = {"role": "user", "content": "new wave evidence"}
        current = {"role": "user", "content": "next"}
        history = [[anchor]]
        for i in range(10):
            history.append(
                [
                    current,
                    {"type": "function_call", "name": "probe_route", "call_id": str(i)},
                    {
                        "type": "function_call_output",
                        "call_id": str(i),
                        "output": "x" * 900,
                    },
                ]
            )
        history.append([review])
        body = dict(planner.prefix(enhanced=True, blind=True), max_output_tokens=1800)
        self.assertGreater(planner.fit_history(body, history, current), 0)
        self.assertEqual(body["input"][1], anchor)
        self.assertEqual(body["input"][-2:], [review, current])
        self.assertLessEqual(planner.body_size(body), planner.RESERVE)
        for block in history[1:-1]:
            self.assertEqual(block[1]["call_id"], block[2]["call_id"])

    def test_six_turns_reuse_only_an_exact_measured_prefix(self):
        """Check six turns reuse only an exact measured prefix."""
        history = [[{"role": "user", "content": "frozen user goal"}]]
        measured = previous = None
        for i in range(6):
            body = dict(
                planner.prefix(enhanced=True, blind=True),
                model="fixture",
                max_output_tokens=1800,
            )
            current = {"role": "user", "content": str(i)}
            self.assertEqual(planner.fit_history(body, history, current, measured), 0)
            if previous:
                self.assertEqual(body["input"][: len(previous)], previous)
            self.assertLessEqual(planner.body_size(body, measured), planner.RESERVE)
            previous = body["input"]
            measured = (planner.compact(body), len(previous), 2300 + 400 * i)
            history.append(
                [
                    current,
                    {"type": "function_call", "name": "probe_route", "call_id": str(i)},
                    {
                        "type": "function_call_output",
                        "call_id": str(i),
                        "output": "x" * 1050,
                    },
                ]
            )
        self.assertGreater(planner.body_size(body), planner.RESERVE)
        # A matching prefix cannot bypass the total reservation.
        expensive = (*measured[:2], planner.RESERVE - 1800)
        self.assertGreater(planner.body_size(body, expensive), planner.RESERVE)
        for changed in (
            dict(body, tools=body["tools"][::-1]),
            dict(body, model="other"),
            dict(body, input=body["input"][1:]),
        ):
            self.assertEqual(
                planner.body_size(changed, measured), planner.body_size(changed)
            )

    def test_bounded_wire_keeps_decision_fields_and_original_audit(self):
        """Check bounded wire keeps decision fields and original audit."""
        rows = [{"formula": "CaBi", "parent": i, "space_group": 1} for i in range(4)]
        result = {"hits": 42, "recipe_id": "r", "status": "ok", "positive": rows}
        wire = json.loads(planner.wire_result(result))
        self.assertEqual(
            (wire["hits"], wire["recipe_id"], wire["status"]), (42, "r", "ok")
        )
        table = wire["positive"]
        self.assertEqual([dict(zip(table["columns"], r)) for r in table["rows"]], rows)
        self.assertEqual(result["positive"], rows)
