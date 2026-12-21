"""All credentials, API responses and compute jobs in this suite are local fixtures."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import _runtime as _runtime
import portable
import setup_api as api
from arch_v2 import ballots
from arch_v2.macroreact.planner import Planner
from arch_v2.stage_a import runner


# ===========================================================
#                 Configuration and Constants
# ===========================================================
SETTINGS = dict(
    API_BASE_URL="https://example.invalid/v1", MODEL="fixture", API_KEY="dummy=fixture"
)


# ===========================================================
#                       Setup API Tests
# ===========================================================
class SetupAPI(unittest.TestCase):
    """Exercise setup api behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / ".api.env"
        self.enterContext(patch.object(api, "ENV_FILE", self.path))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.stream = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_old_helper_and_config_without_effort(self):
        """Check old helper and config without effort."""
        self.path.write_text("".join(f"{k}={v}\n" for k, v in SETTINGS.items()))
        self.assertEqual(api.effective_config()[1]["REASONING_EFFORT"], "default")
        args = argparse.Namespace(
            from_env=False, base_url=None, model=None, api_key=None
        )
        with patch("sys.stdin.isatty", return_value=False):
            values = api.prompt_setup(args, self.path)
        self.assertEqual(values, dict(SETTINGS, REASONING_EFFORT="default"))
        api.write_env_file(SETTINGS, self.path)
        self.assertEqual(api.read_env_file(self.path), values)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(list(self.root.glob(".api.env.tmp.*")), [])

    def test_interactive_keep_and_change(self):
        """Check interactive keep and change."""
        api.write_env_file(dict(SETTINGS, REASONING_EFFORT="HIGH"), self.path)
        for typed, expected in [("", "high"), (" MiNiMal ", "minimal")]:
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", side_effect=["", "", typed]) as ask,
                patch("getpass.getpass", return_value=""),
            ):
                self.assertEqual(api.main(["--no-test"]), 0)
                self.assertIn("REASONING_EFFORT", ask.call_args.args[0])
            self.assertEqual(api.read_env_file(self.path)["REASONING_EFFORT"], expected)

    def test_from_env_and_source_priority(self):
        """Check from env and source priority."""
        self.assertEqual(api.main(["--show"]), 0)
        self.assertIn("default [default]", self.stream.getvalue())
        os.environ.update(SETTINGS)
        api.write_env_file(dict(SETTINGS, REASONING_EFFORT="high"), self.path)
        self.assertEqual(api.main(["--from-env"]), 0)
        self.assertEqual(api.read_env_file(self.path)["REASONING_EFFORT"], "default")
        os.environ["REASONING_EFFORT"] = " LoW "
        self.assertEqual(api.main(["--from-env"]), 0)
        self.assertEqual(api.read_env_file(self.path)["REASONING_EFFORT"], "low")
        self.assertEqual(api.main(["--from-env", "--effort", "XHIGH"]), 0)
        self.assertEqual(api.read_env_file(self.path)["REASONING_EFFORT"], "xhigh")
        self.assertEqual(api.main(["--show"]), 0)
        self.assertIn("low [env]", self.stream.getvalue())
        del os.environ["REASONING_EFFORT"]
        self.assertEqual(api.main(["--show"]), 0)
        self.assertIn("xhigh [.api.env]", self.stream.getvalue())
        self.assertNotIn(SETTINGS["API_KEY"], self.stream.getvalue())
        self.assertEqual(api.main(["--effort", ""]), 0)
        self.assertEqual(api.live_config()["REASONING_EFFORT"], "default")
        self.assertEqual(api.main(["--clear"]), 0)
        self.assertFalse(self.path.exists())

    def test_invalid_rejected_before_save_or_network(self):
        """Check invalid rejected before save or network."""
        api.write_env_file(SETTINGS, self.path)
        saved = self.path.read_bytes()
        with patch.object(api, "build_opener", side_effect=AssertionError):
            for flags in (
                ["--effort", "extreme"],
                ["--show", "--test"],
                ["--clear", "--from-env"],
            ):
                with self.assertRaises(SystemExit):
                    api.main(flags)
            for raw in ("invalid", "low\nhigh", "0"):
                with self.assertRaises(ValueError):
                    api.write_env_file(dict(SETTINGS, REASONING_EFFORT=raw), self.path)
                with patch.dict(os.environ, REASONING_EFFORT=raw):
                    self.assertEqual(api.main(["--test"]), 2)
                    with self.assertRaisesRegex(ValueError, "REASONING_EFFORT"):
                        api.live_config()
            self.assertEqual(self.path.read_bytes(), saved)

    def test_probe_all_efforts_and_no_file_write(self):
        """Check probe all efforts and no file write."""
        answer = dict(
            status="completed",
            model="fixture",
            usage=dict(total_tokens=3),
            output=[
                dict(
                    type="message",
                    content=[dict(type="output_text", text='{"action_ids":["probe"]}')],
                )
            ],
        )
        for level in api.EFFORTS:
            with self.subTest(level=level), patch("setup_api.build_opener") as opener:
                self.stream.seek(0)
                self.stream.truncate()
                response = opener.return_value.open.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = json.dumps(answer).encode()
                with patch.dict(os.environ, **SETTINGS, REASONING_EFFORT=level.upper()):
                    self.assertEqual(api.main(["--test"]), 0)
                req = opener.return_value.open.call_args.args[0]
                self.assertEqual(req.full_url, "https://example.invalid/v1/responses")
                self.assert_effort(json.loads(req.data), level)
                self.assertIn("reasoning=" + level, self.stream.getvalue())
                self.assertFalse(self.path.exists())
                self.assertNotIn(SETTINGS["API_KEY"], self.stream.getvalue())

    def assert_effort(self, body, level):
        """核对请求中的推理强度选项。"""
        if level == "default":
            self.assertNotIn("reasoning", body)
        else:
            self.assertEqual(body["reasoning"], {"effort": level})

    def test_planner_and_runner_wire_format(self):
        """Check planner and runner wire format."""
        for raw in [None, "", *api.EFFORTS]:
            env = dict(SETTINGS)
            if raw is not None:
                env["REASONING_EFFORT"] = raw.upper()
            with (
                self.subTest(raw=raw),
                patch.dict(os.environ, env, clear=True),
                patch(
                    "arch_v2.macroreact.planner.https_transport", return_value=object()
                ),
            ):
                _, config = runner.settings()
                body = ballots.request_payload(
                    config, "fixture", ballots.ballot_schema(["a"], 1)
                )
                self.assert_effort(body, raw or "default")
                folder = self.root / str(raw)
                folder.mkdir(exist_ok=True)
                planner = Planner(folder, None, set(), "fixture", live=True)
                self.assertFalse(set(api.KEYS) & set(os.environ))
                with patch.object(
                    planner.budget, "post", return_value=dict(status="blocked")
                ) as post:
                    planner.choose(
                        0,
                        SimpleNamespace(deadline=float("inf")),
                        dict(pool_id="p", recipe_id="r", mode="local"),
                        None,
                        [],
                    )
                    self.assert_effort(post.call_args.args[4], raw or "default")

    def test_offline_ballot_ignores_external_effort(self):
        """Check offline ballot ignores external effort."""
        with patch.dict(os.environ, REASONING_EFFORT="invalid", **SETTINGS):
            with self.assertRaises(ValueError):
                runner.settings()
            _, cfg = runner.offline_settings()
            body = ballots.request_payload(
                cfg, "fixture", ballots.ballot_schema(["a"], 1)
            )
            row = runner.offline_ballot(body, ["a"], 1, self.root)
            self.assertEqual((row["ids"], row["calls"], row["tokens"]), (["a"], 0, 0))

    def test_portable_live_and_offline_run_resume(self):
        """Check portable live and offline run resume."""
        for selector in ("llm", "utility", "random"):
            (self.root / "contract.json").write_text(
                json.dumps(dict(selector=selector, smoke=False))
            )
            for args in (
                ["--run", "--selector", selector],
                ["--resume", str(self.root)],
            ):
                env = dict(
                    SETTINGS,
                    COMPUTE_BACKEND="local",
                    LOCAL_PYTHON=sys.executable,
                    REASONING_EFFORT="HiGh" if selector == "llm" else "invalid",
                )
                with (
                    self.subTest(selector=selector, args=args),
                    patch.dict(os.environ, env, clear=True),
                    patch("setup_device.ENV_FILE", self.root / ".device.env"),
                    patch("sys.argv", ["portable.py", *args]),
                    patch.object(portable, "check_env", return_value=self.root),
                    patch("os.execv", side_effect=SystemExit) as launch,
                    self.assertRaises(SystemExit),
                ):
                    try:
                        portable.main()
                    finally:
                        self.assertIn(
                            "arch_v2.stage_a.runner", launch.call_args.args[1]
                        )
                        if selector == "llm":
                            self.assertEqual(os.environ["REASONING_EFFORT"], "high")
                        else:
                            self.assertFalse(set(api.KEYS) & set(os.environ))

    def test_shell_aliases_in_isolated_tree(self):
        """Check shell aliases in isolated tree."""
        scripts = self.root / "scripts"
        scripts.mkdir()
        for name in ("generate.sh", "scripts/setup_api.py", "scripts/setup_device.py"):
            shutil.copyfile(api.ROOT / name, self.root / name)
        env = dict(PATH=os.defpath, **SETTINGS, REASONING_EFFORT="None")

        def cli(*args):
            """解析命令行并调用相应入口。"""
            return subprocess.run(
                ["bash", "generate.sh", *args],
                cwd=self.root,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            ).stdout

        self.assertIn("--effort", cli("--help"))
        self.assertIn("--effort", cli("--API", "setup", "--help"))
        cli("--api", "setup", "--from-env")
        self.assertEqual(api.read_env_file(self.path)["REASONING_EFFORT"], "none")
        env.pop("REASONING_EFFORT")
        self.assertIn("none [.api.env]", cli("--setup-api", "--show"))
        cli("--DEVICE", "setup", "--backend", "local")
        self.assertTrue((self.root / ".device.env").is_file())
        cli("--API-setup", "--clear")
        self.assertFalse(self.path.exists())
        self.assertTrue((self.root / ".device.env").is_file())
