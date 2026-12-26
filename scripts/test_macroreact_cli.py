"""Exercise the real shell and option parser with a local stand-in for physical dispatch."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


# ===========================================================
#                     Shell Routing Tests
# ===========================================================
class ShellRouting(TestCase):
    """Exercise shell routing behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        root = Path(__file__).resolve().parents[1]
        self.dir = Path(self.enterContext(TemporaryDirectory()))
        self.work = self.dir / "caller"
        self.work.mkdir()
        (self.dir / "scripts").mkdir()
        module = Path("runtime/src/agent")
        (self.dir / module).mkdir(parents=True)
        for name in (
            "generate.sh",
            "scripts/portable.py",
            "scripts/setup_api.py",
            "scripts/setup_device.py",
            module / "cli.py",
        ):
            shutil.copyfile(root / name, self.dir / name)
        # 只替换校验后的派工入口，保留真实的解析、后端选择和凭据隔离。
        (self.dir / module / "__init__.py").write_text(
            "import json, os\n"
            "from . import cli\n"
            "def execute(parser, args):\n"
            '    print(json.dumps(dict(args=vars(args), cwd=os.getcwd(), effort=os.environ.get("REASONING_EFFORT"), configured=all(os.environ.get(k) for k in ("MODEL","API_KEY","API_BASE_URL"))),default=str))\n'
            "cli.execute = execute\n"
        )
        self.env = dict(PATH=os.environ["PATH"], C4_PYTHON=sys.executable, C4_BACKEND="local")
        self.env.update(MODEL="test", API_KEY="fixture", API_BASE_URL="https://example.invalid")
        self.env["REASONING_EFFORT"] = "HiGh"
        # Invalid bytes make an unintended settings-file read fail in this temporary installation.
        self.settings = self.dir / ".api.env"
        self.settings.write_bytes(bytes([255]))

    def invoke(self, *args, code=0):
        """从仓库外运行真实入口，核对退出状态并返回输出。"""
        result = subprocess.run(
            ["bash", str(self.dir / "generate.sh"), *args],
            cwd=self.work,
            env=self.env,
            text=True,
            capture_output=True,
            timeout=12,
            check=False,
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result.stdout if code == 0 else result.stderr

    def test_help_and_no_implicit_online_generation(self):
        """Check help and no implicit online generation."""
        for args in (
            [],
            ["--help"],
            ["--search", "-h"],
            ["--prepare", "-h"],
            ["--macroreact", "-h", "--live"],
        ):
            help_text = self.invoke(*args)
            self.assertNotRegex(
                help_text.lower(), "macroreact|c4_|--prepare-ranking|--full-default"
            )
        self.assertIn("--search", self.invoke())
        self.assertIn("Unknown mode", self.invoke("--run-dir", "old", code=2))

    def test_saved_local_backend_and_public_search(self):
        """Check saved local backend and public search."""
        self.env.pop("C4_BACKEND")
        self.env.pop("C4_PYTHON")
        self.invoke("--DEVICE", "setup", "--backend", "local", "--python", sys.executable)
        for flags, key, expected in (
            (["--prepare"], "prepare_index", True),
            (["--prepare", "--check", "--ranked"], "check_assets", True),
            (["--prepare", "--ranked"], "prepare_ranking", True),
            (["--search", "--target-exports", "150"], "profile", "small"),
            (["--search", "--target-exports", "1000"], "profile", "1000"),
            (["--search", "--goal", "Bi", "--inspect"], "cache_info", True),
            (["--search", "--goal", "Bi", "--ranked"], "use_ranking", True),
        ):
            out = json.loads(self.invoke(*flags))
            self.assertFalse(out["configured"])
            self.assertEqual(out["args"][key], expected)
        self.invoke("--search", "--goal", "Bi", "--refresh", code=2)
        self.invoke("--prepare", "--live", code=2)
        self.invoke("--search", "--target-exports", "75", code=2)
        self.env["DEVICE"] = "cuda"
        self.assertIn("cpu", self.invoke("--search", code=1))

    def test_offline_modes_do_not_load_or_forward_credentials(self):
        """Check offline modes do not load or forward credentials."""
        for args in (
            [],
            ["--check-assets"],
            ["--prepare-index"],
            ["--prepare-ranking"],
            ["--check-assets", "--use-ranking"],
            ["--profile", "small"],
            ["--full-default"],
            ["--profile", "1000", "--run-dir", "new run"],
            ["--goal", "Bi in final", "--use-ranking"],
            ["--goal", "Bi in final", "--cache-info"],
            ["--goal=--live"],
        ):
            with self.subTest(args=args):
                out = json.loads(self.invoke("--macroreact", *args))
                self.assertEqual(Path(out["cwd"]).resolve(), self.work.resolve())
                self.assertFalse(out["configured"])
                self.assertIsNone(out["effort"])
                self.assertFalse(out["args"]["live"])
                for flag in args:
                    if flag.startswith("--") and "=" not in flag:
                        self.assertTrue(out["args"][flag[2:].replace("-", "_")])
                if "--goal" in args:
                    self.assertEqual(out["args"]["goal"], "Bi in final")
                if "--run-dir" in args:
                    self.assertEqual(out["args"]["run_dir"], "new run")

    def test_invalid_combinations_fail_before_settings(self):
        """Check invalid combinations fail before settings."""
        for args in (
            ["--live"],
            ["--goal", "x", "--liv"],
            ["--goal", "x", "--cache-info", "--live"],
            ["--goal", "x", "--refresh-recipe"],
            ["--check-assets", "--live"],
            ["--prepare-ranking", "--use-ranking"],
            ["--profile", "small", "--goal", "x"],
            ["--full-default", "--live"],
            ["--profile", "1000", "--use-ranking"],
        ):
            with self.subTest(args=args):
                err = self.invoke("--macroreact", *args, code=2)
                self.assertIn("usage:", err)
                self.assertNotIn("live configuration", err)

    def test_live_requires_complete_explicit_configuration(self):
        """Check live requires complete explicit configuration."""
        self.settings.write_text("MODEL=test\nAPI_BASE_URL=https://example.invalid\n")
        for key in ("API_KEY", "API_BASE_URL", "MODEL"):
            del self.env[key]
        args = ("--macroreact", "--goal", "Bi in final", "--live", "--refresh-recipe")
        self.assertIn("live configuration", self.invoke(*args, code=2))
        self.env["API_KEY"] = "fixture"
        out = json.loads(self.invoke(*args))
        self.assertTrue(out["configured"] and out["args"]["refresh_recipe"])
        self.assertEqual(out["effort"], "high")
        self.env["API_BASE_URL"] = "http://example.invalid"
        self.assertIn("HTTPS", self.invoke(*args, code=2))
