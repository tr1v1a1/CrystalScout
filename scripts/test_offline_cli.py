"""Exercise direct commands with a clean import path and no scientific runs."""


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

from _runtime import ROOT


# ===========================================================
#                     Standalone Commands
# ===========================================================
class OfflineCommands(TestCase):
    """Run each entry point as a user would from the repository root."""

    def setUp(self):
        """Isolate the launch environment and keep local runs out of the tests."""
        self.env = os.environ.copy()
        self.env.pop("PYTHONPATH", None)
        self.env.pop("PYTHON_BIN", None)
        self.env.pop("TORCH_INDEX_URL", None)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        for name in ("SEARCH.md", "data", "runtime"):
            (self.root / name).symlink_to(ROOT / name, target_is_directory=name != "SEARCH.md")

    def command(self, *args, code=0):
        """Capture both streams and report the exact failing command."""
        result = subprocess.run(
            args, cwd=self.root, env=self.env, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(result.returncode, code, (args, result.stdout, result.stderr))
        return result

    def test_direct_help(self):
        """Discover directly executable scripts, including any optional report exporter."""
        for script in sorted((ROOT / "scripts").glob("*.py")):
            if 'if __name__ == "__main__":' in script.read_text().splitlines():
                with self.subTest(script=script.name):
                    self.command(sys.executable, "-B", f"scripts/{script.name}", "--help")

    def test_clean_checkout_audits(self):
        """Distinguish a published count check from a mandatory full record audit."""
        for name, scope, missing in (
            ("folds", "published_fold_counts", "splits.json"),
            ("ablation", "published_dispatch_counts", "preflight.json"),
        ):
            with self.subTest(audit=name):
                args = (sys.executable, "-B", f"scripts/audit_macroreact_{name}.py")
                result = json.loads(self.command(*args).stdout)
                self.assertEqual(result["scope"], scope)
                self.assertIs(result["receipts_checked"], False)
                if name == "folds":
                    self.assertEqual([r["roots"] for r in result["folds"]], [627, 626, 626])
                else:
                    self.assertEqual(len(result["arms"]), 6)
                    self.assertEqual(result["arms"]["full"]["T"], 790)
                self.assertIn(missing, self.command(*args, "--records", code=2).stderr)

    def test_interpreter_and_wheel_selection(self):
        """Record executable selection without installing packages or starting a backend."""
        for name in ("generate.sh", "requirements.txt"):
            shutil.copy(ROOT / name, self.root)
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        for name in ("python3", "custom", "uv", ".venv/bin/python", "uname"):
            exe = self.root / name
            exe.parent.mkdir(exist_ok=True, parents=True)
            body = 'echo "$0 $*"' if name != "uname" else 'echo "$PLATFORM"'
            exe.write_text("#!/usr/bin/env bash\n" + body + "\n")
            exe.chmod(0o755)
        self.env["PLATFORM"] = "Linux"
        for selector in (".venv/bin/python", "custom"):
            if selector == "custom":
                self.env["PYTHON_BIN"] = "./custom"
            for args in (
                "--verify", "--setup-resources", "--DEVICE setup", "--API setup",
                "--search", "--run", "--smoke-test", "--check-env",
            ):
                with self.subTest(selector=selector, args=args):
                    output = self.command("bash", "generate.sh", *args.split()).stdout
                    self.assertIn(selector + " ", output)
        self.env.pop("PYTHON_BIN")
        setup = ("bash", "generate.sh", "--setup")
        self.assertIn("/whl/cpu", self.command(*setup).stdout)
        self.assertIn("/whl/cu128", self.command(*setup, "--cuda").stdout)
        self.env["PLATFORM"] = "Darwin"
        self.assertNotIn("--index-url", self.command(*setup).stdout)
        self.env["TORCH_INDEX_URL"] = "https://example.invalid/wheels"
        self.assertIn(self.env["TORCH_INDEX_URL"], self.command(*setup).stdout)
        (self.root / ".venv/bin/python").unlink()
        self.assertIn("/python3 ", self.command("bash", "generate.sh", "--verify").stdout)
