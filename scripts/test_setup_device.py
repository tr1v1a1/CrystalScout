"""Offline tests for compute configuration and non-allocating checks."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import setup_device as device


# ===========================================================
#                    Device Settings Tests
# ===========================================================
class DeviceSettings(unittest.TestCase):
    """Exercise device settings behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.root / ".device.env"
        self.enterContext(patch.object(device, "ENV_FILE", self.file))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_save_show_override_clear(self):
        """Check save show override clear."""
        path = self.root / "data with = sign"
        with patch.dict(
            os.environ,
            COMPUTE_BACKEND="local",
            DEVICE="cpu",
            MAX_WORKERS="2",
            DEVELOPMENT_DIR=str(path),
            API_KEY="ignored-example",
        ):
            device.main(["--from-env"])
        self.assertEqual(stat.S_IMODE(self.file.stat().st_mode), 0o600)
        self.assertNotIn("ignored-example", self.file.read_text())
        self.assertEqual(device.effective_settings()["DEVELOPMENT_DIR"], str(path))
        before = self.file.read_bytes()
        with patch.dict(os.environ, COMPUTE_BACKEND="colab", MAX_WORKERS="1"):
            device.main(["--show"])
            self.assertIn("MAX_WORKERS=1 [env]", self.stdout.getvalue())
            self.assertEqual(device.effective_settings()["COMPUTE_BACKEND"], "colab")
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(device.effective_settings()["MAX_WORKERS"], "2")
        device.main(["--development-dir", ""])
        self.assertEqual(device.effective_settings()["DEVELOPMENT_DIR"], "")
        device.main(["--clear"])
        self.assertFalse(self.file.exists())
        self.assertEqual(device.effective_settings()["COMPUTE_BACKEND"], "colab")

    def test_interactive(self):
        """Check interactive."""
        replies = ["local", "", "", "", "cpu", "1", sys.executable, "", "", ""]
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=replies),
        ):
            device.main([])
        self.assertEqual(device.saved_settings()["LOCAL_PYTHON"], os.path.abspath(sys.executable))
        self.assertEqual(device.saved_settings()["MAX_WORKERS"], "1")

    def test_reject_invalid_settings_before_write(self):
        """Check reject invalid settings before write."""
        device.main(["--backend", "colab"])
        original = self.file.read_bytes()
        for flags in (
            ["--runtime", "gpu"],
            ["--device", "cuda"],
            ["--sessions", "0"],
            ["--sessions", "-2"],
            ["--sessions", "auto"],
            ["--sessions", "1.5"],
            ["--fallback", "other"],
            ["--fallback", "cpu"],
            ["--runtime", "a100", "--fallback", "l4,l4"],
            ["--runtime", "l4", "--fallback", "cpu-high-mem", "--device", "cuda"],
            ["--workers", "0"],
            ["--workers", "1.2"],
            ["--backend", "other"],
            ["--workers", "-5"],
            ["--python", "path\nDEVICE=cpu"],
            ["--clear", "--test"],
        ):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                device.main(flags)
            self.assertEqual(self.file.read_bytes(), original)
        with patch.dict(os.environ, DEVICE="cuda"), self.assertRaises(ValueError):
            device.effective_settings()

    def test_colab_probe_is_read_only(self):
        """Check colab probe is read only."""
        with (
            patch("shutil.which", return_value="/bin/colab"),
            patch.object(subprocess, "run") as run,
        ):
            device.main(["--test"])
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[:2], ["colab", "--config"])
            self.assertEqual(cmd[3:], ["usage"])
            self.assertFalse(Path(cmd[2]).parent.exists())
            run.assert_called_once_with(cmd, check=True, stdin=subprocess.DEVNULL, timeout=30)
        self.assertFalse(self.file.exists())
        with patch("shutil.which", return_value=None), self.assertRaises(SystemExit):
            device.main(["--test"])

    def test_gpu_shape_and_session_settings(self):
        """Check gpu shape and session settings."""
        defaults = device.effective_settings()
        self.assertEqual(
            [
                defaults[key]
                for key in (
                    "COMPUTE_BACKEND",
                    "COLAB_RUNTIME",
                    "DEVICE",
                    "MAX_WORKERS",
                    "COLAB_SESSIONS",
                    "COLAB_FALLBACK",
                )
            ],
            ["colab", "cpu", "auto", "auto", "1", "none"],
        )
        with self.assertRaises(SystemExit) as help_exit:
            device.main(["--help"])
        self.assertEqual(help_exit.exception.code, 0)
        for flag in ("a100", "l4", "t4", "--sessions", "--fallback"):
            self.assertIn(flag, self.stdout.getvalue())
        device.main(["--runtime", "a100", "--sessions", "3", "--fallback", "l4,cpu-high-mem"])
        device.main(["--show"])
        self.assertIn("COLAB_SESSIONS=3 [file]", self.stdout.getvalue())
        self.assertEqual(
            device.runtime_order(device.effective_settings()), ["a100", "l4", "cpu-high-mem"]
        )
        with patch.dict(
            os.environ, COLAB_RUNTIME="t4", COLAB_SESSIONS="2", COLAB_FALLBACK="none", DEVICE="cuda"
        ):
            device.main(["--from-env"])
        saved = device.effective_settings()
        self.assertEqual(device.runtime_order(saved), ["t4"])
        self.assertEqual(saved["COLAB_SESSIONS"], "2")
        self.assertEqual(saved["DEVICE"], "cuda")

    def test_remote_device_contracts(self):
        """Check remote device contracts."""
        for gpu in device.GPUS:
            self.assertEqual(device.remote_device(gpu, "auto", "--evaluate"), "cuda")
            self.assertEqual(device.remote_device(gpu, "cpu", "--run"), "cpu")
            self.assertEqual(device.remote_device(gpu, "cuda", "--check-env"), "cuda")
            for mode in ("--prepare", "--search"):
                self.assertEqual(device.remote_device(gpu, "auto", mode), "cpu")
                with self.assertRaises(ValueError):
                    device.remote_device(gpu, "cuda", mode)

    def test_local_probe_and_worker_limits(self):
        """Check local probe and worker limits."""
        self.assertEqual(device.worker_cap("auto", 8, 12 * 1024**2), 2)
        self.assertEqual(device.worker_cap("1", 8, 12 * 1024**2), 1)
        self.assertEqual(device.worker_cap("15", 2, 100 * 1024**2), 2)
        self.assertEqual(device.worker_cap("auto", 4, 1024), 1)
        with (
            patch.object(subprocess, "run") as run,
            patch.object(Path, "is_file", return_value=True),
        ):
            settings = device.validate({"COMPUTE_BACKEND": "local", "LOCAL_PYTHON": sys.executable})
            device.test_settings(settings)
            self.assertEqual(run.call_args.args[0][0], os.path.abspath(sys.executable))

    def test_legacy_environment_priority(self):
        """Check legacy environment priority."""
        with patch.dict(
            os.environ,
            C4_BACKEND="local",
            C4_COLAB_HIGH_MEM="1",
            C4_COLAB_WORKERS="2",
            C4_RESOURCE_ROOT="/resources",
            MACROREACT_DATA_DIR="/data",
            MAX_WORKERS="1",
        ):
            settings = device.effective_settings()
            self.assertEqual(settings["COMPUTE_BACKEND"], "local")
            self.assertEqual(settings["COLAB_RUNTIME"], "cpu-high-mem")
            self.assertEqual(settings["MAX_WORKERS"], "1")
            self.assertEqual(settings["RESOURCE_DIR"], "/resources")
            self.assertEqual(settings["DEVELOPMENT_DIR"], "/data")
