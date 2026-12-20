"""Exercise transfers and cleanup offline. No assignment, science, or API calls."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import colab_cpu as client
import colab_evaluation
import colab_vm
import portable
import setup_api
import setup_device


# ===========================================================
#                       Colab CPU Tests
# ===========================================================
class ColabCPU(unittest.TestCase):
    """Exercise colab cpu behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(setup_device, "ENV_FILE", self.root / ".device.env"))
        self.enterContext(patch.object(setup_api, "ENV_FILE", self.root / ".api.env"))
        self.data = self.root / "data"
        self.cache = self.root / "cache"
        self.data.mkdir()
        self.cache.mkdir()
        env = {
            "DEVELOPMENT_DIR": str(self.data),
            "SEARCH_CACHE_DIR": str(self.cache),
            "OUTPUT_DIR": str(self.root / "runs"),
            "API_KEY": "fixture-only",
            "API_BASE_URL": "https://example.invalid",
            "MODEL": "fixture",
            "REASONING_EFFORT": "LoW",
        }
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(redirect_stdout(StringIO()))

    def test_remote_default(self):
        """Check remote default."""
        for mode in (
            "--run",
            "--resume",
            "--evaluate",
            "--smoke-test",
            "--search",
            "--prepare",
            "--check-env",
        ):
            args = [mode, "existing-run"] if mode == "--resume" else [mode]
            with patch.object(client, "run") as dispatch, patch("sys.argv", ["portable.py", *args]):
                portable.main()
                dispatch.assert_called_once_with(args)

    def test_blind_panel_skips_legacy_bundle_and_shares_no_caches(self):
        """Check blind panel skips legacy bundle and shares no caches."""
        for name in (
            "index.json",
            "recipes/old.json",
            "recipes_mp_panel_tools/t.json",
            "recipes_mp_panel_base/b.json",
        ):
            path = self.cache / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}")
        for flags, filename in (([], "t.json"), (["--decision-tools"], "t.json")):
            args = ["--search", "--goal", "test", "--panel-pilot", *flags]
            job, files, _, creds, _, _ = client.plan(args, "pilot")
            self.assertFalse(creds)
            self.assertFalse(job["live"])
            self.assertEqual([f.name for f in files], [filename])
            job, files, _, creds, _, _ = client.plan([*args, "--live"], "pilot")
            self.assertTrue(job["live"])
            self.assertEqual(creds["REASONING_EFFORT"], "low")
        with self.assertRaisesRegex(ValueError, "development.json"):
            client.plan(["--search", "--mp-blind"], "demo")
        (self.data / "development.json").write_text("{}")
        _, files, _, creds, _, _ = client.plan(["--search", "--mp-blind"], "demo")
        self.assertEqual([f.name for f in files], ["development.json"])
        self.assertFalse(creds)

    def test_disabled_model_skipped_in_payload_and_resume(self):
        """Check disabled model skipped in payload and resume."""
        for args in (
            ["--search", "--goal", "test", "--panel-pilot"],
            ["--run", "--selector", "utility", "--no-gap-model"],
        ):
            job, files, _, creds, _, _ = client.plan(args, "model-free")
            self.assertTrue(job["no_gap_model"])
            self.assertFalse(creds)
            module = "runtime/src/arch_v2/stage_a/gap_head.py"
            payload = self.root / "payload.zip"
            with patch.object(client.subprocess, "check_output", return_value=module.encode()):
                client.pack(payload, job, files, self.root)
            with zipfile.ZipFile(payload) as z:
                self.assertFalse(any(p.endswith("gap_model_v2.pkl") for p in z.namelist()))
        self.assertIn("--no-gap-model", job["args"])
        run = Path(job["run"])
        run.mkdir(parents=True)
        contract = dict(
            smoke=False, selector="utility", no_gap_model=True,
            seed_csv=str(client.ROOT / "runtime/data/stage_a/rep7_seeds.csv"),
            reference=str(client.RES / "band_gap_processed_5000.csv"),
        )
        (run / "contract.json").write_text(json.dumps(contract))
        resumed = client.plan(["--resume", str(run)], "resume")[0]
        self.assertTrue(resumed["no_gap_model"])
        self.assertTrue(client.plan(["--run", "--selector", "utility"], "default")[0]["no_gap_model"])

    def test_macroreact_bundle_cache_and_offline_credentials(self):
        """Check macroreact bundle cache and offline credentials."""
        with self.assertRaisesRegex(ValueError, "development.json"):
            client.plan(["--search"], "demo")
        for name in (
            "development.json",
            "anonymous.json",
            "phases.jsonl",
            "proxy.json",
        ):
            (self.data / name).write_text("{}")
        (self.data / ".api.env").write_text("excluded")
        (self.cache / "index.json").write_text("{}")
        for flags in ([], ["--ranked"], ["--check"], ["--check", "--ranked"]):
            job, files, _, creds, _, _ = client.plan(["--prepare", *flags], "demo")
            self.assertEqual(job["args"], ["--prepare", *flags])
            self.assertIsNone(job["run"])
            self.assertEqual(job["cache"] is None, "--check" in flags)
            self.assertEqual(len(files), 5)
            self.assertFalse(creds)
        for flags in (
            [],
            ["--target-exports", "1000", "--run-dir", str(self.root / "new run")],
            ["--goal", "Bi required", "--ranked", "--inspect"],
            ["--prepare-index"],
            ["--prepare-ranking"],
            ["--check-assets"],
            ["--profile", "1000"],
            ["--goal", "Bi required", "--use-ranking"],
        ):
            job, files, _, creds, cache, _ = client.plan(["--search", *flags], "demo")
            self.assertEqual(cache, self.cache)
            legacy = any(flag in flags for flag in ("--prepare-index","--prepare-ranking","--check-assets","--use-ranking"))
            self.assertEqual(len(files), 0 if "--inspect" in flags else 5 if legacy else 1)
            self.assertNotIn(self.data / ".api.env", files.values())
            self.assertEqual(self.cache / "index.json" in files.values(), legacy)
            self.assertFalse(creds)
            self.assertNotIn("fixture-only", json.dumps(job))
            self.assertEqual("--run-dir" in job["args"], bool(job["run"]))
        job, _, _, creds, _, _ = client.plan(["--search", "--goal", "Bi", "--live"], "demo")
        self.assertEqual(creds["API_KEY"], "fixture-only")
        self.assertEqual(creds["REASONING_EFFORT"], "low")
        self.assertNotIn("REASONING_EFFORT", json.dumps(job))
        self.assertNotIn("fixture-only", json.dumps(job))

    def test_saved_shape_and_worker_cap(self):
        """Check saved shape and worker cap."""
        setup_device.main(["--workers", "1", "--runtime", "cpu-high-mem"])
        job, *_ = client.plan(["--check-env"], "demo")
        self.assertEqual((job["runtime"], job["workers"]), ("cpu-high-mem", "1"))
        with patch.dict(os.environ, COLAB_RUNTIME="cpu", MAX_WORKERS="auto"):
            job, *_ = client.plan(["--check-env"], "demo")
            self.assertEqual((job["runtime"], job["workers"]), ("cpu", "auto"))

    def test_private_live_config_and_resume(self):
        """Check private live config and resume."""
        job, _, _, creds, _, _ = client.plan(["--run"], "live")
        self.assertEqual(creds["REASONING_EFFORT"], "low")
        self.assertNotIn("REASONING_EFFORT", json.dumps(job))
        run = Path(job["run"])
        run.mkdir(parents=True)
        contract = dict(smoke=False, selector="llm",
                        seed_csv=str(client.ROOT / "runtime/data/stage_a/rep7_seeds.csv"),
                        reference=str(client.RES / "band_gap_processed_5000.csv"))
        (run / "contract.json").write_text(json.dumps(contract))
        resumed, _, _, copied, _, _ = client.plan(["--resume", str(run)], "again")
        self.assertEqual(creds, copied)
        self.assertTrue(resumed["live"])
        with patch.dict(os.environ, REASONING_EFFORT="invalid"):
            for args in (["--run"], ["--resume", str(run)]):
                with self.assertRaisesRegex(ValueError, "REASONING_EFFORT"):
                    client.plan(args, "invalid")
            self.assertFalse(client.plan(["--run", "--selector", "utility"], "offline")[3])

    def test_vm_loads_private_settings_only_for_live_command(self):
        """Check VM loads private settings only for live command."""
        credentials = self.root / "credentials.json"
        job = dict(runtime="cpu", device="cpu", session="fixture", root=str(self.root),
                   workers="auto", revision="test", env={}, args=["--run"], live=True)
        with (patch.object(colab_vm, "CONTENT", self.root),
              patch.object(colab_vm, "command", return_value=0) as invoke):
            credentials.write_text(json.dumps({k: os.environ[k] for k in setup_api.KEYS}))
            colab_vm.execute(job)
            self.assertFalse(credentials.exists())
            for call in invoke.call_args_list[:-1]:
                self.assertFalse(set(setup_api.KEYS) & call.args[2].keys())
            sent = invoke.call_args.args[2]
            self.assertEqual(sent["REASONING_EFFORT"], "low")
            self.assertEqual(sent["API_KEY"], "fixture-only")
            credentials.write_text("not JSON")
            with self.assertRaises(ValueError):
                colab_vm.execute(job)
            self.assertFalse(credentials.exists())
            credentials.write_text("{}")
            with patch.object(colab_vm, "command", side_effect=OSError("setup failed")):
                with self.assertRaises(OSError):
                    colab_vm.execute(job)
            self.assertFalse(credentials.exists())
            colab_vm.execute(dict(job, args=["--smoke-test"], live=False))
            self.assertFalse(set(setup_api.KEYS) & invoke.call_args.args[2].keys())

    def test_external_inputs_and_resume(self):
        """Check external inputs and resume."""
        source = self.root / "external seeds.json"
        source.write_text("[]")
        job, files, _, creds, _, _ = client.plan(["--evaluate", str(source)], "demo")
        self.assertIn(source, files)
        self.assertFalse(creds)
        self.assertEqual(job["run"], job["env"]["OUTPUT_DIR"])
        job, files, _, creds, _, _ = client.plan(["--run", "--seeds", str(source)], "demo")
        self.assertTrue(creds)
        self.assertIn(source, files)
        run = Path(job["run"])
        run.mkdir(parents=True)
        (run / "contract.json").write_text(
            json.dumps(
                {
                    "smoke": True,
                    "seed_csv": str(source),
                    "reference": str(client.RES / "band_gap_processed_5000.csv"),
                }
            )
        )
        (run / "checkpoint.json").write_text("{}")
        (run / ".api.env").write_text("excluded")
        job, files, _, creds, _, _ = client.plan(["--resume", str(run)], "other")
        self.assertFalse(creds)
        self.assertIn(run / "checkpoint.json", files)
        self.assertNotIn(run / ".api.env", files)
        self.assertIn(source, files)
        self.assertNotIn("--run-dir", job["args"])

    def test_macroreact_cache_roundtrip(self):
        """Check macroreact cache roundtrip."""
        path = self.root / "results.zip"
        job = {"session": "demo", "args": ["--search", "--prepare-index"], "run": None}
        logs = self.root / "logs"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("runtime.json", json.dumps({"session": "demo", "returncode": 0}))
            z.writestr("cache/index.json", "index")
            z.writestr("cache/ranking/dual.json", "ranking")
            z.writestr("cache/recipes/demo.json", "recipe")
        self.assertEqual(client.restore(path, logs, job, self.cache, None), 0)
        self.assertEqual((self.cache / "index.json").read_text(), "index")
        self.assertEqual((self.cache / "ranking/dual.json").read_text(), "ranking")
        self.assertEqual((self.cache / "recipes/demo.json").read_text(), "recipe")

    def test_offline_generation_and_resume_never_load_credentials(self):
        """Check offline generation and resume never load credentials."""
        with patch("setup_api.effective_config", side_effect=AssertionError):
            for name in ("utility", "random"):
                flags = ["--selector", name, "--seed", "101", "--token-limit", "120000"]
                job, _, _, creds, _, _ = client.plan(["--run", *flags], name)
                self.assertFalse(creds)
                self.assertEqual(job["args"][1:7], flags)
                run = Path(job["run"])
                run.mkdir(parents=True)
                contract = dict(
                    smoke=False, selector=name, seed=101,
                    seed_csv=str(client.ROOT / "runtime/data/stage_a/rep7_seeds.csv"),
                    reference=str(client.RES / "band_gap_processed_5000.csv"),
                )
                (run / "contract.json").write_text(json.dumps(contract))
                _, _, _, creds, _, _ = client.plan(["--resume", str(run)], "resumed")
                self.assertFalse(creds)
            for flags in (["--selector", "unknown"], ["--token-limit", "0"]):
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    client.plan(["--run", *flags], "invalid")

    def test_invalid_live_options_before_credentials(self):
        """Check invalid live options before credentials."""
        with (
            patch("setup_api.effective_config", side_effect=AssertionError),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            client.plan(["--search", "--prepare-index", "--live"], "invalid")

    def test_bad_archive_never_published(self):
        """Check bad archive never published."""
        path = self.root / "bad.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("run/../../escape", "x")
        with self.assertRaises(ValueError):
            client.restore(path, self.root, {}, None, None)

    def test_stop_after_upload_error(self):
        """Check stop after upload error."""
        calls = []

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd[3])
            return subprocess.CompletedProcess(
                cmd, int(cmd[3] == "upload"), "No active sessions" if cmd[3] == "sessions" else ""
            )

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fake(fake)
        self.assertEqual(calls[-2:], ["stop", "sessions"])
        self.assertEqual(calls.count("upload"), 3)

    def run_fake(self, fake, runtime="cpu", **kwargs):
        """在本地替身环境中执行任务。"""
        job = {
            "session": "test",
            "runtime": runtime,
            "args": ["--smoke-test"],
            "run": str(self.root / "result"),
            **kwargs,
        }
        with (
            patch.object(client, "ROOT", self.root),
            patch.object(client, "plan", return_value=(job, {}, None, {}, None, None)),
            patch.object(client, "pack", side_effect=lambda path, *_: path.write_bytes(b"payload")),
            patch.object(subprocess, "run", side_effect=fake),
            patch("shutil.which", return_value="/fake/colab"),
            patch("time.sleep"),
        ):
            client.run(["--smoke-test"])

    def test_high_memory_request_and_cleanup(self):
        """Check high memory request and cleanup."""
        calls = []

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd)
            return subprocess.CompletedProcess(
                cmd, int(cmd[3] == "status"), "No active sessions" if cmd[3] == "sessions" else ""
            )

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fake(fake, runtime="cpu-high-mem")
        self.assertIn("--high-mem", calls[0])
        self.assertEqual([cmd[3] for cmd in calls], ["new", "status", "stop", "sessions"])

    def test_failed_job_restored_before_stop(self):
        """Check failed job restored before stop."""
        calls = []

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd[3])
            if cmd[3] == "download":
                path = cmd[-1]
                if cmd[-2].endswith("count.txt"):
                    path.write_text("1")
                else:
                    with zipfile.ZipFile(path, "w") as z:
                        z.writestr("runtime.json", json.dumps({"session": "test", "returncode": 5}))
                        z.writestr("run/checkpoint.json", "{}")
                        z.writestr("run/physics_pool/worker.log", "failure")
            elif cmd[3] == "stop":
                self.assertTrue((self.root / "result/checkpoint.json").exists())
                self.assertTrue((self.root / "result/physics_pool/worker.log").exists())
            return subprocess.CompletedProcess(
                cmd, 0, "No active sessions" if cmd[3] == "sessions" else ""
            )

        with self.assertRaises(SystemExit) as exc:
            self.run_fake(fake)
        self.assertEqual(exc.exception.code, 5)
        self.assertEqual(calls[-2:], ["stop", "sessions"])

    def test_refused_gpu_falls_back_only_after_release(self):
        """Check refused gpu falls back only after release."""
        calls = []

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd)
            self.assertEqual(cmd[:2], ["colab", "--config"])
            if cmd[3] == "new" and "--gpu" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 1, "[colab] Allocation refused (precondition failed)."
                )
            if cmd[3] == "sessions":
                return subprocess.CompletedProcess(cmd, 0, "[?] other-host | Hardware: CPU")
            if cmd[3] == "new":
                Path(cmd[2]).write_text(json.dumps({"test": {"endpoint": "mine"}}))
            return subprocess.CompletedProcess(cmd, int(cmd[3] == "status"), "")

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fake(fake, runtime="a100", fallback=["l4", "cpu-high-mem"], sessions=3)
        self.assertEqual(
            [c[3] for c in calls],
            ["new", "stop", "sessions"] * 2 + ["new", "status", "stop", "sessions"],
        )
        self.assertEqual([c[-1] for c in calls if c[3] == "new"], ["A100", "L4", "--high-mem"])
        self.assertEqual(len({c[2] for c in calls}), 3)
        for cmd in calls:
            if cmd[3] != "sessions":
                self.assertEqual(cmd[4:6], ["-s", "test"])
            self.assertFalse(Path(cmd[2]).parent.exists())

    def test_timeout_or_unconfirmed_release_never_reallocates(self):
        """Check timeout or unconfirmed release never reallocates."""
        calls = []

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd)
            if cmd[3] == "new":
                Path(cmd[2]).write_text(json.dumps({"test": {"endpoint": "pending"}}))
                return subprocess.CompletedProcess(cmd, 1, "Allocation request timed out")
            return subprocess.CompletedProcess(cmd, 0, "[?] pending | Hardware: T4")

        with redirect_stderr(StringIO()), self.assertRaisesRegex(RuntimeError, "pending"):
            self.run_fake(fake, runtime="t4", fallback=["cpu"])
        self.assertEqual([c[3] for c in calls], ["new"] + ["stop", "sessions"] * 3)

    def test_gpu_installation_and_runtime_record(self):
        """Check gpu installation and runtime record."""
        with (
            patch.object(colab_vm, "CONTENT", self.root),
            patch.object(colab_vm, "command", return_value=0) as invoke,
        ):
            for device, backend in (("cuda", "auto"), ("cpu", "cpu")):
                invoke.reset_mock()
                colab_vm.execute(
                    {
                        "runtime": "a100",
                        "device": device,
                        "session": "fixture",
                        "root": str(self.root),
                        "workers": "auto",
                        "revision": "test",
                        "env": {},
                        "args": ["--evaluate", "samples"],
                    }
                )
                commands = [call.args[0] for call in invoke.call_args_list]
                install = next(cmd for cmd in commands if "--torch-backend" in cmd)
                self.assertEqual(install[install.index("--torch-backend") + 1], backend)
                self.assertEqual(any("torch.zeros" in str(c) for c in commands), device == "cuda")
                self.assertEqual(invoke.call_args.args[2]["DEVICE"], device)
                meta = json.loads((self.root / "runtime.json").read_text())
                self.assertEqual((meta["runtime"], meta["device"]), ("a100", device))

    @staticmethod
    def cell(symbol):
        """按母体编号恢复对应的晶胞。"""
        return {"sites": [{"species": [{"element": symbol, "occu": 1}]}]}

    def test_two_sessions_isolated_and_released_on_failure(self):
        """Check two sessions isolated and released on failure."""
        calls = []
        barrier = threading.Barrier(2, timeout=5)

        def fake(cmd, **kwargs):
            """以本地替身模拟外部调用。"""
            calls.append(cmd)
            if cmd[3] == "new":
                barrier.wait()
                Path(cmd[2]).write_text(json.dumps({cmd[5]: {"endpoint": cmd[5] + "-vm"}}))
            return subprocess.CompletedProcess(
                cmd, int(cmd[3] == "status"), "[?] unrelated | Hardware: CPU"
            )

        source = self.root / "batch.json"
        source.write_text(json.dumps([self.cell("Fe"), self.cell("Se")]))
        job, files, resources, *_ = client.plan(["--evaluate", str(source)], "batch")
        job["sessions"] = 2
        with (
            patch.object(client, "ROOT", self.root),
            patch.object(client, "plan", return_value=(job, files, resources, {}, None, None)),
            patch.object(client, "pack", side_effect=lambda path, *_: path.write_bytes(b"payload")),
            patch("shutil.which", return_value="/fake/colab"),
            patch.object(subprocess, "run", side_effect=fake),
            self.assertRaises(subprocess.CalledProcessError),
        ):
            client.run(["--evaluate", str(source)])
        configs = {c[2] for c in calls}
        self.assertEqual(len(configs), 2)
        self.assertEqual({c[5] for c in calls if c[3] == "stop"}, {"batch-1", "batch-2"})
        for config in configs:
            group = [c for c in calls if c[2] == config]
            self.assertEqual([c[3] for c in group], ["new", "status", "stop", "sessions"])
            self.assertEqual(group[0][5], group[2][5])
            self.assertFalse(Path(config).exists())
        self.assertFalse((Path(job["run"]) / "evaluation_merged").exists())

    def test_shards_preserve_duplicates_and_input_order(self):
        """Check shards preserve duplicates and input order."""
        cells = [self.cell(s) for s in ("Se", "Fe", "Se", "Fe", "Se")]
        for i, cell in enumerate(cells):
            cell["lattice"] = {"a": 3.0 + 0.01 * i}
        self.assertEqual(colab_evaluation.partition(cells, 4), [[0, 2, 4], [1, 3]])
        self.assertEqual(colab_evaluation.partition([*cells, {}], 3), [list(range(6))])
        source = self.root / "batch.json"
        source.write_text(json.dumps(cells))
        os.environ["COLAB_SESSIONS"] = "3"
        job, inputs, resources, *_ = client.plan(["--evaluate", str(source)], "eval")

        def evaluate(child, files, *_):
            """在给定母体、编辑和子结构上求值。"""
            self.assertNotIn(source, files)
            values = files[Path(child["args"][1])].read_bytes()
            folder = Path(child["run"]) / "evaluation_test"
            folder.mkdir(parents=True)
            (folder / "inputs.json").write_bytes(values)
            rows = []
            grades = []
            for i, _ in enumerate(json.loads(values)):
                key = f"eval_{i + 1:06d}"
                rows.append(
                    {
                        "candidate_id": key,
                        "target_hit": i == 0,
                        "target_duplicate_of": "eval_000001" if i else None,
                    }
                )
                grades.append({"id": key, "strict": i == 0, "invest": i == 0})
            report = {
                "entries": rows,
                "reference": {"rows": 5000},
                "input_sha256": hashlib.sha256(values).hexdigest(),
                "full": {
                    "Y_T": 1,
                    "Y_S": 1,
                    "exports": len(rows),
                    "target_ids": ["eval_000001"],
                    "scope": "test",
                },
                "official": {"hits": 1, "read": len(rows), "score": 1 / len(rows)},
                "xbert": {"inputs": len(rows), "seconds": 1, "unknown": 0},
            }
            (folder / "target_report.json").write_text(json.dumps(report))
            (folder / "investment_report.json").write_text(json.dumps({"rows": grades}))

        with patch.object(client, "dispatch", side_effect=evaluate):
            client.parallel_evaluation(job, inputs, resources, threading.Event())
        folder = Path(job["run"]) / "evaluation_merged"
        self.assertEqual((folder / "inputs.json").read_bytes(), source.read_bytes())
        report = json.loads((folder / "target_report.json").read_text())
        self.assertEqual(report["full"]["target_ids"], ["eval_000001", "eval_000002"])
        self.assertEqual(report["entries"][3]["target_duplicate_of"], "eval_000002")
        self.assertEqual(report["official"]["score"], 2 / 5)
        inv = json.loads((folder / "investment_report.json").read_text())
        self.assertEqual(inv["Y_T_invest"], 2)
        self.assertEqual(
            [r["id"] for r in inv["rows"]], [r["candidate_id"] for r in report["entries"]]
        )

    def test_single_session_for_stateful_work_and_single_composition(self):
        """Check single session for stateful work and single composition."""
        with (
            patch.dict(os.environ, COLAB_SESSIONS="4", COLAB_RUNTIME="l4"),
            patch.object(client, "dispatch") as send,
            patch("shutil.which", return_value="/fake/colab"),
        ):
            client.run(["--search", "--goal", "Bi", "--inspect"])
            send.assert_called_once()
            self.assertEqual(
                send.call_args.args[0]["args"], ["--search", "--goal", "Bi", "--inspect"]
            )
            send.reset_mock()
            source = self.root / "one.json"
            source.write_text(json.dumps([self.cell("Se")]))
            client.run(["--evaluate", str(source)])
            send.assert_called_once()
            self.assertEqual(send.call_args.args[0]["args"], ["--evaluate", str(source)])
            with (
                patch.dict(os.environ, DEVICE="cuda"),
                self.assertRaisesRegex(SystemExit, "require DEVICE"),
            ):
                client.run(["--prepare"])
            send.assert_called_once()

    def test_failed_allocation_timeout_does_not_try_next_shape(self):
        """Check failed allocation timeout does not try next shape."""
        calls = []

        def fail(cmd, **kwargs):
            """模拟必须处理的失败路径。"""
            calls.append(cmd)
            if cmd[3] == "new":
                return subprocess.CompletedProcess(cmd, 1, "Allocation request timed out")
            return subprocess.CompletedProcess(
                cmd, 0, "[colab] No active sessions found on server."
            )

        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fake(fail, runtime="a100", fallback=["l4"])
        self.assertEqual([cmd[3] for cmd in calls], ["new", "stop", "sessions"])
