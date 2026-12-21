"""Standard-library client for isolated, named Colab assignments."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from setup_device import GPUS, effective_settings, remote_device, runtime_order
from setup_resources import PHASE, RES, ROOT, digest, verify_installed


# ===========================================================
#                 Configuration and Constants
# ===========================================================
CHUNK = 12 << 20
VM = ROOT / "scripts/colab_vm.py"
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


# ===========================================================
#               Existing Runtime and Job Control
# ===========================================================
def existing(value):
    """检查已有的计算资源。"""
    path = Path(value).expanduser()
    if not path.is_file() and not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def plan(argv, session):
    """Validate inputs and resolve local paths before requesting compute."""
    mode, *tail = argv
    if mode == "--macroreact":
        mode = "--search"
    settings = effective_settings()
    if settings["COMPUTE_BACKEND"] != "colab":
        raise ValueError("Use generate.sh for local execution")
    remote_device(settings["COLAB_RUNTIME"], settings["DEVICE"], mode)
    env = {k: os.environ[k] for k in ("TOPOMAT_ORAL_A", "TOPOMAT_FAST") if k in os.environ}
    parent = Path(os.environ.get("OUTPUT_DIR") or ROOT / "runs").resolve()
    resources = Path(settings["RESOURCE_DIR"] or RES).resolve()
    run = cache = output = None
    inputs = {}
    resume = live = sync_cache = False
    args = [mode]
    if mode in ("--search", "--prepare"):
        sys.path.insert(0, str(ROOT / "runtime/src"))
        from arch_v2.macroreact.cli import FILES, library_paths, parse_args, recipe_dir

        _, opts = parse_args(tail, prepare=mode == "--prepare")
        live = opts.live
        data, cache = library_paths(ROOT, resources)
        if settings["DEVELOPMENT_DIR"]:
            data = Path(settings["DEVELOPMENT_DIR"])
        if settings["SEARCH_CACHE_DIR"]:
            cache = Path(settings["SEARCH_CACHE_DIR"])
        if not opts.cache_info:
            needed = (
                ()
                if opts.panel_pilot
                else ("development.json",)
                if opts.mp_blind
                else FILES
            )
            missing = [name for name in needed if not (data / name).is_file()]
            if missing:
                raise ValueError("Missing DEVELOPMENT_DIR files: " + ", ".join(missing))
            for name in needed:
                inputs[RES / "development" / name] = data / name
        sync_cache = opts.prepare_index or opts.prepare_ranking or live
        patterns = [] if opts.cache_info or opts.mp_blind else ["index.json"]
        if opts.prepare_ranking or (opts.use_ranking and not opts.cache_info):
            patterns.append("ranking/dual.json")
        if mode == "--search" and opts.goal:
            patterns.append(
                recipe_dir(opts.mp_blind, opts.decision_tools, opts.panel_pilot)
                + "/*.json"
            )
        for pattern in patterns:
            for path in cache.glob(pattern):
                inputs[ROOT / ".search-cache" / path.relative_to(cache)] = path
        if not (opts.prepare_index or opts.prepare_ranking or opts.check_assets or opts.cache_info):
            run = (opts.run_dir or parent / session).resolve()
        # Keep goal text and public options verbatim. Pass the absolute run directory below.
        flags = iter(tail)
        for flag in flags:
            if flag == "--run-dir":
                next(flags)
            elif not flag.startswith("--run-dir="):
                args.append(flag)
    elif mode == "--evaluate":
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("input", nargs="?", default=ROOT / "input.json")
        parser.add_argument("--reference", default=os.environ.get("DATASET_PATH"))
        opts = parser.parse_args(tail)
        run = parent / session
        env["OUTPUT_DIR"] = str(run)
        source = existing(opts.input)
        inputs[source] = source
        args.append(str(source))
        if opts.reference:
            reference = existing(opts.reference)
            inputs[reference] = reference
            args.extend(["--reference", str(reference)])
    elif mode in ("--run", "--smoke-test", "--resume"):
        parser = argparse.ArgumentParser(allow_abbrev=False)
        resume = mode == "--resume"
        if resume:
            parser.add_argument("run", type=Path)
        else:
            parser.add_argument("--run-dir", type=Path, dest="run")
        if mode == "--run":
            parser.add_argument("--selector", choices=("llm", "utility", "random"), default="llm")
            parser.add_argument("--seed", type=int)
            parser.add_argument("--token-limit", type=int)
            parser.add_argument("--no-gap-model", action="store_true")
        parser.add_argument("--seeds", default=os.environ.get("SEED_PATH"))
        parser.add_argument("--reference", default=os.environ.get("DATASET_PATH"))
        parser.add_argument(
            "--target-exports",
            type=int,
            default=os.environ.get("TARGET_EXPORTS") or None,
        )
        parser.add_argument("--output", default=os.environ.get("OUTPUT_JSON"))
        opts = parser.parse_args(tail)
        run = (opts.run or parent / session).resolve()
        if mode == "--run":
            live = opts.selector == "llm"
            if opts.no_gap_model:
                args.append("--no-gap-model")
            if not live:
                args.extend(["--selector", opts.selector])
            if opts.seed is not None:
                args.extend(["--seed", str(opts.seed)])
            if opts.token_limit is not None:
                if not 16384 <= opts.token_limit <= 8_000_000:
                    parser.error("Token limit must be between 16384 and 8000000")
                args.extend(["--token-limit", str(opts.token_limit)])
        if resume:
            contract = json.loads((run / "contract.json").read_text())
            live = not contract["smoke"] and contract.get("selector", "llm") == "llm"
            args.append(str(run))
            for path in run.rglob("*"):
                if any(part.startswith(".") for part in path.relative_to(run).parts):
                    continue
                if path.is_file() and not path.is_symlink():
                    inputs[path] = path
        for name, key in (("seeds", "seed_csv"), ("reference", "reference")):
            value = getattr(opts, name)
            if resume:
                original = Path(contract[key])
                if value and existing(value).resolve() != original:
                    parser.error("Resume input differs from contract: " + key)
                if original in (
                    RES / "band_gap_processed_5000.csv",
                    ROOT / "runtime/data/stage_a/rep7_seeds.csv",
                ):
                    continue
                value = original
            if value:
                path = existing(value).resolve()
                if path.suffix not in (".csv", ".json"):
                    parser.error("Expected CSV or JSON for " + name)
                inputs[path] = path
                args.extend(["--" + name, str(path)])
        if opts.target_exports is not None:
            if opts.target_exports < 1 or (mode == "--smoke-test" and opts.target_exports != 2):
                parser.error("Invalid export target")
            args.extend(["--target-exports", str(opts.target_exports)])
        if opts.output:
            output = Path(opts.output).resolve()
            if output == ROOT / "input.json" or (output.exists() and output != run / "input.json"):
                raise FileExistsError(output)
    elif argv != ["--check-env"]:
        raise ValueError("Unsupported Colab arguments")
    if run and not resume:
        if run.exists():
            raise FileExistsError(run)
        if mode != "--evaluate":
            args.extend(["--run-dir", str(run)])
    credentials = {}
    if live:
        from setup_api import live_config

        credentials = live_config(require_https=mode == "--search")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    job = {
        "root": str(ROOT),
        "session": session,
        "args": args,
        "live": live,
        "no_gap_model": True,
        "env": env,
        "runtime": settings["COLAB_RUNTIME"],
        "device": settings["DEVICE"],
        "fallback": runtime_order(settings)[1:],
        "sessions": int(settings["COLAB_SESSIONS"]),
        "workers": settings["MAX_WORKERS"],
        "revision": revision,
        "phase": str(Path("runtime/resources") / PHASE),
        "chunk": CHUNK,
        "run": str(run) if run else None,
        "cache": str(ROOT / ".search-cache") if sync_cache else None,
    }
    return job, inputs, resources, credentials, cache, output


# ===========================================================
#                  Job Packaging and Dispatch
# ===========================================================
def pack(bundle, job, inputs, resources):
    """将输入打包成可传输的请求。"""
    files = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "runtime/src",
                "runtime/data",
                "runtime/configs",
                "runtime/resources/manifest.json",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    # A checkout can contain new Python modules and tracked deletions before commit.
    modules = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", "runtime/src/*.py"],
        cwd=ROOT,
    ).decode().split("\0")
    files = sorted({name for name in files + modules if (ROOT / name).is_file()})
    for name in filter(
        None,
        files
        + [
            "generate.sh",
            "requirements.txt",
            "scripts/portable.py",
            "scripts/setup_api.py",
            "scripts/setup_device.py",
            "scripts/setup_resources.py",
        ],
    ):
        inputs[ROOT / name] = ROOT / name
    if (resources / "band_gap_processed_5000.csv").exists():
        for name in verify_installed(resources):
            if name != PHASE:
                inputs[RES / name] = resources / name
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("job.json", json.dumps(job))
        for dest, src in inputs.items():
            if src.resolve().name in (".api.env", ".device.env"):
                raise ValueError("Settings files cannot be used as input")
            z.write(src, str(dest.relative_to("/")))


def restore(archive, logs, job, cache, output):
    """Verify every member before publishing a run, including on scientific failure."""
    with zipfile.ZipFile(archive) as z:
        if bad := z.testzip():
            raise ValueError("Damaged download: " + bad)
        for name in z.namelist():
            if ".." in Path(name).parts or not (
                name in ("runtime.json", "task.log") or name.startswith(("run/", "cache/"))
            ):
                raise ValueError("Unexpected archive path: " + name)
        z.extractall(logs)
    info = json.loads((logs / "runtime.json").read_text())
    if info["session"] != job["session"]:
        raise ValueError("Wrong result session")
    if cache and (logs / "cache").exists():
        for path in (logs / "cache").rglob("*.json"):
            rel = path.relative_to(logs / "cache")
            if (
                str(rel) in ("index.json", "ranking/dual.json")
                or rel.match("recipes/*.json")
                or (
                    len(rel.parts) == 2
                    and rel.parts[0]
                    in {
                        "recipes_mp_full_base",
                        "recipes_mp_full_tools",
                        "recipes_mp_panel_base",
                        "recipes_mp_panel_tools",
                    }
                )
            ):
                dest = cache / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != dest:
                    raise ValueError("Unexpected cache link")
                os.replace(path, dest)
    if job["run"]:
        run = Path(job["run"])
        if (logs / "run").exists():
            run.parent.mkdir(parents=True, exist_ok=True)
            if job["args"][0] == "--resume":
                run.rename(logs / "previous")
            elif run.exists():
                raise FileExistsError(run)
            shutil.move(logs / "run", run)
            print("Local run:", run)
        if info["returncode"] == 0:
            if job["args"][0] in ("--run", "--smoke-test", "--resume"):
                result = json.loads((run / "result.json").read_text())
                structures = json.loads((run / "input.json").read_text())
                if not (
                    result["settled"]
                    and result["release_eligible"]
                    and result["input_sha256"] == digest(run / "input.json")
                    and len(structures)
                    == result["total_structures"]
                    == result["target_exports"]
                    == result["dual_cell_count"]
                    == result["full_hull_count"]
                ):
                    raise ValueError("Incomplete settlement")
                if output and output != run / "input.json":
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with output.open("xb") as dst:
                        dst.write((run / "input.json").read_bytes())
            elif job["args"][0] == "--evaluate":
                if not list(run.glob("evaluation_*/investment_report.json")):
                    raise ValueError("Missing evaluation report")
            elif not (run / "summary.json").is_file():
                raise ValueError("Missing campaign summary")
    archive.unlink()
    return info["returncode"]


# ===========================================================
#                      Allocation Refused
# ===========================================================
class AllocationRefused(RuntimeError):
    """Only a definite allocation rejection may trigger a different machine."""


def release(cli, config, session, refused):
    """释放当前计算资源。"""
    # stop removes the local mapping before sessions queries the server.
    # A lingering assignment is then shown as "[?] <endpoint>".
    endpoint = None
    if config.exists():
        try:
            endpoint = json.loads(config.read_text())[session]["endpoint"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    for attempt in range(3):
        cli("stop", check=False)
        result = cli("sessions", check=False)
        if result.returncode == 0:
            if "No active sessions" in result.stdout:
                return
            active = re.findall(r"^\[([^\]]+)\]\s+(\S+)\s+\|", result.stdout, re.MULTILINE)
            if (
                active
                and (endpoint or refused)
                and all(name != session and host != endpoint for name, host in active)
            ):
                return
        if attempt < 2:
            time.sleep(2)
    message = f"Could not confirm release of {session} ({endpoint or 'unknown endpoint'})"
    print(message, file=sys.stderr, flush=True)
    raise RuntimeError(message)


def dispatch(job, inputs, resources, credentials, cache, output, cancel=None):
    """向工作进程派发任务。"""
    session = job["session"]
    logs = ROOT / "runs/colab" / session
    logs.mkdir(parents=True)
    print("Colab logs:", logs, flush=True)
    started = time.monotonic()
    routes = [job["runtime"], *job.get("fallback", [])]
    for runtime in routes:
        device = remote_device(runtime, job.get("device", "auto"), job["args"][0])
        print(f"{session}: requesting {runtime}, DEVICE={device}", flush=True)
        try:
            attempt_job(
                {**job, "runtime": runtime, "device": device},
                inputs.copy(),
                resources,
                credentials,
                cache,
                output,
                logs,
                cancel,
            )
        except AllocationRefused:
            if runtime == routes[-1]:
                raise
            print(
                f"{session}: {runtime} refused, trying the next configured runtime.",
                flush=True,
            )
        else:
            return
        finally:
            (logs / "elapsed.txt").write_text(f"{time.monotonic() - started:.2f} seconds\n")


def attempt_job(job, inputs, resources, credentials, cache, output, logs, cancel):
    """执行一次远程任务尝试。"""
    session = job["session"]

    def cli(command, *args, code=None, check=True, timeout=0, stream=False):
        """解析命令行并调用相应入口。"""
        if cancel and cancel.is_set() and (command == "upload" or stream):
            raise InterruptedError(f"Cancelled {session}")
        cmd = ["colab", "--config", str(config), command]
        if command != "sessions":
            cmd += ["-s", session]
        if command == "exec":
            cmd += ["--timeout", str(timeout)]
        if stream:
            # Full stdout and stderr are also saved in the VM's task.log.
            if cancel is None:
                return subprocess.run([*cmd, *args], input=code, text=True, check=True)
            # A signal delivered only to the parent must also release long-running shards.
            with subprocess.Popen([*cmd, *args], stdin=subprocess.PIPE, text=True) as proc:
                while True:
                    try:
                        proc.communicate(code, timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        code = None
                        if cancel.is_set():
                            proc.kill()
                            raise InterruptedError(f"Cancelled {session}")
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
                return None
        proc = subprocess.run(
            [*cmd, *args],
            check=False,
            input=code,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # HTTP failures can include the temporary VM proxy token in the URL.
        proc.stdout = re.sub(r"(colab-runtime-proxy-token=)[^&\s]+", r"\1[redacted]", proc.stdout)
        print(proc.stdout, end="", flush=True)
        with (logs / "colab.log").open("a") as logfile:
            logfile.write(proc.stdout)
        if check:
            proc.check_returncode()
        return proc

    def transfer(command, *args):
        """在本地和工作环境间传输文件。"""
        for attempt in range(3):
            if cli(command, *args, check=attempt == 2).returncode == 0:
                return
            time.sleep(2)

    def upload(path, prefix):
        """上传任务所需的数据。"""
        with path.open("rb") as stream:
            index = 0
            while data := stream.read(CHUNK):
                part.write_bytes(data)
                transfer("upload", part, f"/content/{prefix}.{index:05d}")
                index += 1

    previous = {}

    def protect_cleanup():
        """确保退出时执行清理。"""
        if not previous and threading.current_thread() is threading.main_thread():
            for sig in SIGNALS:
                previous[sig] = signal.signal(sig, signal.SIG_IGN)

    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "sessions.json"
        part = Path(tmp) / "part"
        bundle = Path(tmp) / "payload.zip"
        pack(bundle, job, inputs, resources)
        if cancel and cancel.is_set():
            raise InterruptedError(f"Cancelled {session}")
        refused = False
        runtime = job["runtime"]
        shape = ["--high-mem"] if runtime == "cpu-high-mem" else []
        if runtime in GPUS:
            shape = ["--gpu", runtime.upper()]
        try:
            requested = cli("new", *shape, check=False)
            if requested.returncode:
                refused = any(
                    reason in requested.stdout.lower()
                    for reason in (
                        "allocation refused",
                        "backend rejected accelerator",
                        "resource_exhausted",
                    )
                )
                if refused:
                    raise AllocationRefused(f"{runtime} unavailable for {session}")
                requested.check_returncode()
            cli("status")
            upload(bundle, "payload")
            prep = cli("exec", "-f", VM, check=False)
            if prep.returncode == 42 and (resources / PHASE).is_file():
                upload(resources / PHASE, "phase")
            else:
                prep.check_returncode()
            if credentials:
                try:
                    part.touch(mode=0o600)
                    part.chmod(0o600)
                    part.write_text(json.dumps(credentials))
                    transfer("upload", part, "/content/credentials.json")
                finally:
                    part.unlink(missing_ok=True)
            try:
                cli("exec", code="execute(job)\n", stream=True)
            finally:
                protect_cleanup()
                cli("exec", code="collect(job)\n", timeout=600)
                transfer("download", "/content/count.txt", part)
                count = int(part.read_text())
                archive = logs / "results.zip"
                with archive.open("wb") as stream:
                    for i in range(count):
                        transfer("download", f"/content/result.{i:05d}", part)
                        stream.write(part.read_bytes())
                status = restore(archive, logs, job, cache, output)
        finally:
            protect_cleanup()
            try:
                release(cli, config, session, refused)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
    if status:
        raise SystemExit(status)


# ===========================================================
#                     Parallel Evaluation
# ===========================================================
def parallel_evaluation(job, inputs, resources, cancel):
    """并行处理评估分片。"""
    from colab_evaluation import merge, partition, shard

    source_path = Path(job["args"][1])
    if source_path.name in (".device.env", ".api.env"):
        raise ValueError("Settings files cannot be used as input")
    source = source_path.read_bytes()
    structures = json.loads(source)
    batches = partition(structures, job["sessions"])
    if len(batches) < 2:
        print("Evaluation cannot be split safely. Using a single Colab session.")
        return dispatch(job, inputs, resources, {}, None, None)
    print(f"Evaluating in {len(batches)} independent sessions.")
    Path(job["run"]).mkdir(parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        parts = [
            shard(job, inputs, structures, indices, number, Path(scratch))
            for number, indices in enumerate(batches, 1)
        ]
        with ThreadPoolExecutor(max_workers=len(parts)) as executor:
            futures = [
                executor.submit(dispatch, child, files, resources, {}, None, None, cancel)
                for child, files in parts
            ]
            errors = []
            for future in as_completed(futures):
                if error := future.exception():
                    cancel.set()
                    errors.append(error)
            if errors:
                # A sibling's failed cleanup must be visible even when another shard failed first.
                for secondary in errors[1:]:
                    errors[0].add_note(f"Additional Colab failure: {secondary}")
                raise errors[0]
        merge(Path(job["run"]), source, batches, [child for child, _ in parts])


def run(argv):
    """执行选定的任务。"""
    from setup_api import clear_api_env

    session = "topo-" + uuid.uuid4().hex[:12]
    try:
        job, inputs, resources, credentials, cache, output = plan(argv, session)
        clear_api_env()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Invalid Colab input: {exc}") from exc
    if not shutil.which("colab"):
        raise FileNotFoundError("Install the colab CLI and sign in before dispatch")
    cancel = threading.Event()

    def interrupt(signum, frame):
        """响应中断信号并停止任务。"""
        cancel.set()
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupt) for sig in SIGNALS}
    try:
        if job.get("sessions", 1) > 1:
            if job["args"][0] == "--evaluate":
                return parallel_evaluation(job, inputs, resources, cancel)
            print(f"{job['args'][0]} uses one session. Only --evaluate can be sharded.")
        dispatch(job, inputs, resources, credentials, cache, output)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        raise SystemExit(0)
    run(sys.argv[1:])
