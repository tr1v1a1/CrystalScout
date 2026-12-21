"""Executed by colab exec in a fresh Colab kernel. Keep the job in a child process."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
CONTENT = Path("/content")


# ===========================================================
#                         Unpack Parts
# ===========================================================
def unpack_parts(prefix, dest):
    """解包分片数据。"""
    with dest.open("wb") as out:
        for part in sorted(CONTENT.glob(prefix + ".*")):
            with part.open("rb") as src:
                shutil.copyfileobj(src, out)
            part.unlink()


def prepare():
    """准备任务所需的输入。"""
    bundle = CONTENT / "upload.zip"
    unpack_parts("payload", bundle)
    with zipfile.ZipFile(bundle) as z:
        job = json.loads(z.read("job.json"))
        # Keep absolute run/contract paths identical on the VM and the host.
        for name in z.namelist():
            if name == "job.json":
                continue
            path = Path("/") / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    bundle.unlink()
    return job


def command(args, cwd, env=None, check=True):
    """构造执行命令。"""
    # A kernel's inherited file descriptors do not reach colab exec.
    with (
        (CONTENT / "task.log").open("a") as log,
        subprocess.Popen(
            args,
            env=env,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc,
    ):
        for line in proc.stdout:
            if env and env.get("API_KEY"):
                line = line.replace(env["API_KEY"], "[redacted]")
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = proc.wait()
        if code and check:
            raise subprocess.CalledProcessError(code, args)
        return code


def execute(job):
    """按给定配置执行任务并返回结果。"""
    root = Path(job["root"])
    cpu = len(os.sched_getaffinity(0))
    mem = int(Path("/proc/meminfo").read_text().split()[1])
    sys.path.insert(0, str(root / "scripts"))
    from setup_api import KEYS, normalize_effort
    from setup_device import worker_cap

    workers = worker_cap(job["workers"], cpu, mem)
    info = {
        "session": job["session"],
        "revision": job["revision"],
        "cpu_count": cpu,
        "cpu_model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "memory_kib": mem,
        "runtime": job["runtime"],
        "device": job["device"],
        "workers": workers,
        "platform": platform.platform(),
    }
    print(json.dumps(info), flush=True)
    env = dict(os.environ, **job["env"])
    for key in KEYS:
        env.pop(key, None)
    env.pop("UV_SYSTEM_PYTHON", None)
    env.update(
        COMPUTE_BACKEND="local",
        DEVICE=job["device"],
        MAX_WORKERS=str(workers),
        _SEARCH_REVISION=job["revision"],
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    python = root / ".venv/bin/python"
    env["LOCAL_PYTHON"] = str(python)
    started = time.monotonic()
    info["returncode"] = 1
    credentials = CONTENT / "credentials.json"
    try:

        def call(*args):
            """在工作目录中执行指定命令。"""
            command(args, root, env)

        call("uv", "venv", "--python", "3.12", ".venv")
        call(
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--torch-backend",
            "auto" if job["device"] == "cuda" else "cpu",
            "-r",
            "requirements.txt",
        )
        call(python, "--version")
        if job["device"] == "cuda":
            call(
                python,
                "-c",
                "import torch; torch.zeros(1, device='cuda'); print(torch.cuda.get_device_name())",
            )
        if (CONTENT / "phase.00000").exists():
            unpack_parts("phase", root / job["phase"])
        if job["args"][0] in ("--prepare", "--search"):
            call("bash", "generate.sh", "--check-env")
        if credentials.exists():
            if not job.get("live"):
                raise ValueError("Unexpected API settings for an offline job")
            values = json.loads(credentials.read_text())
            credentials.unlink()
            values["REASONING_EFFORT"] = normalize_effort(values.get("REASONING_EFFORT"))
            env = dict(env, **{key: values[key] for key in KEYS})
        elif job.get("live"):
            raise ValueError("Missing temporary API settings")
        launch = time.monotonic()
        info["setup_seconds"] = launch - started
        info["returncode"] = command(["bash", "generate.sh", *job["args"]], root, env, check=False)
        info["task_seconds"] = time.monotonic() - launch
    finally:
        credentials.unlink(missing_ok=True)
        info["elapsed_seconds"] = time.monotonic() - started
        (CONTENT / "runtime.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info), flush=True)


# ===========================================================
#                      Result Collection
# ===========================================================
def collect(job):
    """收集任务输出。"""
    archive = CONTENT / "results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        z.write(CONTENT / "runtime.json", "runtime.json")
        z.write(CONTENT / "task.log", "task.log")
        for key in ("run", "cache"):
            if job[key]:
                folder = Path(job[key])
                for item in folder.rglob("*"):
                    if item.is_file() and not item.is_symlink():
                        z.write(item, key + "/" + str(item.relative_to(folder)))
    count = 0
    with archive.open("rb") as src:
        while data := src.read(job["chunk"]):
            (CONTENT / f"result.{count:05d}").write_bytes(data)
            count += 1
    (CONTENT / "count.txt").write_text(str(count))


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        raise SystemExit(0)
    job = prepare()
    # Only fetch the large compressed diagram from its verified public source.
    # The host can supply the cached copy if that source is unavailable.
    if command(
        ["python3", "-B", "scripts/setup_resources.py", "--download"],
        job["root"],
        check=False,
    ):
        raise SystemExit(42)
