"""Configure compute without allocating a runtime or loading API credentials."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".device.env"
GPUS = ("t4", "l4", "g4", "a100", "h100")
RUNTIMES = ("cpu", "cpu-high-mem", *GPUS)
HINTS = {
    "COLAB_FALLBACK": "none or comma-separated alternatives, e.g. l4,cpu-high-mem",
    "COLAB_SESSIONS": "positive integer, parallelism for --evaluate only",
    "MAX_WORKERS": "auto or positive integer per instance",
}
# Public key, option, default and accepted values. Empty paths use project defaults.
FIELDS = {
    "COMPUTE_BACKEND": ("--backend", "colab", ("colab", "local")),
    "COLAB_RUNTIME": ("--runtime", "cpu", RUNTIMES),
    "COLAB_FALLBACK": ("--fallback", "none", ()),
    "COLAB_SESSIONS": ("--sessions", "1", ()),
    "DEVICE": ("--device", "auto", ("auto", "cpu", "cuda")),
    "MAX_WORKERS": ("--workers", "auto", ()),
    "LOCAL_PYTHON": ("--python", "", ()),
    "RESOURCE_DIR": ("--resource-dir", "", ()),
    "DEVELOPMENT_DIR": ("--development-dir", "", ()),
    "SEARCH_CACHE_DIR": ("--cache-dir", "", ()),
}
LEGACY = {
    "COMPUTE_BACKEND": "C4_BACKEND",
    "LOCAL_PYTHON": "C4_PYTHON",
    "RESOURCE_DIR": "C4_RESOURCE_ROOT",
    "MAX_WORKERS": "C4_COLAB_WORKERS",
    "DEVELOPMENT_DIR": "MACROREACT_DATA_DIR",
    "SEARCH_CACHE_DIR": "MACROREACT_CACHE_DIR",
}


# ===========================================================
#                        Saved Settings
# ===========================================================
def saved_settings():
    """读取保存的设备配置。"""
    settings = {}
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key in FIELDS:
                settings[key] = value.strip()
    return settings


def environment():
    """从环境变量读取设备参数。"""
    values = {k: os.environ.get(old) for k, old in LEGACY.items()}
    if os.environ.get("C4_COLAB_HIGH_MEM"):
        values["COLAB_RUNTIME"] = (
            "cpu-high-mem" if os.environ["C4_COLAB_HIGH_MEM"] == "1" else "cpu"
        )
    values.update({k: os.environ[k] for k in FIELDS if os.environ.get(k)})
    return {k: v for k, v in values.items() if v}


def validate(settings):
    """逐层检查输入字段的类型、范围和必填项。"""
    values = {}
    for key, (_, default, choices) in FIELDS.items():
        value = settings.get(key, default).strip()
        if any(c in value for c in ("\r", "\n", "\0")):
            raise ValueError(f"{key} must be a single line")
        if choices and value not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
        if (
            key in ("MAX_WORKERS", "COLAB_SESSIONS")
            and not (key == "MAX_WORKERS" and value == "auto")
            and (not value.isascii() or not value.isdecimal() or int(value) < 1)
        ):
            raise ValueError(f"{key} must be {HINTS[key]}")
        if not default and value:
            # Preserve the virtual environment's interpreter symlink.
            value = os.path.abspath(os.path.expanduser(value))
        values[key] = value
    routes = runtime_order(values)
    if len(routes) != len(set(routes)) or not set(routes) <= set(RUNTIMES):
        raise ValueError("Use distinct Colab runtimes for --runtime and --fallback")
    if (
        values["COMPUTE_BACKEND"] == "colab"
        and values["DEVICE"] == "cuda"
        and not set(routes) <= set(GPUS)
    ):
        raise ValueError("DEVICE=cuda requires GPU runtimes throughout. Use auto for CPU fallback.")
    return values


def runtime_order(values):
    """返回运行环境的选择顺序。"""
    fallback = values["COLAB_FALLBACK"]
    return [
        values["COLAB_RUNTIME"],
        *([] if fallback == "none" else fallback.split(",")),
    ]


def remote_device(runtime, device, mode):
    """确定远程设备类型。"""
    # The library's ranking and campaign contracts explicitly require CPU.
    if mode in ("--search", "--prepare"):
        if device == "cuda":
            raise ValueError("Library search and preparation require DEVICE=cpu or auto.")
        return "cpu"
    return "cuda" if runtime in GPUS and device != "cpu" else "cpu"


def effective_settings():
    """合并环境变量和已保存的设备设置。"""
    return validate(saved_settings() | environment())


def local_python(values):
    """查找本地 Python 解释器。"""
    if values["LOCAL_PYTHON"]:
        return values["LOCAL_PYTHON"]
    python = ROOT / ".venv/bin/python"
    return str(python) if python.is_file() else sys.executable


def worker_cap(value, cpus, memory_kib):
    """获取工作进程的数量上限。"""
    limit = min(cpus, max(1, memory_kib // (5 * 1024**2))) if memory_kib else cpus
    return limit if value == "auto" else min(limit, int(value))


def local_limit(value):
    """确定本地并行上限。"""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 1024
    except (AttributeError, ValueError, OSError):
        memory = 0
    return worker_cap(value, cpus, memory)


def save(values):
    """保存当前配置。"""
    with tempfile.NamedTemporaryFile("w", dir=ENV_FILE.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            for key, value in values.items():
                f.write(f"{key}={value}\n")
            f.flush()
            os.fchmod(f.fileno(), 0o600)
            os.replace(tmp, ENV_FILE)
        finally:
            tmp.unlink(missing_ok=True)


def test_settings(values):
    """Use only account metadata, interpreter metadata and local file checks."""
    if values["DEVELOPMENT_DIR"]:
        sys.path.insert(0, str(ROOT / "runtime/src"))
        from arch_v2.macroreact.cli import FILES

        missing = [name for name in FILES if not (Path(values["DEVELOPMENT_DIR"]) / name).is_file()]
        if missing:
            raise ValueError("Missing DEVELOPMENT_DIR files: " + ", ".join(missing))
    if values["RESOURCE_DIR"] or values["COMPUTE_BACKEND"] == "local":
        resources = ROOT / "runtime/resources"
        manifest = json.loads((resources / "manifest.json").read_text())
        folder = Path(values["RESOURCE_DIR"] or resources)
        if any(not (folder / name).is_file() for name in manifest["files_sha256"]):
            raise ValueError(
                "Incomplete RESOURCE_DIR. Run --setup-resources or set --resource-dir."
            )
    if values["COMPUTE_BACKEND"] == "colab":
        if not shutil.which("colab"):
            raise ValueError("Install the colab CLI and sign in first.")
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                ["colab", "--config", str(Path(tmp) / "sessions.json"), "usage"],
                check=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
            )
        print("Colab account reachable. No runtime requested.")
    else:
        code = """import sys, importlib.util
if sys.version_info < (3, 11): sys.exit('Python 3.11+ required')
missing = [m for m in ('torch', 'chgnet', 'ase', 'pymatgen', 'spglib') if not importlib.util.find_spec(m)]
if missing: sys.exit('Missing packages: ' + ', '.join(missing))
"""
        if values["DEVICE"] == "cuda":
            code += "import torch\nif not torch.cuda.is_available(): sys.exit('CUDA unavailable')\n"
        subprocess.run([local_python(values), "-I", "-B", "-c", code], check=True, timeout=30)
        print(f"Local environment found. Worker cap {local_limit(values['MAX_WORKERS'])}.")


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main(argv=None):
    """解析命令行选项并启动对应任务。"""
    parser = argparse.ArgumentParser(
        prog="bash generate.sh --DEVICE setup",
        description=__doc__,
        allow_abbrev=False,
        epilog="Fallback is opt-in on allocation refusal only. GPU auto uses CUDA except for "
        "CPU-only --prepare and --search. Other than --evaluate, tasks use one session.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--show", action="store_true", help="Show effective values and sources")
    actions.add_argument("--clear", action="store_true", help="Remove the saved settings only")
    actions.add_argument("--from-env", action="store_true", help="Save the effective environment")
    parser.add_argument("--test", action="store_true", help="Check access without starting a VM")
    for key, (option, default, choices) in FIELDS.items():
        parser.add_argument(
            option,
            dest=key,
            choices=choices or None,
            help=f"{key} (default {default or 'project path'}) {HINTS.get(key, '')}",
        )
    args = parser.parse_args(argv)
    direct = {k: vars(args)[k] for k in FIELDS if vars(args)[k] is not None}
    if (args.show or args.clear) and (direct or args.test):
        parser.error("Use --show or --clear alone")
    try:
        if args.clear:
            ENV_FILE.unlink(missing_ok=True)
            print("Cleared saved compute settings.")
            return
        if (
            not (args.show or args.test)
            and not (direct or args.from_env)
            and not sys.stdin.isatty()
        ):
            parser.error("Use --from-env or specify options in non-interactive mode")
        if not args.show and (direct or args.from_env or not args.test):
            raw = saved_settings()
            if args.from_env:
                raw.update(environment())
            elif not direct:
                for key, (_, default, choices) in FIELDS.items():
                    current = raw.get(key, default)
                    hint = "/".join(choices) or HINTS.get(key, "optional path")
                    reply = input(f"{key} ({hint}) [{current}]: ").strip()
                    raw[key] = reply or current
            candidate = validate(raw | direct)
            validate(candidate | environment())
            save(candidate)
            print("Saved .device.env (0600). Environment variables take precedence.")
        values = effective_settings()
        env, saved = environment(), saved_settings()
        for key, value in values.items():
            source = "env" if key in env else "file" if key in saved else "default"
            print(f"{key}={value or '(default)'} [{source}]")
        if args.test:
            test_settings(values)
    except (
        ValueError,
        EOFError,
        KeyboardInterrupt,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
