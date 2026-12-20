"""Serial CPU controls for the full-library 1,000-export campaign.

Run probe before run. Both take the same optional --reference path to the
archived full campaign. Preparation and diagnostic results are never timed
as part of a formal campaign. Each child has its own process and output.
"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from itertools import islice
from pathlib import Path

from macroreact_folds import ROOT, check, environment, write_new


# ===========================================================
#                 Configuration and Constants
# ===========================================================
BASE = ROOT / "runs/macroreact_ablation_1000"
EXTRA = "single_no_topo_gate"
REPEATS = {"random_rank": "random_repeat", EXTRA: EXTRA + "_repeat"}

# Inherit the guard in workers and separate evaluation interpreters. File
# sockets are local IPC. Record attempts before raising, even if caught.
GUARD = """
import os, sys, socket
from pathlib import Path
folder = Path(os.environ['OFFLINE_RECEIPTS'])
def offline(event, args):
    if event in ('socket.connect', 'socket.sendto', 'socket.sendmsg', 'socket.getaddrinfo'):
        if event != 'socket.getaddrinfo' and args[0].family == socket.AF_UNIX:
            return
        with (folder / 'attempts').open('a') as log:
            print(os.getpid(), event, file=log)
        raise PermissionError('Offline experiment')
sys.addaudithook(offline)
(folder / str(os.getpid())).touch()
"""


# ===========================================================
#               Input Files and Resource Loading
# ===========================================================
def read(path):
    """读取输入记录。"""
    return json.loads(path.read_text())


def launch_env(arm, guard):
    """构造子进程使用的环境。"""
    env = environment(7)
    physics = "off" if arm == "legacy_physics" else "all"
    env.update(
        TOPOMAT_ORAL_A=physics,
        MACROREACT_CACHE_DIR=str(BASE / "cache" / physics),
        MPLCONFIGDIR=str(BASE / "mpl"),
        XDG_CACHE_HOME=str(BASE / "cache"),
        PYTHONPATH=os.pathsep.join([str(guard), env["PYTHONPATH"]]),
        OFFLINE_RECEIPTS=str(guard),
    )
    return env


def dispatch(folder):
    """派发选定的消融实验。"""
    with (folder / "candidates.jsonl").open() as f:
        return [json.loads(line) for line in islice(f, 40)]


def first_wave(folder):
    """提取首轮派工记录。"""
    keys = (
        "candidate_id",
        "root_id",
        "parent_id",
        "action",
        "edited_sha256",
        "input_sha256",
        "status",
        "admission",
    )
    rows = dispatch(folder)
    wave = read(folder / "wave_01.json")
    check(
        len(rows) == len(wave["outcomes"]) == wave["counts"]["F"] == 40,
        "Incomplete first wave",
    )
    return [
        (tuple(row.get(k) for k in keys), outcome)
        for row, outcome in zip(rows, wave["outcomes"], strict=True)
    ]


def check_probe(folder, arm):
    """核验探测结果。"""
    from audit_macroreact_folds import check_workers, unresolved

    c = read(folder / "contract.json")
    s = read(folder / "summary.json")
    r = read(folder / "result.json")
    pool = read(folder / "initial_pool.json")
    check(
        c["ablation"] == arm
        and c["probe"]
        and c["seed"] == 7
        and c["index"]["hit"]
        and not c["live"]
        and not c["requests"],
        "Probe configuration",
    )
    check(
        pool["editable"] == 1879 and pool["frameworks"] == 596, "Development coverage"
    )
    check(
        s["F"] == 40
        and not any(s["usage"].values())
        and r["settled"]
        and not r["unknown"]
        and not read(folder / "wall.json")["attempts"],
        "Probe settlement",
    )
    workers = check_workers(
        folder, 40, read(folder / "terminal_batch/phase_verification.json")
    )
    check(all(w["code"] == 0 for w in workers), "Worker shutdown")
    rows = dispatch(folder)
    check(not any(unresolved(x) for x in rows), "Unresolved probe")
    operations = Counter(x["action"]["operation"] for x in rows)
    trivial = sum(x["prescreen"]["xbert_class"] == "trivial" for x in rows)
    check(
        (trivial > 0) == (arm in ("no_topo_gate", EXTRA)),
        "Incorrect topology screening",
    )
    check(
        arm not in ("single_only", EXTRA) or operations == {"single_site": 40},
        "Mixed operation",
    )
    if arm == "legacy_physics":
        check(
            c["physics"] == "off"
            and all(
                x["prescale"] == 1
                and not x["relaxation"].get("relax_cell")
                and x["relaxation"].get("step_limit") == 40
                for x in rows
            ),
            "Variable cell path",
        )
        a, b = [read(BASE / "cache" / flag / "index.json") for flag in ("all", "off")]
        check(
            a["key"]["substitutions"] != b["key"]["substitutions"]
            and a["clusters"] == b["clusters"],
            "Index isolation",
        )
    else:
        check(c["physics"] == "all", "Unexpected physics")
    return dict(
        operations=operations,
        trivial=trivial,
        workers=len(workers),
        F=s["F"],
        N=s["N"],
        S=s["SUN"],
        T=s["T"],
        I=r["Y_T_invest"],
    )


# ===========================================================
#                            Timed
# ===========================================================
def timed(arm, dest, probe):
    """记录实验运行耗时。"""
    check(not dest.exists(), f"Existing experiment {dest}")
    guard = dest.with_suffix(".offline")
    guard.mkdir(parents=True)
    (guard / "sitecustomize.py").write_text(GUARD)
    env = launch_env(arm, guard)
    args = [sys.executable, "-B", __file__, "child", "--arm", arm, "--dest", str(dest)]
    if probe:
        args.append("--one-wave")
    print(time.ctime(), dest.name, "starting", flush=True)
    with dest.with_suffix(".log").open("x") as log:
        start = time.time()
        tick = time.monotonic()
        job = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
        code = job.wait()
        elapsed = time.monotonic() - tick
    attempts = (
        (guard / "attempts").read_text().splitlines()
        if (guard / "attempts").exists()
        else []
    )
    check(code == 0, f"Inspect {dest.with_suffix('.log')}")
    contract = read(dest / "contract.json")
    write_new(
        dest / "wall.json",
        dict(
            started=start,
            wall_s=elapsed,
            pid=job.pid,
            returncode=code,
            revision=contract["revision"],
            attempts=attempts,
        ),
    )
    (events,) = (dest / "physics_pool").glob("*/events.jsonl")
    pids = {json.loads(x)["pid"] for x in events.read_text().splitlines()} | {job.pid}
    check(
        not attempts and all((guard / str(pid)).is_file() for pid in pids),
        "Offline guard",
    )
    summary = read(dest / "summary.json")
    check(not any(summary["usage"].values()), "Online usage")
    print(
        dest.name,
        "wall_s",
        round(elapsed, 2),
        {k: summary[k] for k in ("F", "N", "SUN", "T", "stop")},
        flush=True,
    )


def preflight(arms, reference, *, launch=False):
    """检查运行所需的前置条件。"""
    base = BASE / "probe"
    report = {}
    for arm in arms:
        for name in (arm, REPEATS[arm]) if arm in REPEATS else (arm,):
            dest = base / name
            if launch and not dest.exists():
                timed(arm, dest, True)
            check((dest / "wall.json").is_file(), "Missing probe receipt")
            report[name] = check_probe(dest, arm)
            print(name, report[name], file=sys.stderr, flush=True)
            if name != arm:
                check(
                    first_wave(dest) == first_wave(base / arm),
                    f"Unstable first wave for {arm}",
                )
    if "full" not in arms:
        return report
    full = first_wave(base / "full")
    other = first_wave(base / "random_rank")

    def edits(rows):
        """提取首波派工的编辑键，用于比较抽样结果。"""
        return {key[4] for key, _ in rows}

    report["random_changed"] = len(edits(other) - edits(full))
    check(report["random_changed"] > 0, "Unchanged random sample")
    report["reuse"] = reference is not None and full == first_wave(reference)
    print(
        "Full reuse",
        report["reuse"],
        "random changed",
        report["random_changed"],
        file=sys.stderr,
        flush=True,
    )
    return report


def verified_probes(arms, reference):
    """收集通过校验的探测记录。"""
    # Preserve the first campaign's receipts when completing the factorial design.
    extra = BASE / f"preflight_{EXTRA}.json"
    if arms == (EXTRA,):
        saved = read(extra)
    else:
        saved = read(BASE / "preflight.json")
        if EXTRA not in saved:
            added = read(extra)
            check(set(added) == {EXTRA, REPEATS[EXTRA]}, "Unexpected extra probe")
            saved.update(added)
    check(saved == preflight(arms, reference), "Probe verification failed")
    return saved


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main():
    """解析命令行选项并启动对应任务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "probe", "run", "child"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--arm", help=f"Probe or run only the added control ({EXTRA})")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--one-wave", action="store_true")
    args = parser.parse_args()
    check(
        ROOT == Path.cwd() and __debug__, "Run from repository root with checks enabled"
    )
    from arch_v2.macroreact.campaign import ABLATIONS, run_campaign

    if args.mode != "child" and args.arm is not None:
        if args.mode not in ("probe", "run") or args.arm != EXTRA:
            parser.error(f"Only probe or run --arm {EXTRA} is supported")
    arms = (args.arm,) if args.arm else ABLATIONS

    if args.mode == "child":
        check(
            (Path(os.environ["OFFLINE_RECEIPTS"]) / str(os.getpid())).exists(),
            "No offline guard",
        )
        check(
            args.dest.resolve().is_relative_to(BASE) and args.arm in ABLATIONS,
            "Invalid experiment",
        )
        run_campaign(args.dest, "1000", ablation=args.arm, probe=args.one_wave)
    elif args.mode == "prepare":
        BASE.mkdir(parents=True, exist_ok=True)
        for arm in ("full", "legacy_physics"):
            env = launch_env(arm, BASE)
            code = (
                "from arch_v2.macroreact.campaign import open_library; print(open_library(prepare=True,legacy="
                + str(arm == "legacy_physics")
                + ").summary())"
            )
            subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
    elif args.mode == "probe":
        name = f"preflight_{args.arm}.json" if args.arm else "preflight.json"
        write_new(BASE / name, preflight(arms, args.reference, launch=True))
    else:
        saved = verified_probes(arms, args.reference)
        for arm in arms:
            if arm == "full" and saved["reuse"]:
                continue
            dest = BASE / arm
            if not dest.exists():
                timed(arm, dest, False)
            check(
                first_wave(dest) == first_wave(BASE / "probe" / arm),
                "First wave changed",
            )
            check(read(dest / "wall.json")["returncode"] == 0, "Unfinished run")


if __name__ == "__main__":
    main()
