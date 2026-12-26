"""Ordered dispatch to persistent, independently supervised CPU workers."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from uuid import uuid4

from agent import selection
from memory.campaign_state import append
from memory.resource_guard import process_sizes
from physics.assets import read, save


# ===========================================================
#               Worker Memory and Process Limits
# ===========================================================
def resident(pid):
    """获取常驻内存占用。"""
    if sys.platform == "darwin":
        m = process_sizes(pid)
        return max(m["resident"], m["footprint"])
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except FileNotFoundError as exc:
        raise ProcessLookupError(pid) from exc
    return (
        int(next(line.split()[1] for line in lines if line.startswith("VmRSS:"))) * 1024
    )


def worker_limit(requested):
    """计算工作进程数上限。"""
    limit = os.environ.get("MAX_WORKERS", "auto")
    return requested if limit == "auto" else min(requested, max(1, int(limit)))


# ===========================================================
#                   Persistent Physics Pool
# ===========================================================
class PersistentPhysicsPool:
    """复用物理评估进程并管理轮换。"""
    def __init__(
        self, run, reference, policy, workers=4, rotate=120, *, isolated=False, no_gap_model=True
    ):
        """Initialize PersistentPhysicsPool state and dependencies."""
        if isolated and workers != 1:
            raise ValueError("Recovery requires one fresh worker")
        self.isolated = isolated
        self.no_gap_model = True
        self.root = Path(run) / "physics_pool" / uuid4().hex
        self.root.mkdir(parents=True)
        self.reference = Path(reference) if reference is not None else None
        self.policy = policy
        self.workers = worker_limit(workers)
        self.rotate = rotate
        self.command = [sys.executable, "-B", "-m", "agent.seed_runner", "worker"]
        self.slots = {}
        self.serial = 0
        self.started = 0

    def launch(self, i):
        """启动指定的工作进程。"""
        self.started += 1
        folder = self.root / f"worker_{self.started:04d}"
        folder.mkdir()
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for k in ("API_KEY", "MODEL", "API_BASE_URL", "REASONING_EFFORT",
                  "CRYSTAL_API_KEY", "EXTERNAL_LLM_API_KEY"):
            env.pop(k, None)
        if self.isolated and sys.platform == "darwin":
            env.update(MallocAggressiveMadvise="1", MallocMediumZone="0", MallocNanoZone="0")
        with (folder / "worker.log").open("wb") as log:
            proc = subprocess.Popen(
                [
                    *self.command,
                    str(folder),
                    str(self.reference) if self.reference is not None else "--mp-blind",
                    "--no-gap-model",
                ],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                close_fds=True,
            )
        self.slots[i] = dict(
            proc=proc, dir=folder, born=time.monotonic(), count=0, job=None
        )
        self.event(i, "started", pid=proc.pid)

    def event(self, i, action, **data):
        """记录进程生命周期事件。"""
        append(
            self.root / "events.jsonl",
            dict(slot=i, event=action, time=time.time(), **data),
        )

    def stop(self, i, reason):
        """停止工作进程。"""
        w = self.slots.pop(i)
        p = w["proc"]
        if p.poll() is None:
            if reason in ("closed", "rotation", "memory_rotation"):
                p.stdin.close()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
            else:
                p.kill()
        p.wait()
        if not p.stdin.closed:
            p.stdin.close()
        self.event(
            i, reason, pid=p.pid, returncode=p.returncode, formal_tasks=w["count"]
        )

    def __enter__(self):
        """进入上下文并返回可用实例。"""
        try:
            for i in range(self.workers):
                self.launch(i)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        """释放当前实例管理的资源。"""
        for i in list(self.slots):
            self.stop(i, "closed")

    def __exit__(self, *args):
        """在离开上下文时清理资源。"""
        self.close()

    def map(self, kind, values):
        """将任务分发给工作进程并收集结果。"""
        if self.isolated and (self.serial or kind != "candidate" or len(values) != 1):
            raise ValueError("Only one recovery attempt is allowed")
        indices = range(len(values))
        if (
            "speed" in selection.flags()
            and kind == "candidate"
            and len(values) > self.workers
        ):
            # Start larger structures first, restore the original order on return.
            indices = sorted(
                indices, key=lambda i: -len(read(values[i]["row"]["raw_path"])["sites"])
            )
        pending = deque((i, 0) for i in indices)
        result = [None] * len(values)
        remaining = len(values)
        while remaining:
            for i in range(self.workers):
                w = self.slots[i]
                p = w["proc"]
                job = w["job"]
                if job:
                    index, retry, dir_, start = job
                    done = dir_ / "reply.json"
                    if done.exists():
                        reply = read(done)
                        if reply.get("job") != dir_.name:
                            raise ValueError("Physics result belongs to another task")
                        if "fatal" in reply:
                            raise RuntimeError(
                                f"Scientific worker contract failed: {reply['fatal']} ({dir_})"
                            )
                        if reply.get("infrastructure_fault"):
                            reason = "infrastructure_fault"
                        else:
                            result[index] = reply["value"]
                            remaining -= 1
                            w["job"] = None
                            w["count"] += kind == "candidate"
                            # The guard checks a lifetime peak which cannot fall.
                            # Keep this receipt, then retire the process before
                            # the next job inherits a guaranteed rejection.
                            peak = reply.get("peak_rss_bytes", 0)
                            if self.isolated:
                                continue
                            if peak >= self.policy["soft_bytes"]:
                                self.stop(i, "memory_rotation")
                                self.launch(i)
                            elif w["count"] >= self.rotate:
                                self.stop(i, "rotation")
                                self.launch(i)
                            continue
                    else:
                        reason = None
                        try:
                            if resident(p.pid) > self.policy["hard_bytes"]:
                                reason = "memory"
                        except ProcessLookupError:
                            pass
                        if p.poll() is not None:
                            reason = "worker_crash"
                        if time.monotonic() - start > self.policy["wall_s"]:
                            reason = "wall"
                        if reason is None:
                            continue
                    self.event(
                        i,
                        "task_failure",
                        task=kind,
                        index=index,
                        try_index=retry,
                        reason=reason,
                    )
                    self.stop(i, reason)
                    if self.isolated:
                        return [dict(failure=reason, attempts=1)]
                    self.launch(i)
                    if retry == 0 and reason in (
                        "worker_crash",
                        "infrastructure_fault",
                    ):
                        pending.appendleft((index, 1))
                    else:
                        result[index] = dict(failure=reason, attempts=retry + 1)
                        remaining -= 1
                elif pending:
                    if not (w["dir"] / "ready.json").exists():
                        if p.poll() is not None or time.monotonic() - w["born"] > 180:
                            raise RuntimeError(
                                f"Physics worker failed to initialize ({w['dir']})"
                            )
                        continue
                    index, retry = pending.popleft()
                    self.serial += 1
                    task = self.root / f"job_{self.serial:06d}"
                    task.mkdir()
                    save(
                        task / "request.json",
                        dict(kind=kind, value=values[index], retry=retry),
                    )
                    w["job"] = (index, retry, task, time.monotonic())
                    try:
                        p.stdin.write(str(task) + "\n")
                        p.stdin.flush()
                    except BrokenPipeError:
                        pass
            if remaining:
                time.sleep(0.006 if self.workers > 4 else 0.025)
        return result
