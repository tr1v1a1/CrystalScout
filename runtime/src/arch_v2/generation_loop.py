"""调度结构生成、候选选择和物理评估。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import fcntl
import signal
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from pymatgen.core import Structure

from arch_v2.assets import auxiliary

from . import campaign_state as state_io
from .assets import digest, read, save
from .ballots import OUTPUT, RESERVE, scheduling_calls
from .ballots import records as records
from .ballots import request_metrics as request_metrics
from .lazy_matcher import LazyMenuAndBucketMatcher
from .worker_pool import PersistentPhysicsPool


# ===========================================================
#                            Limits
# ===========================================================
@dataclass(frozen=True)
class Limits:
    """控制一次生成任务的导出数、时间与请求上限。"""
    target_exports: int = 1000
    formal_limit: int = 1350
    raw_limit: int = 3200
    calls: int = 900
    tokens: int = 8_000_000
    generation_seconds: int = 28800
    wall_seconds: int = 36000
    arm_retries: int = 0
    batch_decisions: int = 8


SMOKE = Limits(2, 10, 20, 6, 96000, 1800, 3600, 0, 1)


def manifest_inputs(source, reference):
    """汇总运行合同所需的输入标识。"""
    return dict(
        seed_csv=digest(source),
        reference=digest(reference),
        phase76=digest(auxiliary("phase76.pkl.gz")),
        policy=digest(auxiliary("policy.json")),
    )


def indexes(state):
    """构造按编号查找运行记录的索引。"""
    seen = LazyMenuAndBucketMatcher()
    for n in state["nodes"]:
        seen.add(n["id"], Structure.from_dict(read(Path(n["path"]))))
    for batch in state["records"]:
        for row in read(Path(batch)):
            if "raw_path" in row:
                seen.add(
                    row["candidate_id"],
                    Structure.from_dict(read(Path(row["raw_path"]))),
                )
    return seen


def stop_reason(s, limits, started):
    """根据当前产量和剩余预算判断是否结束生成。"""
    if len(s["healthy"]) >= limits.target_exports:
        return "healthy_target"
    if s["token_upper"] + RESERVE > limits.tokens:
        return "token_limit"
    for key, limit in (
        ("raw", limits.raw_limit),
        ("formal", limits.formal_limit),
        ("calls", limits.calls),
    ):
        used = scheduling_calls(s) if key == "calls" else s[key]
        if used >= limit:
            return key + "_limit"
    if time.time() - started >= limits.generation_seconds:
        return "generation_time_limit"
    return None


# ===========================================================
#                      Delivery Execution
# ===========================================================
def run_delivery(
    run,
    source,
    reference,
    intake,
    smoke,
    resume,
    gates,
    credentials,
    ballot,
    *,
    external_seeds=False,
    target_exports=None,
):
    """启动或恢复分批生成，并在冻结输出后统一结算。"""
    from .campaign_state import checked_intake
    from .stage_a.batch_control import run_batch
    from .stage_a.intake import load_external_seeds, reference_scope
    from .terminal import verify_terminal

    run = Path(run).resolve()
    if resume:
        contract = read(run / "contract.json")
        source, reference, intake = (
            Path(contract["seed_csv"]),
            Path(contract["reference"]),
            contract["prepared"],
        )
        limits = Limits(**contract["limits"])
        external_seeds = contract.get("external_seeds", False)
    else:
        source, reference = Path(source).resolve(), Path(reference).resolve()
        limits = SMOKE if smoke else Limits()
        if target_exports is not None:
            if target_exports < 1 or (smoke and target_exports != SMOKE.target_exports):
                raise ValueError("Target must be positive (exactly 2 for --smoke-test)")
            limits = replace(limits, target_exports=target_exports)
    hashes = manifest_inputs(source, reference)
    if resume and (
        contract.get("version") != "turbo_v3"
        or any(contract["hashes"].get(k) != v for k, v in hashes.items())
    ):
        raise ValueError("Resume protocol or resources differ")
    seeds = (
        load_external_seeds(source)
        if external_seeds
        else checked_intake(Path(intake), source)
    )
    formulas, _ = reference_scope(reference)
    key, config = credentials()
    seed_digest = digest(source if external_seeds else Path(intake) / "seeds.json")
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    with (run / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            contract = read(run / "contract.json")
        else:
            contract = dict(
                version="turbo_v3",
                started=time.time(),
                seed_csv=str(source),
                reference=str(reference),
                prepared=str(Path(intake).resolve()),
                hashes=hashes,
                limits=asdict(limits),
                smoke=smoke,
                external_seeds=external_seeds,
            )
        identity = state_io.stamp(
            {
                k: config[k]
                for k in (
                    "api_base_url",
                    "api_provider_mode",
                    "default_model",
                    "default_reasoning_effort",
                )
            }
        )
        if resume and contract.get("editor_identity", identity) != identity:
            raise ValueError("Model service identity differs from this run")
        contract["editor_identity"] = identity
        if resume and contract.get("seeds_sha256", seed_digest) != seed_digest:
            raise ValueError("Changed intake")
        contract["seeds_sha256"] = seed_digest
        save(run / "contract.json", contract)
        if resume and (run / "result.json").is_file():
            result = read(run / "result.json")
            if result.get("settled"):
                return result
        started = contract["started"]
        left = started + limits.wall_seconds - time.time()
        if left <= 0:
            raise TimeoutError("Wall budget exhausted")

        def timeout(*args):
            """将本次超时转换为可记录的运行异常。"""
            raise TimeoutError("Arm wall time exhausted")

        old = signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, left)
        try:
            bank = []
            save(run / "seeds.json", seeds)
            if (run / "checkpoint.json").exists():
                state = state_io.restore(run)
                gates.begin(run, state)
            else:
                state = state_io.initial_state(run, seeds)
                state_io.commit(run, state)
            if resume:
                state_io.append(
                    run / "resume_events.jsonl",
                    dict(time=state_io.now(), last_committed_batch=state["batch"]),
                )
            if not stop_reason(state, limits, started):
                config.update(
                    max_output_tokens=OUTPUT,
                    request_token_reserve=RESERVE,
                    catalog_response_policy="compact_ids",
                )
                seen = indexes(state)
                cache = {}
                for i in range(1, state["batch"] + 1):
                    cache.update(
                        read(run / f"batch_{i:04d}" / "menu_prescreen.json")["scores"]
                    )
                with PersistentPhysicsPool(
                    run, reference, read(auxiliary("policy.json"))
                ) as pool:
                    while not stop_reason(state, limits, started):
                        if not run_batch(
                            run,
                            state,
                            seeds,
                            bank,
                            cache,
                            formulas,
                            seen,
                            pool,
                            limits,
                            key,
                            config,
                            gates,
                            ballot,
                        ):
                            break
                        print(
                            f"Batch {state['batch']} | {len(state['healthy'])}/{limits.target_exports} healthy | "
                            f"{state['formal']} formal, {state['calls']} requests",
                            flush=True,
                        )
            reason = stop_reason(state, limits, started) or "frontier_exhausted"
            out = verify_terminal(run, state, limits, reference, started, reason)
            out.update(
                protocol_version="turbo_v3",
                menu_prescreen_stats=state.get("menu_prescreen_stats", {}),
                timing=dict(
                    state.get("timing", {}),
                    settlement_seconds=out["settlement_seconds"],
                    total_wall_seconds=out["wall_seconds"],
                ),
            )
            save(run / "result.json", out)
            return out
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
