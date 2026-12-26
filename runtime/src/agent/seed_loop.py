"""调度结构生成、候选选择和物理评估。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import fcntl
import random
import signal
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from pymatgen.core import Structure

from llm.ballots import OUTPUT, RESERVE, records, request_metrics, scheduling_calls
from memory import campaign_state as state_io
from memory.structure_index import LazyMenuAndBucketMatcher
from physics.assets import CSV, RUNTIME, auxiliary, digest, read, save
from physics.worker_pool import PersistentPhysicsPool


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


def manifest_inputs(source):
    """汇总运行合同所需的输入标识。"""
    return dict(
        seed_csv=digest(source),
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
    selector="llm",
    seed=None,
    token_limit=None,
    no_gap_model=True,
):
    """启动或恢复分批生成，并在冻结输出后统一结算。"""
    from agent import selection
    from agent.batch_control import run_batch
    from memory.campaign_state import checked_intake
    from memory.intake import load_external_seeds
    from physics import edit_policy
    from physics.evaluation.terminal import verify_terminal
    from physics.mp_reference import MPFormulas

    run = Path(run).resolve()
    if resume:
        contract = read(run / "contract.json")
        source, reference, intake = (
            Path(contract["seed_csv"]),
            Path(contract["reference"]),
            contract["prepared"],
        )
        limits = Limits(**contract["limits"])
        if (selector, seed) != (contract.get("selector", "llm"), contract.get("seed")):
            raise ValueError("Resume selector or seed differs")
        if not contract.get("mp_blind") or not contract.get("no_gap_model"):
            raise ValueError("Resume requires a reference-free search checkpoint")
        external_seeds = contract.get("external_seeds", False)
    else:
        source, reference = Path(source).resolve(), Path(reference).resolve()
        limits = SMOKE if smoke else Limits()
        if token_limit is not None:
            if smoke or not RESERVE <= token_limit <= limits.tokens:
                raise ValueError("Invalid token limit")
            limits = replace(limits, tokens=token_limit)
        if target_exports is not None:
            if target_exports < 1 or (smoke and target_exports != SMOKE.target_exports):
                raise ValueError("Target must be positive (exactly 2 for --smoke-test)")
            limits = replace(limits, target_exports=target_exports)
    hashes = manifest_inputs(source)
    current_flags = sorted(edit_policy.active_flags())
    fast_flags = sorted(selection.flags())
    if fast_flags and not set(("p1", "p2", "p3", "p4")) <= set(current_flags):
        raise ValueError("Fast policies require all four search modules")
    if resume and (
        contract.get("fast_flags", []) != fast_flags
        or contract.get("version") != "turbo_v3"
        or any(contract["hashes"].get(k) != v for k, v in hashes.items())
        or contract.get("oral_a_flags", []) != current_flags
    ):
        raise ValueError("Resume protocol or resources differ")
    seeds = (
        load_external_seeds(source)
        if external_seeds
        else checked_intake(Path(intake), source)
    )
    if seed is not None:
        seeds = list(seeds)
        random.Random(seed).shuffle(seeds)
    formulas = MPFormulas(gates.hull)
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
                selector=selector,
                seed=seed,
                external_seeds=external_seeds,
                oral_a_flags=current_flags,
                fast_flags=fast_flags,
                no_gap_model=True,
                mp_blind=True,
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
                if contract["hashes"].get("reference") != digest(reference):
                    raise ValueError("Terminal reference changed")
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
                state["mp_blind"] = True
                state_io.commit(run, state)
            if resume:
                state_io.append(
                    run / "resume_events.jsonl",
                    dict(time=state_io.now(), last_committed_batch=state["batch"]),
                )
            if key and not smoke:
                # A pending batch recovers its own posts in Budget.
                config["ballot_posts"] = [
                    post
                    for i in range(1, state["batch"] + 1)
                    for folder in (run / f"batch_{i:04d}").glob("decision_*")
                    for post in records(folder)
                ]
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
                    run,
                    None,
                    read(auxiliary("policy.json")),
                    workers=7 if "speed" in fast_flags and not smoke else 4,
                    no_gap_model=True,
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
            # The novelty reference first becomes visible at settlement.
            ref_digest = digest(reference)
            if reference == CSV.resolve():
                expected = read(RUNTIME / "resources/manifest.json")["files_sha256"]
                if ref_digest != expected[CSV.name]:
                    raise ValueError("Official novelty reference digest mismatch")
            if contract["hashes"].setdefault("reference", ref_digest) != ref_digest:
                raise ValueError("Terminal reference changed")
            save(run / "contract.json", contract)
            out = verify_terminal(run, state, limits, reference, started, reason)
            if "ballot_posts" in config:
                posts = config["ballot_posts"]
                valid = sum(p["status"] == "valid" for p in posts)
                out["usage"] = request_metrics(posts, valid)
                save(run / "api_usage.json", out["usage"])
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
