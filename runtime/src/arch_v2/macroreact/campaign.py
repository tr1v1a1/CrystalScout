"""Full-library search with optional goal compilation. Prepare the geometry cache separately before dispatch."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from .. import ballots
from .. import campaign_state as state_io
from ..assets import BENCH, CSV, auxiliary, read, save
from ..compiler_agent.protocol import RESERVE
from ..generation_loop import Limits
from ..lazy_matcher import LazyMenuAndBucketMatcher
from ..physics.edit_geometry import MAX_VOLUME
from ..stage_a.batch_control import run_batch
from ..stage_a.batch_gates import BatchGates
from ..stage_a.framework_plan import Reservations
from ..worker_pool import PersistentPhysicsPool, worker_limit
from . import paths
from .cli import parse_args, recipe_dir
from .decision_tools import DecisionTools
from .diagnostics import bound_ledger, finish_and_audit, wave_summary
from .frontier import Route
from .goals import FinalGoal
from .library import Library
from .mp_search import MPFormulas
from .planner import CALL_LIMIT, Planner, needs_decision
from .recipe import Recipe, RecipeCache
from .tool_usage import write_usage


# ===========================================================
#                 Configuration and Constants
# ===========================================================
FAST = "compact,pair,speed,quota,priority"
ABLATIONS = (
    "full",
    "single_only",
    "no_topo_gate",
    "single_no_topo_gate",
    "random_rank",
    "legacy_physics",
)
NO_USAGE = dict(
    calls=0,
    tokens=0,
    input_tokens=0,
    output_tokens=0,
    cached_input_tokens=0,
    token_upper=0,
    unknown_usage=0,
)


# ===========================================================
#                           Profile
# ===========================================================
@dataclass(frozen=True)
class Profile:
    """描述一个搜索档位的目标和资源预算。"""
    exports: int
    waves: int
    edits: int
    static: int
    generation_s: int = 750
    wall_s: int = 900
    rotate: int = 120
    raw_limit: int | None = None

    def limits(self):
        """把搜索档位转换为本轮运行的预算限制。"""
        formal = 40 * self.waves
        return Limits(
            target_exports=self.exports,
            formal_limit=formal,
            raw_limit=self.raw_limit or formal,
            generation_seconds=self.generation_s,
            wall_seconds=self.wall_s,
        )


PROFILES = {
    "goal": Profile(160, 4, 24000, 6000, raw_limit=200),
    "panel": Profile(80, 2, 12000, 3000, generation_s=1200, wall_s=1800),
    "small": Profile(150, 5, 24000, 6000),
    "1000": Profile(
        1000, 50, 240000, 60000, generation_s=5400, wall_s=7200, rotate=2001
    ),
}


def revision_id():
    """读取当前运行所用的代码版本。"""
    if os.environ.get("_SEARCH_REVISION"):
        return os.environ["_SEARCH_REVISION"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=BENCH,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Run from a Git checkout with a committed revision") from exc


def cache_error(cache):
    """指明配方缓存不可用的原因。"""
    return ValueError(
        f"Recipe cache {cache.status} ({cache.path}). No online request made. "
        "Check --inspect or explicitly enable --live to compile this goal."
    )


def open_library(*, prepare=False, ranked=False, legacy=False):
    """按搜索模式打开母体库并建立必要的索引。"""
    paths.require_bundle()
    os.environ.update(TOPOMAT_ORAL_A="off" if legacy else "all", DEVICE="cpu")
    lib = Library(require_index=not prepare)
    _ = lib.index
    if ranked:
        from .ranking import load

        lib.ranking_info = load(lib)
        if lib.ranking_info["missing"]:
            raise ValueError(
                "Missing or stale ranking. Run bash generate.sh --prepare --ranked."
            )
    return lib


# ===========================================================
#                       Route Execution
# ===========================================================
def run_route(
    run,
    s,
    seeds,
    cache,
    excluded,
    seen,
    pool,
    limits,
    config,
    gates,
    route,
    history,
    goal,
    budget,
):
    """在当前预算内执行一条编译完成的搜索路线。"""
    first = len(s["records"])
    start = time.monotonic()
    initial = s["formal"]
    ceiling = min(initial + 40, limits.formal_limit)
    clipped = replace(limits, formal_limit=ceiling)
    route.start_wave(ceiling - initial)
    reason = "wave_limit"
    while s["formal"] < ceiling and len(s["healthy"]) < limits.target_exports:
        if route.exhausted(cache):
            reason = "screen_or_edit_cap"
            break
        count = s["formal"]
        issued = run_batch(
            run,
            s,
            seeds,
            [],
            cache,
            excluded,
            seen,
            pool,
            clipped,
            None,
            config,
            gates,
            ballots.catalog_ballot,
            route=route,
        )
        route.stats.update(gates.stats)
        if not issued:
            folder = run / f"batch_{s['batch']+1:04d}"
            folder.rename(run / f"batch_empty_{len(history)+1:02d}")
            reason = "no_dispatchable_page"
            if route.book:
                if route.exhausted(cache):
                    reason = "screen_or_edit_cap"
                elif route.book.cut:
                    reason = "scan_cap"
                elif not route.queue and not route.pending and not route.waiting:
                    reason = "route_exhausted"
            break
        if s["formal"] == count:
            reason = "no_progress"
            break
    rows = [r for path in s["records"][first:] for r in read(path)]
    if not len(rows) == s["formal"] - initial <= 40:
        raise ValueError("Unbound wave")

    left = [
        max(0, limits.formal_limit - s["formal"]),
        max(0, budget.edits - route.used - sum(w["dossier"]["raw"] for w in history)),
        budget.static - len(cache),
        max(0, int(route.deadline - time.time())),
    ]
    if route.book:
        route.stats["dispatched"] = len(rows)
        route.final_counts = route.reach()
    report = wave_summary(
        route, rows, s, history, goal, left, stop=reason, seats=ceiling - initial
    )

    if route.portfolio:
        labels = {r["candidate_id"]: r for r in s["target_rows"]}
        report["portfolio"] = route.portfolio.report(rows, labels)
    report.update(stop=reason, seconds=time.monotonic() - start)
    return report


# ===========================================================
#                      Campaign Execution
# ===========================================================
def run_campaign(
    run,
    profile="small",
    *,
    task=None,
    live=False,
    refresh=False,
    use_ranking=False,
    fold=None,
    ablation=None,
    probe=False,
    mp_blind=False,
    decision_tools=False,
    panel_pilot=False,
    r4_exports=None,
    guard=None,
):
    """调度连续波次并在停止后冻结候选进行终检。"""
    started = time.time()
    fixed = r4_exports is not None
    if fixed:
        if (type(r4_exports) is not int or not 1 <= r4_exports <= 1000
                or task is not None or profile != "small" or use_ranking or refresh
                or fold is not None or probe or ablation is not None):
            raise ValueError("R4 requires a standalone blind panel run")
        task = "Fixed balanced local and ordered_2x_shortest, any final goal"
        panel_pilot = True
        if live != (guard is not None):
            raise ValueError("Live R4 requires an explicit bounded guard")
    elif guard is not None:
        raise ValueError("Slate guard requires R4")
    if not (use_ranking or fold is not None or ablation is not None):
        mp_blind = True
        decision_tools = task is not None or decision_tools
    if decision_tools or panel_pilot:
        if task is None:
            raise ValueError("A goal is required for decision tools or pilot runs")
        mp_blind = True
    if mp_blind and (use_ranking or fold is not None or ablation is not None):
        raise ValueError(
            "Blind search cannot mix historical ranking, folds or ablation arms"
        )
    if (probe or ablation is not None) and (
        ablation not in ABLATIONS
        or profile != "1000"
        or task is not None
        or fold is not None
    ):
        raise ValueError("Ablations require a registered offline full-library arm")
    if profile not in ("small", "1000"):
        raise ValueError("Invalid default profile")
    if task is None and (live or refresh or use_ranking):
        raise ValueError("Default profiles are offline only")
    if task is not None:
        if not isinstance(task, str) or not task.strip() or profile != "small":
            raise ValueError("Choose a nonempty --goal without a profile")
        if refresh and not live:
            raise ValueError("Refreshing requires explicit --live")
        profile = "panel" if panel_pilot else "goal"
    if fold is not None and (profile != "1000" or live or use_ranking):
        raise ValueError("Isolated folds require the offline 1000 profile")
    revision = revision_id()
    recipe_cache = record = None
    if task is not None:
        recipe_cache = RecipeCache(
            paths.CACHE_DIR / recipe_dir(mp_blind, decision_tools, panel_pilot),
            task,
            revision,
            ranked=use_ranking,
        )
        if fixed:
            recipe_cache.status = "fixed R4"
        elif refresh:
            recipe_cache.status = "explicit refresh"
        else:
            record = recipe_cache.inspect()
        if not fixed and not record and not live:
            raise cache_error(recipe_cache)
    calls = (8 if panel_pilot else CALL_LIMIT) if live else 0
    budget = PROFILES[profile]
    if fixed:
        calls = guard.call_limit if guard else 0
        # Keep the original 50 waves, per-wave search budgets and worker lifetime.
        budget = replace(PROFILES["1000"], exports=r4_exports, generation_s=14400,
                         wall_s=18000, raw_limit=3200)
    limits = budget.limits()
    seed = 7 if fold is None else fold["seed"]
    random.seed(seed)
    np.random.seed(seed)
    os.environ["TOPOMAT_FAST"] = FAST
    if mp_blind:
        os.environ.update(TOPOMAT_ORAL_A="all", DEVICE="cpu")
        lib = Library.from_geometry(panel=panel_pilot)
    else:
        lib = (
            open_library(legacy=True)
            if ablation == "legacy_physics"
            else open_library(ranked=use_ranking)
        )
    if fold is not None:
        lib.restrict_to_fold(fold["root_ids"], random.Random(seed))
        if (
            len(lib.editable()) != fold["roots"]
            or len({lib.clusters[k] for k in lib.editable()}) != fold["clusters"]
        ):
            raise ValueError("Frozen fold coverage changed")
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    contract = dict(
        started=started,
        revision=revision,
        profile=profile,
        arm="goal" if task is not None else "default",
        workers=worker_limit(7),
        seed=seed,
        reference=str(CSV),
        limits=asdict(limits),
        edit_limit=budget.edits,
        static_limit=budget.static,
        wave_limit=budget.waves,
        wave_formal=40,
        live=live,
        requests=calls,
        online_budget=dict(calls=calls, token_upper=calls * RESERVE),
        final_goal=None,
        index=lib.index_info,
        max_volume=MAX_VOLUME,
        rotate=budget.rotate,
        no_gap_model=True,
        mp_search=True,
    )
    if mp_blind:
        contract.update(
            mp_blind=True,
            decision_tools=decision_tools,
            panel_pilot=panel_pilot,
            search_feedback="MP proxies only. Novelty scored after search.",
            no_gap_model=True,
        )
    if fixed:
        contract.update(r4=True, arm="r4_slate_guard" if guard else "r4",
                        repeat_after_partial_page=True)
        rule = Recipe()
        pool = lib.search_library({})
        if (pool["roots"], pool["labelled"], pool["frameworks"]) != (399, 0, 281):
            raise ValueError("R4 geometry panel changed")
        record = (
            FinalGoal("any", rule.predicate),
            dict(pool_id=pool["pool_id"], filters={}, mode="local", recipe_id=rule.id,
                 spec=json.loads(json.dumps(vars(rule))), local_share=0.5,
                 expansion="ordered_2x_shortest"),
        )
    if ablation is not None:
        contract.update(
            ablation=ablation, probe=probe, physics=os.environ["TOPOMAT_ORAL_A"]
        )
    if fold is not None:
        contract.update(fold=fold, shuffle_strata=True, use_ranking=False)
    if recipe_cache:
        contract.update(
            user_goal=task, recipe_cache=recipe_cache.status, use_ranking=use_ranking
        )
    if use_ranking:
        contract["ranking"] = lib.ranking_info
    save(run / "contract.json", contract)

    def expire(*_):
        """在运行时间耗尽时中止当前操作。"""
        raise TimeoutError("Wall limit reached, settlement may be incomplete")

    handler = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(
            signal.ITIMER_REAL, max(0.01, started + limits.wall_seconds - time.time())
        )
        args = (run, lib, budget, limits, contract, recipe_cache, record)
        if guard is not None:
            return cruise(*args, guard=guard)
        return cruise(*args)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)


# ===========================================================
#                         Search Loop
# ===========================================================
def cruise(run, lib, budget, limits, contract, recipe_cache, record, *, guard=None):
    """沿用当前可行路线推进搜索。"""
    fixed = contract.get("r4", False)
    started = contract["started"]
    directed = recipe_cache is not None
    blind = contract.get("mp_blind", False)
    gates = BatchGates()
    excluded = MPFormulas(gates.hull)
    decisions = DecisionTools() if directed else None
    goal = planner = choice = None
    if contract["live"] and not fixed:
        folder = run / "decisions"
        folder.mkdir()
        planner = Planner(
            folder,
            lib,
            excluded,
            contract["user_goal"],
            live=contract["live"],
            call_limit=contract["requests"],
            decisions=decisions,
            blind=blind,
        )
    config = dict(
        api_provider_mode="catalog_control",
        default_model="catalog_order",
        default_reasoning_effort="medium",
        max_output_tokens=ballots.OUTPUT,
        request_token_reserve=ballots.RESERVE,
        catalog_response_policy="compact_ids",
    )
    ids = lib.editable()
    seeds = lib.seeds(ids)
    if directed:
        summary = lib.search_library({})
        choice = dict(pool_id=summary["pool_id"], mode="local", recipe_id=None)
    else:
        summary = lib.summary()
        if "fold" in contract:
            summary.update(lib.search_library({}))
    save(run / "initial_pool.json", summary)
    save(run / "seeds.json", seeds)
    s = state_io.initial_state(run, seeds)
    s["mp_blind"] = True
    s["ranked_parents"] = bool(contract.get("use_ranking"))
    if directed:
        write_usage(run, decisions, s)
    state_io.commit(run, s)
    seen = LazyMenuAndBucketMatcher()
    for root in seeds:
        seen.add(root["id"], Structure.from_dict(root["structure"]), sg=root["sg"])
    cache = {}
    waves = []
    previous = None
    arm = contract.get("ablation")
    rng = random.Random(contract["seed"]) if arm == "random_rank" else None
    used = 0
    prep = time.time() - started
    stop = started + limits.generation_seconds
    reason = "wave_limit"
    with ExitStack() as stack:
        pool = None
        # Short diagnostics stop at a wave boundary without changing dispatch pacing.
        for wave in range(1, (1 if contract.get("probe") else budget.waves) + 1):
            if time.time() >= stop:
                reason = "generation_limit"
                break
            route = Route(
                lib,
                stop,
                budget.edits // budget.waves if directed else budget.edits - used,
                (
                    budget.static // budget.waves
                    if directed
                    else budget.static - len(cache)
                ),
                cache,
                ablation=arm,
                rng=rng,
            )
            route.excluded = excluded
            route.focused = directed
            if directed:
                # All prior batches have settled. Never carry unrefunded tickets into a decision.
                gates.planning = Reservations((gates.raw, gates.input, gates.final))
            if directed:
                prior = waves[-1] if waves else None
                if prior and planner and contract.get("panel_pilot"):
                    prior = dict(prior, panel_review=True)
                route.context(s, seen, excluded, goal, previous, gates)
                if decisions:
                    decisions.bind(route, wave)
                if (wave == 1 if fixed else needs_decision(wave - 1, prior)):
                    cached = (
                        recipe_cache.load(record, route)
                        if record and wave == 1
                        else None
                    )
                    if cached:
                        goal, choice = record[0], cached
                        if decisions and cached.get("preset", "balanced") != "balanced":
                            decisions.configure_strategy(
                                cached["preset"], "revalidated opening"
                            )
                        if planner:
                            planner.final_goal = goal
                    elif planner:
                        try:
                            choice = planner.choose(
                                wave - 1, route, choice, prior, waves
                            )
                        finally:
                            write_usage(run, decisions, s)
                    elif wave == 1:
                        raise cache_error(recipe_cache)
                    if choice is None:
                        reason = "opening_failed" if wave == 1 else "finish"
                        used += route.used
                        break
                    if wave == 1:
                        if not cached:
                            goal = planner.final_goal
                            if not isinstance(goal, FinalGoal):
                                raise ValueError(
                                    "Missing frozen goal. No dispatch authorized"
                                )
                            recipe_cache.store(
                                choice["filters"],
                                choice["mode"],
                                Recipe(**choice["spec"]),
                                goal,
                                choice["pool_id"],
                                preset=decisions.preset if decisions else "balanced",
                                local_share=choice.get("local_share"),
                                expansion=choice.get("expansion"),
                            )
                        contract.update(
                            final_goal=goal.record(),
                            opening=choice,
                            recipe_cache=recipe_cache.status,
                        )
                        save(run / "contract.json", contract)
                else:
                    choice = dict(choice, reason="continue healthy route")
                if goal is None or goal.record() != contract["final_goal"]:
                    raise ValueError("Frozen goal changed")
                rule = Recipe(**choice["spec"])
                if rule.id != choice["recipe_id"]:
                    raise ValueError("Recipe identity changed")
                route.bind_goal(choice, rule, previous)
                if previous and (
                    (
                        route.identity == previous.identity
                        and "switch_required" in prior["flags"]
                    )
                    or (
                        route.identity != previous.identity
                        and any(w["route"] == route.identity for w in waves)
                    )
                ):
                    used += route.used
                    reason = "blocked_repetition"
                    break
            else:
                route.bind(ids, s, waves, previous)
            if pool is None:
                pool = stack.enter_context(
                    PersistentPhysicsPool(
                        run,
                        None,
                        read(auxiliary("policy.json")),
                        workers=contract["workers"],
                        rotate=budget.rotate,
                    )
                )
            if guard is not None:
                route.slate_guard = guard
                guard.start_wave(wave)
            report = run_route(
                run,
                s,
                seeds,
                cache,
                excluded,
                seen,
                pool,
                limits,
                config,
                gates,
                route,
                waves,
                goal,
                budget,
            )
            if planner and "portfolio" in report:
                planner.settled_wave(report)
            used += route.used
            controller = guard or planner
            usage = controller.usage() if controller else NO_USAGE
            report.update(wave=wave, usage=usage)
            if s["mp_blind"]:
                report.update(
                    search_proxy_only=True,
                    strategy=decisions.preset if decisions else "balanced",
                    feedback_scope="SUN/T/G are MP-only proxies without novelty",
                )
            if directed:
                report["choice"] = choice
                report["ledger"]["calls_left"] = contract["requests"] - usage["calls"]
                bound_ledger(report["ledger"], route.ledger_bytes)
            elif "fold" in contract:
                report["choice"] = dict(pool_id=summary["pool_id"], mode="local")
            save(run / f"wave_{wave:02d}.json", report)
            waves.append(report)
            previous = route
            if len(s["healthy"]) >= limits.target_exports:
                reason = "healthy_target"
                break
            if s["formal"] >= limits.formal_limit:
                reason = "formal_limit"
                break
            if used >= budget.edits or len(cache) >= budget.static:
                reason = "edit_limit" if used >= budget.edits else "static_limit"
                break
            if time.time() >= stop:
                reason = "generation_limit"
                break
            retry_partial = (
                fixed and report["stop"] == "no_dispatchable_page"
                and report["counts"]["F"] > 0 and route.queue
            )
            if not planner and not retry_partial and report["stop"] in (
                "no_progress",
                "no_dispatchable_page",
                "route_exhausted",
                "scan_cap",
            ):
                reason = report["stop"]
                break
    usage = planner.usage() if planner else NO_USAGE
    if guard is not None:
        usage = guard.finish()
    elapsed = time.time() - started
    if (
        any(s[k] for k in ballots.COUNTERS)
        or usage["calls"] > contract["requests"]
        or usage["token_upper"] > contract["online_budget"]["token_upper"]
        or used > budget.edits
        or len(cache) > budget.static
        or s["formal"] > limits.formal_limit
    ):
        raise ValueError("Campaign cap violation")
    save(run / "api_usage.json", usage)
    for name in ballots.COUNTERS:
        s[name] = usage[name]
    result = finish_and_audit(run, s, limits, started, reason, goal, lib.rep7)
    if directed:
        write_usage(run, decisions, s, final=True)
    if blind:
        result.update(
            mp_blind=True,
            no_gap_model=True,
            strategy_history=decisions.history if decisions else [],
        )
    result.update(
        arm=contract["arm"],
        mp_search=True,
        usage=usage,
        edit_checks=used,
        static=len(cache),
        prep_s=prep,
        generation_s=elapsed - prep,
        stages=s.get("timing", {}),
        elapsed_s=time.time() - started,
        revision=contract["revision"],
        index=lib.index_info,
    )
    save(run / "summary.json", result)
    return result


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main(argv=None):
    """解析命令行选项并启动对应任务。"""
    execute(*parse_args(argv))


def execute(parser, args):
    """按给定配置执行任务并返回结果。"""
    try:
        if args.cache_info:
            cache = RecipeCache(
                paths.CACHE_DIR
                / recipe_dir(args.mp_blind, args.decision_tools, args.panel_pilot),
                args.goal,
                revision_id(),
                ranked=args.use_ranking,
            )
            record = cache.inspect()
            result = dict(
                status=cache.status,
                path=str(cache.path),
                final_goal=record[0].record() if record else None,
                opening=record[1] if record else None,
            )
        elif args.prepare_ranking:
            from .ranking import build, load

            lib = open_library(prepare=True)
            result = load(lib)
            if result["missing"]:
                result = build(lib)
        elif args.check_assets or args.prepare_index:
            lib = open_library(prepare=args.prepare_index, ranked=args.use_ranking)
            result = lib.index_info if args.prepare_index else lib.summary()
            if args.use_ranking:
                result["ranking"] = lib.ranking_info
        else:
            dest = args.run_dir or BENCH / "runs" / time.strftime("search_%Y%m%d_%H%M%S")
            guard = None
            if args.r4_panel and args.live:
                from .slate_guard import SlateGuard
                from .slate_session import SlateSession

                guard = SlateGuard(SlateSession.live(dest / "slate_posts"))
            result = run_campaign(
                dest,
                "1000" if args.full_default else args.profile or "small",
                task=args.goal,
                live=args.live,
                refresh=args.refresh_recipe,
                use_ranking=args.use_ranking,
                mp_blind=args.mp_blind,
                decision_tools=args.decision_tools,
                panel_pilot=args.panel_pilot,
                r4_exports=args.r4_panel,
                guard=guard,
            )
        print(json.dumps(result, allow_nan=False))
    except FileExistsError as exc:
        parser.error(f"Path already exists: {exc.filename}. Use a new --run-dir")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
