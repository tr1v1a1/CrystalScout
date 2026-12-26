"""Reconstruct calls from durable receipts, and count yields only after terminal scoring."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
from collections import Counter, defaultdict

from physics.assets import read, save
from tools.compiler.recipe import ORDERED
from tools.decisions import rate
from tools.schemas import tools


# ===========================================================
#                        Contributions
# ===========================================================
def contributions(records, finals):
    """A dispatched candidate may count under both its requested mode and realized axis."""
    exported = {r["id"] for r in finals}
    strict = {r["id"] for r in finals if r["T"]}
    groups = defaultdict(set)
    for r in records:
        cid = r["candidate_id"]
        groups["all"].add(cid)
        mode = r.get("operator_mode")
        if mode:
            groups[mode].add(cid)
        matrix = r["action"].get("matrix")
        if matrix:
            groups["axis_" + "abc"[matrix.index(2)]].add(cid)
            groups["ordered_all"].add(cid)
    if not strict <= exported <= groups["all"]:
        raise ValueError("Unbound terminal contribution")
    counts = {}
    for name in ("all", "local", "ordered_all", *ORDERED, "axis_a", "axis_b", "axis_c", "child_continue"):
        ids = groups[name]
        f, n, t = len(ids), len(ids & exported), len(ids & strict)
        counts[name] = dict(
            F=f,
            N=n,
            T=t,
            F_share=rate(f, len(groups["all"])),
            N_share=rate(n, len(exported)),
            T_share=rate(t, len(strict)),
            N_per_F=rate(n, f),
            T_per_F=rate(t, f),
        )
    return counts


def usage(events, enhanced):
    """汇总请求次数、令牌及未能确认的用量。"""
    offered = {r["name"] for r in tools(enhanced=enhanced)}
    called = [r for r in events if r.get("tool")]
    names = [r["name"] for r in tools(enhanced=True)]
    skipped = Counter(name for row in events for name in row.get("skipped_tools", []))
    by_tool = {}
    for name in names:
        rows = [r for r in called if r["tool"] == name]
        n = len(rows)
        passed = sum("rejected" not in r["result"] for r in rows)
        checks = [r["sandbox_ok"] for r in rows if r.get("sandbox_ok") is not None]
        by_tool[name] = dict(
            offered=name in offered,
            calls=n,
            skipped_in_batches=skipped[name],
            share=n / len(called) if called else None,
            accepted=passed,
            success_rate=rate(passed, n),
            schema_pass_rate=rate(sum(r.get("schema_ok", False) for r in rows), n),
            argument_pass_rate=rate(
                sum("rejected" not in r["result"] or r.get("sandbox_ok") is False for r in rows), n
            ),
            first_arguments_ok=(
                "rejected" not in rows[0]["result"] or rows[0].get("sandbox_ok") is False
            )
            if n
            else None,
            sandbox_checked=len(checks),
            sandbox_pass_rate=rate(sum(checks), len(checks)),
            first_sandbox_ok=checks[0] if checks else None,
        )
    blocked = corrected = misses = 0
    pending = defaultdict(list)
    successful = set()
    for event in called:
        name, result = event["tool"], event["result"]
        wave = event["wave"]
        args = event.get("arguments")
        if name == "probe_route":
            if "rejected" in result or result.get("status") == "empty":
                blocked += 1
                pending[wave].append(
                    (args if isinstance(args, dict) else {}, result.get("recipe_id"))
                )
            elif result.get("status") == "sample_empty":
                misses += 1
        if name == "compile_recipe" and result.get("hits") and result.get("recipe_id"):
            successful.add((wave, args["operator_mode"], result["recipe_id"]))
        if (
            name == "run_route"
            and result.get("accepted")
            and (wave, args["operator_mode"], args["recipe_id"]) in successful
        ):
            corrected += sum(
                (old.get("pool_id"), old.get("operator_mode"), rid)
                != (args["pool_id"], args["operator_mode"], args["recipe_id"])
                for old, rid in pending.pop(wave, [])
            )
    return dict(
        calls=len(called),
        transport_or_decode_failures=len(events) - len(called),
        rejected_batches=sum(bool(row.get("skipped_tools")) for row in events),
        unrecognized=sum(r["tool"] not in names for r in called),
        tools=by_tool,
        probe=dict(
            blocked=blocked,
            sample_misses=misses,
            corrected_before_run=corrected,
            definition="Rejected or exhausted probes followed by a different, positive compile and run in the same wave.",
        ),
    )


def write_usage(run, decisions, state, *, final=False):
    """写入工具调用的用量记录。"""
    transcript = run / "decisions" / "decisions.jsonl"
    events = (
        [json.loads(line) for line in transcript.read_text().splitlines()]
        if transcript.exists()
        else []
    )
    result = usage(events, decisions is not None)
    result.update(
        mp_blind=bool(state.get("mp_blind")),
        strategy_history=decisions.history if decisions else [],
        terminal=None,
    )
    if final and (run / "finals.json").exists():
        records = [r for path in state["records"] for r in read(path)]
        result["terminal"] = contributions(records, read(run / "finals.json"))
    folder = run / "summary"
    folder.mkdir(exist_ok=True)
    save(folder / "tool_usage.json", result)
    return result
