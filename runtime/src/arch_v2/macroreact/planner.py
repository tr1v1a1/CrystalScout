"""Compile an opening and revise search choices only after a hard event."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
import time

from .. import campaign_state as state_io
from ..ballots import reasoning_effort
from ..compiler_agent.protocol import (
    MANUAL,
    RESERVE,
    body_size,
    compact,
    nullable,
    obj,
    tool,
)
from ..compiler_agent.sandbox import Rejected
from ..compiler_agent.transport import CompilerBudget, decode, https_transport
from .decision_protocol import INSTRUCTIONS, PRESETS, enum, number, validate_call
from .frontier import Route
from .goals import FinalGoal, final_schema, geometry_fields, validate_filters
from .library import TI
from .portfolio import Portfolio, supply_summary
from .recipe import MODES, ORDERED, ROLES, compile_recipe


# ===========================================================
#                 Configuration and Constants
# ===========================================================
CALL_LIMIT = 12


# ===========================================================
#                   Planner Tool Definitions
# ===========================================================
def tools(*, opening=False, enhanced=False, blind=False):
    """Compatibility keywords never alter the online wire protocol."""
    text = {"type": "string"}
    array = {"type": "array", "items": text, "maxItems": 32}
    spec = obj(
        predicate=text,
        role=enum(ROLES),
        channel=enum(("any", TI, "TSM")),
        gap={"type": "number", "minimum": 0, "maximum": 0},
        avoid=array, avoid_phases=array, avoid_swaps=array, avoid_formulas=array,
    )
    mode = enum(MODES)
    flag = nullable({"type": "boolean"})
    return [
        tool("search_library", filters=obj(**geometry_fields(), dual_ti=flag, unknown_only=flag)),
        tool("probe_route", pool_id=text, operator_mode=mode, recipe=spec, sample_limit=number(64)),
        tool("compile_recipe", search_spec=spec, final_goal=nullable(final_schema()), operator_mode=mode),
        tool("inspect_frontier", sort=enum(("crowded", "room")), limit=number(6)),
        tool("configure_strategy", preset=enum(PRESETS), reason={"type":"string","maxLength":240}),
        tool(
            "run_route", pool_id=text, operator_mode=mode, recipe_id=text,
            wave_budget={"type":"integer"}, reason={"type":"string","maxLength":240},
            local_share=nullable({"type":"number","minimum":0,"maximum":1}),
            expansion=nullable(enum(ORDERED)),
        ),
    ]


# ===========================================================
#          Planner Instructions and Tool Definitions
# ===========================================================
def prefix(*, opening=False, enhanced=False, blind=False):
    """生成所有波次共用的开发者说明和六个工具定义。"""
    return {
        "input":[{"role":"developer","content":INSTRUCTIONS + MANUAL}],
        "tools": tools(),
        "store":False,
        "parallel_tool_calls":False,
        "prompt_cache_key":"macro-portfolio-v1",
    }


def bounded_reply(reply, cap=2000):
    """Limit the bytes sent back to the planner without clipping JSON objects."""
    reply = reply.copy()
    for key in (
        "sizes",
        "negative",
        "positive",
        "samples",
        "rows",
        "results",
        "examples",
    ):
        if len(compact(reply).encode()) <= cap:
            break
        values = reply.get(key)
        if isinstance(values, list):
            values = reply[key] = list(values)
            while values and len(compact(reply).encode()) > cap:
                values.pop()
                reply["truncated"] = True
        elif key in reply:
            del reply[key]
            reply["truncated"] = True
    if len(compact(reply).encode()) > cap:
        return dict(rejected="Response oversized. Narrow the query.")
    return reply


def wire_result(reply):
    """Keep the existing example budget. Share repeated column names losslessly."""
    data = reply.copy()
    if len(compact(reply).encode()) > 1200:
        for key in ("positive", "negative", "sizes"):
            data.pop(key, None)
    for key in ("positive", "negative", "samples", "rows", "results"):
        rows = data.get(key)
        if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[0], dict):
            continue
        fields = list(rows[0])
        if all(isinstance(row, dict) and list(row) == fields for row in rows):
            table = {"columns": fields, "rows": [list(row.values()) for row in rows]}
            if len(compact(table)) < len(compact(rows)):
                data[key] = table
    return compact(data)


def fit_history(body, history, current, measured=None):
    """Pin the first notice and latest wave evidence. Only evict complete turns
    in the middle on overflow. Never reinsert an evicted turn on a later call.
    """
    developer = body["input"]
    dropped = 0
    while True:
        body["input"] = (
            developer + [item for block in history for item in block] + [current]
        )
        if body_size(body, measured) <= RESERVE:
            return dropped
        # Keep the latest tool response and the current wave notice together.
        latest = max(i for i, block in enumerate(history) if len(block) == 1)
        if latest > 1:
            history.pop(latest - 1)
        elif len(history) > latest + 2:
            history.pop(-2)
        elif len(history[-1]) == 3:
            # A long predicate can fill the window. Preserve its result as data.
            _, call, result = history[-1]
            history[-1] = [
                {
                    "role": "user",
                    "content": compact(
                        {"last_tool": call["name"], "result": result["output"]}
                    ),
                }
            ]
        else:
            raise ValueError("Tool request too large. Shorten the goal or predicate.")
        dropped += 1


def parallel_names(output, offered):
    """Only retain registered names. Never replay an unsolicited batch or its arguments."""
    if not isinstance(output, list) or not 2 <= len(output) <= len(offered):
        return []
    names = [tool["name"] for tool in offered]
    if not all(
        isinstance(item, dict)
        and item.get("type") == "function_call"
        and item.get("name") in names
        for item in output
    ):
        return []
    return [item["name"] for item in output]


def needs_decision(wave, prior):
    """判断是否因开局、硬事件或复审而需要重新决策。"""
    return wave == 0 or bool(
        prior and (prior["hard_events"] or prior.get("panel_review"))
    )


# ===========================================================
#                           Planner
# ===========================================================
class Planner:
    """在固定工具集和调用预算内选择搜索路线。"""
    def __init__(
        self,
        folder,
        lib,
        excluded,
        task,
        *,
        live,
        call_limit=CALL_LIMIT,
        decisions=None,
        blind=False,
    ):
        """Initialize Planner state and dependencies."""
        if live is not True:
            raise ValueError("Online compilation requires explicit --live")
        if type(call_limit) is not int or not 0 < call_limit <= CALL_LIMIT:
            raise ValueError("Invalid compiler budget")
        self.lib, self.excluded = lib, excluded
        self.call_limit = call_limit
        self.task = task
        self.model = os.environ.get("MODEL", "").strip()
        if not self.model:
            raise ValueError("Missing service configuration")
        self.effort = reasoning_effort(os.environ.get("REASONING_EFFORT"))
        self.transport = https_transport(live=live)
        self.budget = CompilerBudget(
            folder,
            self.call_limit,
            private_model=self.model,
        )
        for name in ("API_KEY", "API_BASE_URL", "MODEL", "REASONING_EFFORT"):
            os.environ.pop(name, None)
        self.transcript = folder / "decisions.jsonl"

        self.final_goal = None
        self.decisions, self.blind = decisions, blind
        self.enhanced = decisions is not None
        self.base = prefix(opening=True, enhanced=self.enhanced, blind=blind)
        self.history = []
        self.accepted = 0
        self.omit_cache_key = False
        self.blocked = False
        self.failures = 0

    def usage(self):
        """汇总请求次数、令牌及未能确认的用量。"""
        return self.budget.usage(self.accepted)

    def settled_wave(self, report):
        """Complete run_route with real dispatch data before the next request."""
        if not self.history or len(self.history[-1]) != 3:
            return
        _, call, result = self.history[-1]
        if call["name"] == "run_route" and result["output"] == compact({"accepted": True}):
            feedback = {"accepted": True, "portfolio": report["portfolio"]}
            result["output"] = compact(feedback)
            state_io.append(self.transcript.with_name("route_feedback.jsonl"),
                            {"call_id":call["call_id"],"result":feedback})

    def choose(self, wave, route, choice, previous, history):
        """根据当前输入和已有反馈确定下一次选择。"""
        if not needs_decision(wave, previous):
            return dict(choice, reason="continue healthy route")
        turns = 6 if self.enhanced else 4
        limit = min(turns, self.call_limit) if not wave else self.call_limit
        opening = not wave
        searched = False
        initial = choice.copy()
        pid = choice["pool_id"]
        inspected = False
        notice = dict(
            initial_pool=pid,
            mode=choice["mode"],
            recipe=choice["recipe_id"],
            wave=wave + 1,
        )
        if opening:
            notice = dict(
                wave=1,
                decision="Choose your own search filters and edit strategy. Search, optionally probe, compile and run. Reuse valid ids.",
            )
            if self.enhanced:
                notice["decision"] = (
                    "Search, compile and run. Probe only if needed. "
                    "Use evidence and configure_strategy if helpful. Up to six calls."
                )
        elif previous:
            notice.update(
                previous=previous["dossier"],
                ledger=previous["ledger"],
                events=previous["hard_events"],
                decision="Address the listed hard events with minimal changes. Preserve viable supply.",
            )
            if previous.get("panel_review"):
                notice.update(
                    review="Review the preceding wave before dispatch.",
                    decision="Review settled evidence. Keep a productive route or revise it, then run the next wave.",
                )
        if self.final_goal is not None:
            notice["final_goal"] = self.final_goal.record()
        # With a cached opening, the first live notice may be a later wave.
        if not self.history:
            notice = dict(goal=self.task, **notice)
        self.history.append([dict(role="user", content=compact(notice))])
        correction_turn = None
        for turn in range(turns):
            n = self.usage()["calls"]
            if self.blocked or n >= limit or time.time() >= route.deadline:
                break
            hint = {}
            if turn == correction_turn:
                hint["correction"] = "Multiple calls rejected. Nothing ran. Send exactly ONE tool call."
            current = compact(
                dict(
                    **hint,
                    pool=None if opening and not searched else pid,
                    recipe=None if opening and not inspected else choice["recipe_id"],
                    mode=None if opening and not inspected else choice["mode"],
                    remaining=limit - n,
                    required=(
                        "search_library"
                        if opening and not searched
                        else (
                            (
                                "probe_route or compile_recipe"
                                if self.enhanced and n < limit - 2
                                else "compile_recipe"
                            )
                            if not wave and not inspected
                            else (
                                "run_route" if inspected or n == limit - 1 else "select"
                            )
                        )
                    ),
                )
            )
            body = dict(
                self.base,
                model=self.model,
                max_output_tokens=1800,
                tool_choice="required",
            )
            if self.omit_cache_key:
                body.pop("prompt_cache_key", None)
            if self.effort:
                body["reasoning"] = {"effort": self.effort}
            dropped = fit_history(
                body,
                self.history,
                {"role": "user", "content": current},
                self.budget.measured,
            )
            tick = time.monotonic()
            rec = self.budget.post(wave, wave, turn, 0, body, self.transport)
            if (
                rec.get("http_status") in (400, 422)
                and rec.get("error_field") == "prompt_cache_key"
                and "prompt_cache_key" in body
            ):
                self.omit_cache_key = True
                retry = dict(body)
                retry.pop("prompt_cache_key")
                if self.usage()["calls"] < limit and time.time() < route.deadline:
                    rec = self.budget.post(wave, wave, turn, 1, retry, self.transport)
            spent = time.monotonic() - tick
            event = {
                "wave": wave + 1,
                "turn": turn,
                "status": rec["status"],
                "seconds": spent,
                "history_compactions": dropped,
            }
            if rec["status"] != "completed":
                self.blocked = True
                state_io.append(self.transcript, event)
                break
            try:
                call, args = decode(rec["output"])
                compact(args)  # reject non-finite JSON before writing a receipt
                name = call["name"]
            except (ValueError, TypeError, KeyError, RecursionError):
                skipped = parallel_names(rec.get("output"), body["tools"]) if self.enhanced else []
                if skipped:
                    event["skipped_tools"] = skipped
                state_io.append(self.transcript, dict(event, error="decode"))
                # One correction per decision, charged to the existing turn and request caps.
                if skipped and correction_turn is None and turn + 1 < turns and n + 1 < limit:
                    correction_turn = turn + 1
                    continue
                break
            event.update(tool=name, arguments=args)
            done = False
            event.update(schema_ok=False, sandbox_ok=None)
            try:
                if not isinstance(args, dict):
                    raise ValueError("Expected a tool argument object")
                if name == "run_route":
                    args.setdefault("local_share", None)
                    args.setdefault("expansion", None)
                if name == "compile_recipe":
                    if self.final_goal is None and args.get("final_goal") is None:
                        raise ValueError("First compile requires final_goal")
                    args.setdefault("final_goal", None)
                    for field in ("avoid_swaps", "avoid_formulas"):
                        if isinstance(args.get("search_spec"), dict):
                            args["search_spec"].setdefault(field, [])
                validate_call(self.base["tools"], name, args)
                event["schema_ok"] = True
                if name == "search_library":
                    f = validate_filters(args["filters"], search=True)
                    report = self.lib.search_library(f)
                    if not report["roots"]:
                        raise ValueError("Empty pool")
                    pid = report["pool_id"]
                    if isinstance(route, Route):
                        report["upper"] = self.lib.upper(
                            self.lib.pools[pid], route.required
                        )
                    searched = True
                    choice = dict(choice, filters=f)
                    inspected = False
                    reply = report
                elif name == "compile_recipe":
                    if opening and not searched:
                        raise ValueError("Select a pool with search_library first.")
                    inspected = False
                    mode = args["operator_mode"]
                    proposed = None
                    if (
                        self.final_goal is not None
                        and args["final_goal"] is not None
                        and FinalGoal.from_tool(args["final_goal"]) != self.final_goal
                    ):
                        raise ValueError("Terminal goal is frozen. Revise search_spec only.")
                    if self.final_goal is None:
                        if wave:
                            raise ValueError("Missing frozen terminal goal")
                        proposed = FinalGoal.from_tool(args.get("final_goal"))
                        proposed.check_example(self.lib.cell(self.lib.pools[pid][0]))
                        route.required = set(proposed.elements)
                    recipe, reply = compile_recipe(
                        args["search_spec"],
                        self.lib,
                        self.lib.pools[pid],
                        mode,
                        self.excluded,
                        route.charge,
                        route=route,
                        protect=(
                            self.lib.pools[initial["pool_id"]]
                            if previous and "supply" in previous["hard_events"]
                            else ()
                        ),
                    )
                    event["sandbox_ok"] = True
                    if mode in ORDERED and not reply.get("hits"):
                        reply["hint"] = (
                            "Use an unexpanded parent with <=16 sites or switch to local."
                        )
                    if recipe is None:
                        if self.final_goal is None:
                            route.required = set()
                        self.failures += 1
                    else:
                        if proposed is not None:
                            self.final_goal = proposed
                        self.failures = 0
                        inspected = True
                        choice = dict(
                            choice,
                            pool_id=pid,
                            mode=mode,
                            spec=vars(recipe),
                            recipe_id=recipe.id,
                        )
                elif name == "run_route":
                    if (
                        (not wave or searched)
                        and not inspected
                        or args["pool_id"] != pid
                        or choice["pool_id"] != pid
                        or args["recipe_id"] != choice["recipe_id"]
                        or args["operator_mode"] != choice["mode"]
                        or args["wave_budget"] != 40
                    ):
                        raise ValueError(
                            "Compile first and use the exact returned ids and 40 seats"
                        )
                    ident = [pid, choice["mode"], choice["recipe_id"]]
                    if (
                        history
                        and ident == history[-1]["route"]
                        and "switch_required" in previous["flags"]
                        or history
                        and ident != history[-1]["route"]
                        and any(w["route"] == ident for w in history)
                    ):
                        raise ValueError("Already tried. Change the route.")
                    Portfolio(choice["mode"], args["local_share"], args["expansion"], 40)
                    reply = {"accepted": True}
                    choice = dict(choice, reason=args["reason"][:240],
                                  local_share=args["local_share"], expansion=args["expansion"])
                    done = True
                elif self.decisions:
                    reply = self.decisions.invoke(name, args, pid)
                    if name == "probe_route":
                        event["sandbox_ok"] = True
                else:
                    raise ValueError("Unknown tool")
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                OverflowError,
                AttributeError,
            ) as exc:
                if isinstance(exc, Rejected) or isinstance(exc.__cause__, Rejected):
                    event["sandbox_ok"] = False
                if name == "compile_recipe":
                    if self.final_goal is None:
                        route.required = set()
                    self.failures += 1
                reply = dict(rejected=str(exc)[:110])
            if self.decisions and "rejected" not in reply and name in (
                "search_library", "probe_route", "inspect_frontier"
            ):
                scope = args["pool_id"] if name == "probe_route" else pid
                reply["supply"] = supply_summary(self.decisions, scope)
            reply = bounded_reply(reply)
            state_io.append(self.transcript, dict(event, result=reply))
            self.accepted += int("rejected" not in reply)
            wire = wire_result(reply)
            # Retain the exact user request that produced the call, not just its result.
            # Drop only whole old exchanges if the next request exceeds the reservation.
            self.history.append(
                [
                    body["input"][-1],
                    call,
                    dict(
                        type="function_call_output",
                        call_id=call["call_id"],
                        output=wire,
                    ),
                ]
            )
            if done:
                return choice
            if (
                opening
                and name == "compile_recipe"
                and reply.get("status") == "empty"
                and (n + 1 >= limit or "plan_upper" not in reply)
            ):
                return None
            if self.failures >= 2:
                self.failures = 0
                return (
                    None
                    if opening
                    else dict(initial, reason="failed rescue compilation")
                )
        if inspected:
            return dict(choice, reason="budget reached after validated compile")
        if opening:
            return None
        return dict(initial, reason="no authorized revision, keep validated plan")
