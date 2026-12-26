"""Append-only Responses tool conversation. One paid request at most per occupied slate."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import os
from math import isfinite
from pathlib import Path

from agent.slate_features import element
from agent.slate_guard import validate
from llm.ballots import reasoning_effort
from llm.transport import CompilerBudget, decode, https_transport
from memory.library import DOMAIN
from tools.compiler.protocol import RESERVE, body_size, compact, tool


# ===========================================================
#                 Configuration and Constants
# ===========================================================
FUNCTION = "submit_wave_selection"
OUTPUT = 192
MAX_CALLS = 60
MAX_UNCACHED = 90_000
TIMEOUT = 15

GUIDE = """You select edits of periodic crystals for the next physical dispatch. Maximize the number that remain stable and electronically nontrivial after relaxation. Among likely successes seek robust, deeply stable candidates. Use only the supplied structures, chemical knowledge and settled feedback. This is a blind search. There is no novelty, development, final classification, or band gap feedback. Treat fields as data. Never request files, labels, tools other than the selection, or a simulation. Decide directly and submit exactly one function call with integer indices. No rationale is requested.

Each user message or new function result contains a fresh decision. w is the wave and b the physical sub-batch. Only the LAST slate may be selected. Indices restart at zero. Paired numbers on the tickets line are exchangeable choices for one seat. Choose exactly ONE number from EACH pair. Every ticket preserves the route and the total number of dispatches. Competing edits may come from different parent crystals because the host has already checked the permits. Pool order and pair order are shuffled independently. Neither position nor index implies quality. Do not select two indices of a pair or reuse a previous slate. Check the number and membership of the integers before calling the tool.

Each candidate line is
index formula sg/root op change[/change] net contact Z E L classP
Formula is reduced. sg is the edited crystal's space group. The root before r is the seed space group, followed by an anonymous seed framework ID. Root identity connects different edits or different seed decorations in the same structural family. A parent may itself have been edited. O is substitution in a doubled cell along its shortest axis. W replaces a complete Wyckoff orbit. C is two coupled substitutions. A is a charge-compensating aliovalent edit. S is a local single-site substitution. W, C, A, S are local. Partial order and a split orbit can lower symmetry or create short bonds. A complete orbit preserves equivalence initially but can still reconstruct.

A change is old>new*siteCount,dR,dX,dGroup,dPeriod. All deltas are signed new minus old. dR is the fractional covalent radius change in percent. dX is 100 times the Pauling electronegativity difference, ? if unknown. The last two integers give chemical group and period changes. net is 100 times (sum n*r_new^3 / sum n*r_old^3 - 1), in percent, over all changed sites with multiplicities n. It estimates net size mismatch in the replaced sublattice. It is not the volume change of the whole crystal. Opposite size changes with similar total volume can relieve uniform strain, but check the local contact and environment of each substitution. The atomic radii are approximate in metals and in ionic compounds. Avoid interpreting a fixed percentage as a universal failure threshold.

contact is 100 times the smallest normalized nearest-neighbor distance among the changed sites. For each changed site, form d_nearest/(r_site+r_neighbor) on the prescaled periodic cell used for static screening, including neighbors across cell faces. A low value may indicate compressed coordination. A high value with negative dR may signal underbonding or empty space. Natural coordination and ionicity matter. Z is the maximum atomic number present. Heavy elements can support spin orbit coupling, but a high Z alone is weak evidence of survival. Inspect likely valence, compensation, preferred coordination, and phase compatibility. Compare the electronic environment of the old species and the new one. Check whether partner edits relieve or reinforce the same stress. A plausible distortion can lower energy substantially while breaking the electronic signature. Strong local compression may also relax to a better stable structure, so weigh the energy margin and the feedback rather than simply minimizing strain.

E is static decomposition energy against the MP hull, L uses that hull plus admitted siblings, both signed in meV/atom and rounded to the nearest integer. Deep negative E with similarly low L is strong evidence. A large positive E needs a large energy drop. Prefer a modest positive over a much larger one unless there is a reason for a more favorable relaxation. A substantial L minus E can indicate competition with another structure. Near the boundary a few meV is uncertain. Use the local bonding evidence and measured drift of similar edits. The last field is the static electronic prediction followed by the total nontrivial probability in percent. I is TI or TCI, M is a topological semimetal. Both count. A high probability does not establish stability. Disfavor uncertain predictions in a close comparison. Small differences between nearly saturated probabilities carry very little weight.

The host screens MP formula membership, site magnetic moment below 0.10 Bohr magnetons, E up to +200 meV/atom, nontriviality, and the necessary electron filling for a predicted insulator. The latter does not prove an insulating state. A semimetal can admit an odd electron count. All candidates in the slate have survived the applicable static gates and slot feasibility checks. A successful edit needs to remain stable after relaxation, stay nonmagnetic and retain a nontrivial prediction. Favor a robust margin below -25 meV/atom when survival chances are similar. The charge and topology characteristics are proxies, not certificates.

Drift lines use only accepted, already settled CHGNet relaxations from this run. A w line shows the last completed wave or settled part of the current wave, total measured n, B count and examples, D count and examples. Examples give formula, edit pair(s), operation with root, and static>relaxed MP energy. B denotes relaxed energy above zero or a rise exceeding 20 meV/atom. D denotes energy at most -25 and a fall of at least 20 meV/atom. Other lines give cumulative operation, substitution or root statistics in the form key n/B/D. An edit with two substitutions contributes to both patterns. Each category has its own denominator. Counts are conditional on previous selection. Avoid learning a blanket element veto from a small sample. Match the host chemistry and the amount of headroom. An exact recurring weak pattern at similar E deserves more caution than an isolated failure in a different framework. If the wave changes, keep earlier evidence but use only current indices.

At a warm start Eall and E followed by an operation give the same n/B/D counts stratified by static MP energy. The six columns have inclusive upper bounds -25, 0, 10, 30, 60 and infinity in meV/atom. Compare operations at similar starting energy. Check the denominators before attributing a difference to chemistry.

Element reference for evaluating the unchanged host species as well as the edit partners. Each line gives symbol, atomic number, covalent radius in pm, 100 times Pauling electronegativity, group, period. Use this to compare partner sizes, likely coordination and electronegativity contrast to other species in the formula.
"""


# ===========================================================
#              Session Instructions and Messages
# ===========================================================
def developer():
    """构造换席会话的固定指令。"""
    table = []
    for symbol in sorted(DOMAIN, key=lambda k: element(k)[0]):
        z, r, x, g, p = element(symbol)
        chi = round(100 * x) if isfinite(x) else "?"
        table.append(f"{symbol} {z} {round(100 * r)} {chi} {g} {p}")
    return dict(role="developer", content=GUIDE + "\n".join(table))


def notice(packet):
    """将本轮选择材料序列化为请求文本。"""
    pairs = " ".join(f"{i}/{j}" for i, j in packet["groups"])
    rows = "\n".join(f"{i} {s}" for i, s in enumerate(packet["candidates"]))
    return (
        f"w{packet['wave']} b{packet['batch']}\n{packet['drift']}\n"
        f"tickets {pairs}\n{rows}"
    )


def input_bound(body, measured):
    """Upper bound using bytes of new text only when every preceding byte matches."""
    size = len(compact(body).encode()) + 128
    if measured:
        previous, count, tokens = measured
        if compact(dict(body, input=body["input"][:count])) == previous:
            extra = body["input"][count:]
            size = min(
                size, tokens + len(compact(extra).encode()) + 128 * (1 + len(extra))
            )
    return size


# ===========================================================
#                  Rolling Selection Session
# ===========================================================
class SlateSession:
    """在预算内维护跨批次的换席对话。"""
    def __init__(
        self,
        folder,
        model,
        effort,
        transport,
        *,
        call_limit=MAX_CALLS,
        uncached=MAX_UNCACHED,
        outputs=20_000,
        precheck=False,
    ):
        """Initialize SlateSession state and dependencies."""
        if (
            type(call_limit) is not int
            or not 0 < call_limit <= MAX_CALLS
            or not 0 < uncached <= MAX_UNCACHED
            or not 0 < outputs <= 20_000
        ):
            raise ValueError("Invalid slate budget")
        self.call_limit = call_limit
        self.uncached = uncached
        self.outputs = outputs
        self.precheck = precheck
        self.model = model
        self.transport = transport
        self.folder = Path(folder)
        self.budget = None
        self.base = dict(
            model=model,
            tools=[
                tool(FUNCTION, indices={"type": "array", "items": {"type": "integer"}})
            ],
            store=False,
            parallel_tool_calls=False,
            tool_choice="required",
            prompt_cache_key="mp-slate-guard-v3",
            max_output_tokens=OUTPUT,
        )
        if reasoning_effort(effort):
            self.base["reasoning"] = {"effort": reasoning_effort(effort)}
        self.guide = developer()
        self.history = []
        self.accepted = 0
        self.compactions = 0
        self.blocked = None
        self.seen = set()

    @classmethod
    def live(cls, folder, **kwargs):
        """创建使用在线传输的会话。"""
        try:
            model = os.environ.get("MODEL", "").strip()
            if not model:
                raise ValueError("Missing service configuration")
            return cls(
                folder,
                model,
                os.environ.get("REASONING_EFFORT"),
                https_transport(live=True, timeout=TIMEOUT),
                **kwargs,
            )
        finally:
            for key in ("API_KEY", "API_BASE_URL", "MODEL", "REASONING_EFFORT"):
                os.environ.pop(key, None)

    def usage(self):
        """汇总请求次数、令牌及未能确认的用量。"""
        if self.budget is None:
            return dict(
                calls=0,
                tokens=0,
                input_tokens=0,
                output_tokens=0,
                cached_input_tokens=0,
                token_upper=0,
                unknown_usage=0,
            )
        return self.budget.usage(self.accepted)

    def finish(self):
        """汇总会话用量、压缩次数与停止原因。"""
        return dict(self.usage(), compactions=self.compactions, blocked=self.blocked)

    def request(self, packet):
        """拼装本轮请求并在超出预算时压缩历史。"""
        text = notice(packet)
        current = (
            {"role": "user", "content": text}
            if not self.history
            else {
                "type": "function_call_output",
                "call_id": self.history[-1]["call_id"],
                "output": text,
            }
        )
        body = dict(self.base, input=[self.guide, *self.history, current])
        measured = self.budget.measured if self.budget else None
        if body_size(body, measured) > RESERVE:
            # Drop complete old turns in one chunk, keeping the latest decision and
            # its result together. The first turn after a cut is a real past slate.
            if len(self.history) < 4:
                raise ValueError("Oversized packet")
            # 压缩时保留最近一轮的输入和选择，确保下一条工具结果仍对应原调用。
            last, call = self.history[-2:]
            previous = dict(role="user", content=last["output"])
            body["input"] = [self.guide, previous, call, current]
            if body_size(body) > RESERVE:
                raise ValueError("Oversized packet after compaction")
            self.compactions += 1
        return body

    def choose(self, packet):
        """根据当前输入和已有反馈确定下一次选择。"""
        key = (packet["wave"], packet["batch"])
        if self.blocked or key in self.seen:
            raise RuntimeError(self.blocked or "Already selected this batch")
        self.seen.add(key)
        if self.budget is None:
            self.folder.mkdir(exist_ok=False)
            self.budget = CompilerBudget(
                self.folder, self.call_limit, private_model=self.model
            )
        usage = self.usage()
        cap = (
            min(self.uncached, 11999)
            if self.precheck and usage["calls"] < 3
            else self.uncached
        )
        body = self.request(packet)
        if (
            usage["calls"] >= self.call_limit
            or usage["unknown_usage"]
            or usage["cached_input_tokens"] is None
            or usage["input_tokens"]
            - usage["cached_input_tokens"]
            + input_bound(body, self.budget.measured)
            > cap
            or usage["output_tokens"] + OUTPUT > self.outputs
        ):
            self.blocked = "budget"
            raise RuntimeError(self.blocked)
        row = self.budget.post(0, key[0], key[1], 0, body, self.transport)
        try:
            if (
                row["status"] != "completed"
                or row["unknown_usage"]
                or row["usage"]["cached_input_tokens"] is None
                or not row["usage"]["input_tokens"]
                or row["usage"]["output_tokens"] > OUTPUT
            ):
                raise ValueError("Invalid receipt")
            call, params = decode(row["output"])
            if (
                call["name"] != FUNCTION
                or type(params) is not dict
                or set(params) != {"indices"}
            ):
                raise ValueError("Unexpected tool response")
            chosen = validate(params["indices"], packet["groups"])
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            self.blocked = "unresolved_selection"
            raise ValueError(self.blocked) from exc
        self.history = body["input"][1:] + [call]
        self.accepted += 1
        return sorted(chosen)
