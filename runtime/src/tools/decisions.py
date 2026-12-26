"""Campaign-local observations and bounded choices for the optional blind planner."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from collections import Counter, deque
from pathlib import Path

from pymatgen.core import Composition

from agent.diagnostics import read_cell, symmetry
from agent.portfolio import Portfolio
from agent.routes import Route
from memory.campaign_state import stamp
from memory.library import DOMAIN
from physics.assets import read
from physics.crystal_primitives import SYSTEMS
from physics.filling import diagnostic_filling
from physics.mp_reference import MPFormulas
from physics.structures import structure_digest
from tools import registry as toolkit
from tools.compiler.goals import FinalGoal, validate_filters
from tools.compiler.recipe import compile_recipe as compile_search_spec
from tools.compiler.recipe import phase_system
from tools.schemas import ORDERED, PRESETS, internal_tools, tools, validate_call
from tools.supply import action_summary, inspect_frontier, probe_route


# ===========================================================
#                       Planning Actions
# ===========================================================
def search_library(library, route, filters):
    """验证检索条件，返回可用母体池及可达范围的上界。"""
    validated = validate_filters(filters, search=True)
    report = library.search_library(validated)
    if not report["roots"]:
        raise ValueError("Empty pool")
    pid = report["pool_id"]
    if isinstance(route, Route):
        report["upper"] = library.upper(library.pools[pid], route.required)
    return validated, report


def compile_recipe(library, route, args, *, pid, wave, final_goal, excluded, initial, previous):
    """按当前母体池编译编辑规则，返回待确认的终态目标和探查结果。"""
    mode = args["operator_mode"]
    proposed = None
    if (
        final_goal is not None
        and args["final_goal"] is not None
        and FinalGoal.from_tool(args["final_goal"]) != final_goal
    ):
        raise ValueError("Terminal goal is frozen. Revise search_spec only.")
    # 只有首个通过校验的配方能固定终态目标。后续修改限于搜索条件。
    if final_goal is None:
        if wave:
            raise ValueError("Missing frozen terminal goal")
        proposed = FinalGoal.from_tool(args.get("final_goal"))
        proposed.check_example(library.cell(library.pools[pid][0]))
        route.required = set(proposed.elements)
    recipe, reply = compile_search_spec(
        args["search_spec"],
        library,
        library.pools[pid],
        mode,
        excluded,
        route.charge,
        route=route,
        protect=(
            library.pools[initial["pool_id"]]
            if previous and "supply" in previous["hard_events"]
            else ()
        ),
    )
    if mode in ORDERED and not reply.get("hits"):
        reply["hint"] = (
            "Use an unexpanded parent with <=16 sites or switch to local."
        )
    return proposed, recipe, reply


def run_route(args, choice, *, pid, wave, searched, inspected, history, previous):
    """核对配方标识、历史路线与波次预算，批准后由调度器派工。"""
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
    return dict(
        choice,
        reason=args["reason"][:240],
        local_share=args["local_share"],
        expansion=args["expansion"],
    )


# ===========================================================
#          Crystal Systems and Candidate Descriptors
# ===========================================================
def system(sg):
    """根据空间群编号确定晶系。"""
    return SYSTEMS[sum(sg > n for n in (2, 15, 74, 142, 167, 194))] if sg else None


def rate(n, d):
    """计算给定计数的比例并处理空样本。"""
    return round(n / d, 4) if d else None


def mixture(mp, formula, *, live):
    """汇总当前候选集合的组成比例。"""
    try:
        row = mp.floor(formula, live=live)
    except (ArithmeticError, ValueError, RuntimeError, KeyError):
        return dict(status="unknown")
    return dict(
        floor_eV_atom=round(row["floor_eV_atom"], 6),
        phases=[[p["formula"], round(p["coefficient"], 6), p["id"]] for p in row["phases"]],
    )


def descriptor(parent, action, cell, sg, wave, op=None):
    """汇总父结构、动作类型、空间群与波次信息。"""
    return dict(
        parent=parent,
        wave=wave,
        operation=op or action["operation"],
        edit=action_summary(action),
        formula=cell.composition.reduced_formula,
        elements=sorted(cell.symbol_set),
        system=system(sg),
    )


# ===========================================================
#                        Decision Tools
# ===========================================================
class DecisionTools:
    """One object per campaign. No persistence or fallbacks to other campaigns."""

    def __init__(self):
        """Initialize DecisionTools state and dependencies."""
        self.preset = "balanced"
        self.history = []
        self.screens = {}
        self.available = {}
        self.finals = []
        self.examples = []
        self.pending_dynamic = {}
        self.visits = Counter()
        self.wave = 0

    def bind(self, route, wave):
        """将当前波次的上下文绑定到搜索对象。"""
        if not (
            ((route.lib.blind and not route.lib.tags and not route.lib.ranking)
             or (not route.lib.blind and route.state.get("ranked_parents")))
            and route.state.get("mp_blind")
            and isinstance(route.excluded, MPFormulas)
            and route.gates.hull is route.excluded.hull
        ):
            raise ValueError("Decision tools require a fresh MP-only search")
        self.wave, self.route = wave, route
        self.retained = Counter()
        route.decisions = route.gates.decisions = self

    def invoke(self, name, args, pool_id):
        """根据已验证的工具名执行本地决策操作。"""
        validate_call(tools() + internal_tools(), name, args)
        if name == "probe_route":
            return probe_route(self.route, **args)
        if name == "inspect_frontier":
            return inspect_frontier(self.route, pool_id, **args)
        handlers = dict(
            inspect_failures=self.inspect_failures,
            query_phase_risk=self.query_phase_risk,
            query_precedents=self.query_precedents,
            configure_strategy=self.configure_strategy,
        )
        if name not in handlers:
            raise ValueError("Unknown decision tool")
        return handlers[name](**args)

    def configure_strategy(self, preset, reason):
        """为后续派工设置允许的策略预设。"""
        if preset not in PRESETS or not reason.strip() or len(reason) > 240:
            raise ValueError("Use one registered preset and a short reason")
        event = dict(
            wave=self.wave,
            before=self.preset,
            after=preset,
            reason=reason,
            soft_tail_eV_atom=0.095 if preset == "rescue" else 0.065,
        )
        self.preset = preset
        self.history.append(event)
        return dict(event, scope="search only")

    def prioritize(self, queue, nodes):
        """依据当前策略调整可选候选的优先级。"""
        if self.preset != "diversity":
            return queue
        clusters = self.route.lib.clusters
        return deque(sorted(queue, key=lambda i: self.visits[clusters[nodes[i]["root"]]]))

    def rank(self, catalog, known):
        """对候选菜单应用选定的排序规则。"""
        if self.preset == "balanced":
            return

        def key(pair):
            """构造当前排序或分组使用的键。"""
            a, cell = pair
            score = a["physics"]
            ed = score["live_joint_Ed_eV"]
            p = score["nontrivial_probability"]
            if self.preset == "diversity":
                return (cell.composition.reduced_formula in known, ed - 0.02 * p)
            if self.preset == "conservative":
                return (ed > 0, ed - 0.04 * p)
            return (ed > 0.095, max(0, ed - 0.025) - 0.05 * p, ed)

        catalog.sort(key=key)

    def rejected_plan(self, parent, action, row):
        """记录未能进入派工阶段的计划。"""
        if self.retained["predicate"] < 16:
            self.examples.append(
                dict(
                    wave=self.wave,
                    parent=parent,
                    gates=["predicate"],
                    operation=row["action"]["operation"],
                    edit=action_summary(action),
                    formula=Composition(Counter(row["child"]["symbols"])).reduced_formula,
                )
            )
            self.retained["predicate"] += 1

    def blocked(self, node, gate, item=None, cell=None):
        """汇总阻碍继续派工的条件。"""
        # Only retain representative examples of unscored geometry failures.
        if self.retained[gate] >= 16:
            return
        row = dict(wave=self.wave, parent=node["id"], gates=[gate])
        if item:
            row.update(
                descriptor(node["id"], item["action"], cell, None, self.wave, item["family"])
            )
        self.examples.append(row)
        self.retained[gate] += 1

    def observe(self, node, item, cell, score):
        """把已完成的结果纳入后续决策所用的统计量。"""
        key = item["screen_hash"]
        live = self.pending_dynamic.pop(key, None)
        if key in self.screens:
            if live is not None:
                self.screens[key].update(dynamic_ed=live, dynamic_wave=self.wave)
            return
        status = score["status"]
        names = dict(
            reject_magnetic_moment="magnetic",
            reject_static_energy="static_energy",
            reject_trivial="trivial",
            reject_odd_electron_ti="filling",
        )
        gate = names.get(status, status if status != "ready_for_relaxation" else None)
        row = descriptor(node["id"], item["action"], cell, None, self.wave, item["family"])
        row.update(
            gates=[gate] if gate else [],
            static_ed=score.get("static_hull_eV_per_atom"),
            static_max_muB=score.get("max_site_muB"),
        )
        if live is not None:
            row.update(dynamic_ed=live, dynamic_wave=self.wave)
        self.screens[key] = row

    def remember_supply(self, node, catalog):
        """缓存最近一次前沿供给检查的结果。"""
        for item, _ in catalog:
            action = item["action"]
            axis = "abc"[action["matrix"].index(2)] if action.get("matrix") else None
            self.available[item["screen_hash"]] = (
                node["id"], stamp(action), axis, item["physics"]["MP_Ed_eV"]
            )

    def settle(self, row, entry, proxy_hit):
        """将已完成候选的终态及判定结果写回运行状态。"""
        raw = read_cell(row["raw_path"])
        sg, inv = symmetry(raw)
        item = descriptor(
            row["parent_id"], row["action"], raw, sg, self.wave, row.get("edit_family")
        )
        item.update(
            id=row["candidate_id"],
            root=row["root_id"],
            proxy_hit=bool(proxy_hit),
            admission=row["admission"],
            static_ed=row["prescreen"].get("MP_Ed_eV"),
            static_max_muB=row["prescreen"].get("max_site_muB"),
            gates=[],
        )
        self.visits[self.route.lib.clusters[row["root_id"]]] += 1
        gates = item["gates"]
        if row["admission"] in ("reject_framework_cap", "healthy_over_quota"):
            gates.append("quota")
        elif row["admission"].startswith("duplicate"):
            gates.append("duplicate")
        elif row["admission"] != "accepted":
            gates.append("relaxation")
        if entry.get("final"):
            path = Path(entry["final"]["json"])
            if structure_digest(read(path)) != entry["final"]["sha256"]:
                raise ValueError("Unbound relaxed child diagnostic")
            final = read_cell(path)
            new, after = symmetry(final)
            filling = diagnostic_filling(final)
            ed = entry.get("official_hull_eV_per_atom")
            prediction = path.with_name("static_prediction.json")
            moments = read(prediction).get("m") if prediction.exists() else None
            item.update(
                sg=[sg, new],
                inversion=[inv, after],
                final_ed=ed,
                final_filling=filling,
                final_max_muB=max((abs(x) for x in moments), default=None) if moments else None,
            )
            if sg and new and sg != new:
                gates.append("group_change")
            if inv and after is False:
                gates.append("inversion_lost")
            if filling["status"] != "passed":
                gates.append("filling")
            if ed is not None and ed >= 0:
                gates.append("final_energy")
            if (entry.get("topology") or {}).get("predicted_class") == "trivial":
                gates.append("trivial")
        self.finals.append(item)

    def inspect_failures(self, wave_from, wave_to, gate, limit):
        """按失败原因归纳已结束的尝试。"""
        lo = wave_from or 1
        hi = wave_to or self.wave
        if not 1 <= lo <= hi <= self.wave:
            raise ValueError("Select an ordered range within this run")
        rows = []
        for r in [*self.finals, *self.examples, *self.screens.values()]:
            if lo <= r["wave"] <= hi and r["gates"] and (gate == "any" or gate in r["gates"]):
                rows.append(r)
            if gate in ("dynamic", "any") and lo <= r.get("dynamic_wave", 0) <= hi:
                rows.append(dict(r, wave=r["dynamic_wave"], gates=["dynamic"]))
        rows.sort(key=lambda r: -r["wave"])
        samples = []
        for r in rows[:limit]:
            sample = dict(r)
            if r.get("formula"):
                sample["competitors"] = mixture(
                    self.route.excluded, r["formula"], live="dynamic" in r["gates"]
                )
            samples.append(sample)
        return dict(
            matches=len(rows),
            samples=samples,
            scope="eV/atom, static and relaxed. Filling is diagnostic. Quota and predicate examples capped.",
        )

    def query_phase_risk(self, elements, formulas):
        """在允许访问的相图范围内查询竞争相风险。"""
        if bool(elements) == bool(formulas) or not set(elements) <= DOMAIN:
            raise ValueError("Provide either domain elements or formulas")
        mp = self.route.excluded
        results = []
        for formula in formulas or [None]:
            symbols = phase_system(formula) if formula else set(elements)
            if len(symbols) > 6:
                raise ValueError("At most six elements")
            reduced = Composition(formula, strict=True).reduced_formula if formula else None

            def matches(row, *, reduced=reduced, formula=formula, symbols=symbols):
                """判断当前记录是否符合筛选条件。"""
                return row["formula"] == reduced if formula else symbols <= set(row["elements"])

            screened = [r for r in self.screens.values() if matches(r)]
            settled = [r for r in self.finals if matches(r)]
            blocked = Counter(g for r in screened for g in r["gates"])
            blocked["dynamic"] = sum("dynamic_wave" in r for r in screened)
            n = len(screened)
            result = dict(
                query=reduced or sorted(symbols),
                screened=n,
                settled=len(settled),
                proxy_hits=sum(r["proxy_hit"] for r in settled),
                rejection_rates={
                    k: rate(blocked[k], n) for k in ("static_energy", "magnetic", "dynamic")
                },
            )
            if formula:
                result.update(
                    mp=mixture(mp, reduced, live=False), joint=mixture(mp, reduced, live=True)
                )
            else:
                result["formation_eV_atom"] = mp.strongest(symbols)
            results.append(result)
        return dict(
            results=results,
            scope="Per distinct screened input. Exact formula or contains all elements. Current run only.",
        )

    def query_precedents(self, operation, crystal_system, elements, limit):
        """按编辑类型、晶系和元素筛选可用先例。"""
        if not set(elements) <= DOMAIN:
            raise ValueError("Use only domain elements")
        query = dict(crystal_system=crystal_system, elements=elements)
        rows = toolkit.precedents(query, operation, history=self.finals, limit=limit)
        return dict(
            scope="Settled in this run only. Proxy hits exclude novelty.",
            samples=[{k: v for k, v in r.items() if k != "final_filling"} for r in rows],
        )
