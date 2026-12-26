"""Crystal features and settled MP-only drift. No oracle, previous campaign or label input."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from math import isfinite

from ase.data import covalent_radii
from pymatgen.core import Element


# ===========================================================
#                 Configuration and Constants
# ===========================================================
OPS = {
    "wyckoff_orbit": "W",
    "co_substitution": "C",
    "aliovalent_co": "A",
    "single_site": "S",
}


# ===========================================================
#          Element Properties and Structure Features
# ===========================================================
@lru_cache(maxsize=128)
def element(symbol):
    """查询元素特征。"""
    e = Element(symbol)
    radius = float(covalent_radii[e.Z])
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Unknown covalent radius")
    return e.Z, radius, e.X, e.group, e.row


def strain(edit):
    """计算替位前后的半径、体积和电负性变化。"""
    _, a, x, g, p = element(edit["from"])
    _, b, y, h, q = element(edit["to"])
    n = len(edit["sites"])
    return dict(
        pair=edit["from"] + ">" + edit["to"],
        n=n,
        radius_pct=round(100 * (b / a - 1)),
        volume_before=n * a**3,
        volume_after=n * b**3,
        dx=round(100 * (y - x)) if isfinite(y - x) else None,
        group=h - g,
        period=q - p,
    )


def nearest_contact(cell, sites, scale):
    """Worst normalized nearest bond among edited sites, including periodic self images."""
    distances = cell.distance_matrix
    ratios = []
    for i in sites:
        radius = min(
            [*cell.lattice.abc, *(d for j, d in enumerate(distances[i]) if j != i)]
        )
        neighbors = cell.get_neighbors(cell[i], radius + 1e-6)
        dist = min(v.nn_distance for v in neighbors)
        r = element(cell[i].specie.symbol)[1]
        ratios.extend(
            scale * v.nn_distance / (r + element(v.specie.symbol)[1])
            for v in neighbors
            if v.nn_distance <= dist + 1e-6
        )
    return min(ratios)


def operation(action):
    """将编辑类型编码为短标识。"""
    return "O" if action.get("matrix") else OPS[action["operation"]]


def pairs(action):
    """提取替位元素对。"""
    return ",".join(e["from"] + ">" + e["to"] for e in action["edits"])


def ancestor(seed):
    """追溯编辑对应的祖先结构。"""
    return f"{seed['sg']}r{int(seed['prototype'].rsplit('_', 1)[-1])}"


def features(item, cell, prototype):
    """计算候选结构的特征。"""
    action = item["action"]
    changes = [strain(e) for e in action["edits"]]
    before = sum(x["volume_before"] for x in changes)
    after = sum(x["volume_after"] for x in changes)
    sites = {i for e in action["edits"] for i in e["sites"]}
    if sum(x["n"] for x in changes) != len(sites) or any(
        cell[i].specie.symbol != e["to"] for e in action["edits"] for i in e["sites"]
    ):
        raise ValueError("Inconsistent edited site identity")
    score = item["physics"]
    return dict(
        formula=cell.composition.reduced_formula,
        sg=score["lineage"]["prototype"].split(":")[0],
        prototype=prototype,
        op=operation(action),
        changes=changes,
        net=round(100 * (after / before - 1)),
        contact=round(
            100 * nearest_contact(cell, sites, float(item.get("prescale", 1)))
        ),
        z=max(cell.atomic_numbers),
        ed=round(1000 * score["MP_Ed_eV"]),
        live=round(1000 * score["live_joint_Ed_eV"]),
        electronic="I" if score["xbert_class"] == "TI_or_TCI" else "M",
        p=round(100 * score["nontrivial_probability"]),
    )


def encode(f):
    """将结构特征编码成紧凑记录。"""
    swaps = "/".join(
        "{pair}*{n},{radius_pct},{dx},{group},{period}".format(**e).replace("None", "?")
        for e in f["changes"]
    )
    return (
        f"{f['formula']} {f['sg']}/{f['prototype']} {f['op']} {swaps} "
        f"{f['net']} {f['contact']} {f['z']} {f['ed']} {f['live']} {f['electronic']}{f['p']}"
    )


# ===========================================================
#                     Settled Energy Drift
# ===========================================================
class Drift:
    """Record accepted relaxations only. Negative MP distances are signed."""

    def __init__(self):
        """Initialize Drift state and dependencies."""
        self.history = defaultdict(list)
        self.totals = Counter()
        self.blow = Counter()
        self.sink = Counter()

    def observe(self, wave, rows, final_eds, prototypes):
        """把已完成的结果纳入后续决策所用的统计量。"""
        for row in rows:
            cid = row["candidate_id"]
            if cid not in final_eds:
                continue
            if row["admission"] != "accepted":
                raise ValueError("Mismatched admission")
            ed = final_eds[cid]
            mp = row["prescreen"]["MP_Ed_eV"]
            delta = ed - mp
            action = row["action"]
            op = operation(action)
            pair = pairs(action)
            proto = prototypes[row["root_id"]]
            event = (
                "B"
                if ed > 0 or delta > 0.020
                else "D"
                if ed <= -0.025 and delta <= -0.020
                else "-"
            )
            name = row["candidate_id"]
            self.history[wave].append((event, ed, delta, name, op, pair, proto, mp))
            for pattern in {op, proto, *pair.split(",")}:
                self.totals[pattern] += 1
                self.blow[pattern] += int(event == "B")
                self.sink[pattern] += int(event == "D")

    def energy_bands(self):
        """Separate operator susceptibility from its static-energy distribution."""
        rows = defaultdict(lambda: [Counter() for _ in range(6)])
        for batch in self.history.values():
            for event, _, _, _, op, _, _, mp in batch:
                band = bisect_left((-0.025, 0, 0.010, 0.030, 0.060), mp)
                for key in ("all", op):
                    rows[key][band][event] += 1
        return "\n".join(
            "E"
            + key
            + " "
            + " ".join(
                f"{sum(counts.values())}/{counts['B']}/{counts['D']}"
                for counts in rows[key]
            )
            for key in ("all", *"WCASO")
            if key in rows
        )

    def summary(self, wave, formulas, *, opening=False):
        """汇总当前对象的主要统计量。"""
        def recent(w, count):
            """统计最近若干轮的观测记录。"""
            rows = self.history.get(w, ())
            if not rows:
                return ""
            examples = []
            for event, sign in (("B", -1), ("D", 1)):
                found = [r for r in rows if r[0] == event]
                examples.append(event + str(len(found)))
                for _, ed, delta, cid, op, pair, proto, mp in sorted(
                    found, key=lambda x: (sign * x[1], x[3])
                )[:count]:
                    examples.append(
                        f"{formulas[cid]} {pair} {op}{proto} {round(mp * 1000)}>{round(ed * 1000)}"
                    )
            return f"w{w} n{len(rows)} " + " ".join(examples)

        def frequency(keys, count):
            """统计指定特征的出现频率。"""
            common = sorted(keys, key=lambda k: (-self.totals[k], k))[:count]
            return " ".join(
                f"{k} {self.totals[k]}/{self.blow[k]}/{self.sink[k]}" for k in common
            )

        pairs_seen = [k for k in self.totals if ">" in k]
        protos = [
            k for k in self.totals if "r" in k and ">" not in k and k[0].isdigit()
        ]
        parts = [
            recent(wave - 1, 3 if opening else 2),
            recent(wave, 1),
            frequency(list("WCASO"), 5),
            frequency(pairs_seen, 16 if opening else 3),
            frequency(protos, 6 if opening else 1),
            self.energy_bands() if opening else "",
        ]
        return "\n".join(v for v in parts if v)
