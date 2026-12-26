"""Development structures, immutable retrieval and deterministic root rotation."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter, defaultdict
from functools import cached_property
from hashlib import blake2b
from importlib.metadata import version
from math import isfinite

from pymatgen.core import Structure

from memory import paths
from memory.campaign_state import stamp
from memory.reservations import IndexedTracker
from physics import operators
from physics.assets import SYMPREC, auxiliary, read, save
from physics.common import DATA
from physics.edit_geometry import (
    MAX_VOLUME,
    TOLERANCES,
    editing_copy,
    groups_for,
    view,
)
from physics.element_domain import BAN, get_tier
from physics.physical_gates import FRAMEWORK_CAP


# ===========================================================
#                 Configuration and Constants
# ===========================================================
DOMAIN = frozenset(read(auxiliary("policy.json"))["elements"]) - BAN
DEVELOPMENT_SIZE = 2320
HOLDOUT_SIZE = 813
TI = "TI_or_TCI"
INDEX_VERSION = 1


# ===========================================================
#                    Library Classification
# ===========================================================
def dual_ti(tags):
    """判断原胞与惯用胞是否都预测为 TI 或 TCI。"""
    return all(tags["dual"][v]["label"] == TI for v in ("primitive", "conventional"))


def eligible(row):
    """判断当前候选能否参加下一步筛选。"""
    return (
        row["n"] <= operators.LIMITS["max_atoms"]
        and operators.LIMITS["min_volume_per_atom"]
        <= row["volume_per_atom"]
        <= MAX_VOLUME
    )


# ===========================================================
#                           Library
# ===========================================================
class Library:
    """管理母体结构、几何索引和搜索模式允许读取的标签。"""
    blind = False
    root_subset = None
    shuffle_rng = None

    def restrict_to_fold(self, ids, rng):
        """将可访问的母体范围限制到指定折。"""
        roots = frozenset(ids)
        if (
            self.pools
            or self.root_subset is not None
            or not roots
            or len(roots) != len(ids)
        ):
            raise ValueError("A fold requires a fresh library and distinct roots")
        if not roots.issubset(self.select({})[0]) or self.ranking:
            raise ValueError("Use editable roots without supplemental ranking")
        self.root_subset = roots
        self.shuffle_rng = rng

    def __init__(self, *, require_index=True):
        """Initialize Library state and dependencies."""
        self.require_index = require_index
        source = paths.data_file("development.json").read_bytes()
        self.rows = json.loads(source)
        self._atlas = blake2b(source, digest_size=16)
        self.tags = read(paths.data_file("proxy.json"))
        held = {r["id"] for r in read(DATA / "settlement_holdout_lineages.json")}
        if (
            len(self.rows) != DEVELOPMENT_SIZE
            or len(held) != HOLDOUT_SIZE
            or held.intersection(self.rows)
            or self.tags.keys() - self.rows.keys()
            or len(DOMAIN) != 62
        ):
            raise ValueError("Unbound development split")
        for k, r in self.rows.items():
            if (
                r["mbid"] != k
                or r["n"] <= 0
                or r["n"] != len(r["structure"]["sites"])
                or not isfinite(r["volume_per_atom"])
                or not set(r["chemsys"].split("-")) <= DOMAIN
            ):
                raise ValueError("Inconsistent annotations")
        self.ranking = {}
        self.pools = {}
        self.local = {}
        self.orbits = {}
        self.rep7 = {r["id"] for r in read(DATA / "seeds.json")["seeds"]}

    @classmethod
    def from_geometry(cls, *, panel=False):
        """Build a fresh index from coordinates. No atlas scores, labels or cached ranks."""
        from agent.diagnostics import network

        start = time.monotonic()
        if panel:
            with (DATA / "rep7_seeds.csv").open(newline="") as stream:
                source = {
                    r["mbid"]: json.loads(r["structure"])
                    for r in csv.DictReader(stream)
                }
        else:
            data = read(paths.data_file("development.json"))
            if any(r.get("mbid") != k for k, r in data.items()):
                raise ValueError("Unbound geometry identifiers")
            source = {k: r["structure"] for k, r in data.items()}
            del data
        held = {r["id"] for r in read(DATA / "settlement_holdout_lineages.json")}
        if (
            len(source) != (400 if panel else DEVELOPMENT_SIZE)
            or len(held) != HOLDOUT_SIZE
            or held.intersection(source)
        ):
            raise ValueError("Invalid geometry split")
        # Only the split check and the post-search coverage audit need original ids.
        panel_ids = set(source)
        if not panel:
            with (DATA / "rep7_seeds.csv").open(newline="") as stream:
                panel_ids = {r["mbid"] for r in csv.DictReader(stream)}
        lib = cls.__new__(cls)
        lib.blind = True
        lib.rows, lib.tags, lib.ranking = {}, {}, {}
        lib.pools, lib.local, lib.orbits, lib.rep7 = {}, {}, {}, set()
        tracker, subs = IndexedTracker({}), get_tier().substitutions
        clusters, edits = {}, {}
        # Avoid exposing the original (potentially class-stratified) row order.
        identities = sorted(source)
        random.Random(7).shuffle(identities)
        for i, original in enumerate(identities):
            raw = source[original]
            k = f"root_{i + 1:04d}"
            src = Structure.from_dict(raw)
            if not src.is_ordered or not set(src.symbol_set) <= DOMAIN or not len(src):
                raise ValueError("Invalid blind-search parent")
            cell = Structure(
                src.lattice, [s.specie.symbol for s in src], src.frac_coords
            )
            geom = view(cell)
            groups, tol, sg = groups_for(cell)
            edits[k] = [
                sum(bool(subs.get(cell[g[0]].specie.symbol)) for g in groups),
                tol,
                sg,
            ]
            clusters[k] = tracker.lookup(k, tracker.primitive(k, cell), insert=True)
            lib.rows[k] = dict(
                structure=cell.as_dict(),
                n=len(cell),
                volume_per_atom=cell.volume / len(cell),
                formula=cell.composition.reduced_formula,
                chemsys=cell.composition.chemical_system,
                prototype=clusters[k],
                space_group=sg,
                is_centrosymmetric=geom["is_centrosymmetric"],
                heavy_soc_count=sum(z >= 50 for z in geom["Z"]),
                e_hull_distance=None,
                **network(cell),
            )
            if original in panel_ids:
                lib.rep7.add(k)
        lib.index = dict(clusters=clusters, edits=edits)
        lib.index_info = dict(
            hit=False,
            schema="geometry",
            roots=len(source),
            clusters=len(set(clusters.values())),
            seconds=time.monotonic() - start,
        )
        return lib

    def cell(self, k):
        """按母体编号恢复对应的晶胞。"""
        return editing_copy(Structure.from_dict(self.rows[k]["structure"]))

    @cached_property
    def index(self):
        """Cache only the atlas-derived quantities. Never reuse run state or model scores."""
        start = time.monotonic()
        raw = paths.data_file("anonymous.json").read_bytes()
        source = self._atlas.copy()
        source.update(raw)
        tracker = IndexedTracker({})
        subs = get_tier().substitutions
        key = dict(
            schema=INDEX_VERSION,
            atlas=source.hexdigest(),
            tolerances=list(TOLERANCES),
            angle=5,
            symprec=SYMPREC,
            matcher=tracker.matcher.as_dict(),
            limits=dict(
                operators.LIMITS,
                allowed_elements=sorted(DOMAIN),
                max_volume_per_atom=MAX_VOLUME,
            ),
            geometry=operators.GEOMETRY,
            substitutions={k: list(v) for k, v in subs.items()},
            packages={p: version(p) for p in ("pymatgen", "spglib")},
        )
        # Matcher options can be tuples in memory and arrays after JSON round-tripping.
        key = json.loads(json.dumps(key))
        source_path = paths.CACHE_DIR / "index.json"
        try:
            data = read(source_path)
            hit = (
                data["key"] == key
                and data["clusters"].keys() == self.rows.keys()
                and data["edits"].keys() == self.rows.keys()
                and all(data["clusters"][k] == k for k in data["clusters"].values())
                and all(
                    type(n) is int
                    and 0 <= n <= self.rows[k]["n"]
                    and (
                        (tol is None and sg is None)
                        or (tol in TOLERANCES and type(sg) is int and 1 <= sg <= 230)
                    )
                    for k, (n, tol, sg) in data["edits"].items()
                )
            )
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            hit = False
        if not hit:
            if self.require_index:
                raise ValueError(
                    f"Missing, stale or invalid index {source_path}. Run {paths.PREPARE}"
                )
            rows = {
                k: cell
                for name, k, cell in json.loads(raw)["rows"]
                if name == "development"
            }
            clusters, edits = {}, {}
            for k in sorted(self.rows):
                cell = self.cell(k)
                groups, tol, sg = groups_for(cell)
                edits[k] = [
                    sum(bool(subs.get(cell[g[0]].specie.symbol)) for g in groups),
                    tol,
                    sg,
                ]
                prim = (
                    Structure.from_dict(rows[k])
                    if k in rows
                    else tracker.primitive(k, cell)
                )
                clusters[k] = tracker.lookup(k, prim, insert=True)
            data = dict(key=key, clusters=clusters, edits=edits)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            save(source_path, data)
        self.index_info = dict(
            hit=hit,
            schema=INDEX_VERSION,
            roots=len(self.rows),
            clusters=len(set(data["clusters"].values())),
            seconds=time.monotonic() - start,
        )
        return data

    @property
    def clusters(self):
        """汇总母体在匿名骨架簇中的分布。"""
        return self.index["clusters"]

    def editable(self):
        """判断母体是否有可用替位轨道。"""
        return tuple(
            sorted(
                k
                for k, row in self.rows.items()
                if eligible(row) and (self.root_subset is None or k in self.root_subset)
            )
        )

    def summary(self):
        """汇总当前对象的主要统计量。"""
        ids = self.editable()
        clusters = self.clusters
        return dict(
            development=len(self.rows),
            editable=len(ids),
            frameworks=len({clusters[k] for k in ids}),
            index=self.index_info,
            labelled=sum(k in self.tags for k in ids),
            positives=sum(self.positive(k) for k in ids),
        )

    def select(self, filters):
        """按输入条件筛选母体并返回相应的集合。"""
        if filters.get("min_gap") is not None:
            raise ValueError("min_gap is unsupported. Leave it null.")
        if self.blind and "dual_ti" in filters:
            raise ValueError(
                "Blind retrieval uses geometry only. Leave dual_ti and min_gap null."
            )
        if not filters.keys() <= {
            "centro",
            "heavy",
            "rank_min",
            "rank",
            "sg",
            "elements",
            "any_elements",
            "min_gap",
            "triangle",
            "local_inversion",
            "dual_ti",
            "unknown_only",
        }:
            raise ValueError("Unknown retrieval field")
        ids, unknown = [], 0
        for k, r in self.rows.items():
            if self.root_subset is not None and k not in self.root_subset:
                continue
            el = set(r["chemsys"].split("-"))
            if (
                not eligible(r)
                or r["periodic_rank"] < filters.get("rank_min", 0)
                or not set(filters.get("elements", ())) <= el
                or (
                    filters.get("any_elements")
                    and not el.intersection(filters["any_elements"])
                )
            ):
                continue
            if (
                "sg" in filters
                and not filters["sg"][0] <= r["space_group"] <= filters["sg"][1]
            ):
                continue
            fields = dict(
                centro=r["is_centrosymmetric"],
                heavy=r["heavy_soc_count"] > 0,
                rank=r["periodic_rank"],
                triangle=r["has_tm_corner_sharing_triangles"],
            )
            if any(filters.get(f, value) != value for f, value in fields.items()):
                continue
            if "local_inversion" in filters:
                if k not in self.local:
                    try:
                        self.local[k] = any(view(self.cell(k))["site_has_inversion"])
                    except ValueError:
                        self.local[k] = None
                if self.local[k] is None:
                    unknown += 1
                    continue
                if self.local[k] != filters["local_inversion"]:
                    continue
            if k not in self.tags:
                unknown += 1
                if "dual_ti" in filters:
                    continue
            elif filters.get("unknown_only") or (
                "dual_ti" in filters and dual_ti(self.tags[k]) != filters["dual_ti"]
            ):
                continue
            ids.append(k)
        return tuple(sorted(ids)), unknown

    def upper(self, ids, required):
        """Safe bounds from root chemistry only. No learned labels or recipe assumptions."""
        subs = get_tier().substitutions
        degree = max(map(len, subs.values()))
        bounds = Counter(orbit=0, pair=0, single=0, compensate=0, ordered_2x=0)
        for k in ids:
            r = self.rows[k]
            groups = self.index["edits"][k][0]
            elements = set(r["chemsys"].split("-"))
            missing = set(required) - elements
            reachable = set().union(*(subs.get(s, ()) for s in elements))
            bounds["compensate"] += 24
            if missing <= reachable:
                if len(missing) <= 2:
                    bounds["pair"] += groups * (groups - 1) // 2 * degree**2
                if len(missing) <= 1:
                    bounds["orbit"] += groups * degree
                    bounds["single"] += r["n"] * degree
                    if r["n"] <= 16:
                        bounds["ordered_2x"] += 2 * r["n"] * degree
        return dict(bounds)

    def search_library(self, filters):
        """查询母体库并返回可供后续工具使用的集合标识。"""
        ids, unknown = self.select(filters)
        # Equal members share one route identity even if the filters were phrased differently.
        pid = "p" + stamp(ids)[:12]
        self.pools[pid] = ids
        counts = Counter(self.clusters[k] for k in ids)
        ordered = sorted(ids, key=self.priority)
        return dict(
            pool_id=pid,
            roots=len(ids),
            unknown=unknown,
            labelled=sum(k in self.tags for k in ids),
            positives=sum(self.positive(k) for k in ids),
            **(
                dict(
                    rank_added=sum(k in self.ranking for k in ids),
                    rank_added_dual=sum(self.ranking.get(k) == (TI, TI) for k in ids),
                )
                if self.ranking
                else {}
            ),
            frameworks=len(counts),
            sizes=dict(Counter(counts.values())),
            examples=[
                [
                    self.rows[k]["formula"],
                    self.rows[k]["space_group"],
                ]
                for k in ordered[:5]
            ],
        )

    def positive(self, k):
        """判断母体是否具有可用的正类标签。"""
        return k in self.tags and dual_ti(self.tags[k])

    def priority(self, k):
        """构造当前调度策略的优先级键。"""
        r = self.rows[k]
        dual = self.positive(k) or self.ranking.get(k) == (TI, TI)
        return (
            not dual,
            k in self.tags,
            r["e_hull_distance"],
            r["n"],
            k,
        )

    def seeds(self, ids):
        """把选中的母体转换为生成任务的种子。"""
        edits = self.index["edits"]
        result = []
        for k in ids:
            r = self.rows[k]
            c = self.cell(k)
            self.orbits[k] = edits[k][0]
            result.append(
                dict(
                    id=k,
                    structure=c.as_dict(),
                    prototype=r["prototype"],
                    sg=r["space_group"],
                    chemsys=r["chemsys"],
                    e_hull_distance=r["e_hull_distance"],
                    orbits=self.orbits[k],
                )
            )
        return result

    def rotation(self, ids, occupied, recent, *, directed=False):
        """按骨架覆盖和已有尝试轮换母体。"""
        # Interleave distinct anonymous families first, then revisit other members.
        def key(k):
            """构造当前排序或分组使用的键。"""
            r = self.rows[k]
            if directed:
                return self.priority(k)
            return (
                not self.positive(k),
                r["e_hull_distance"],
                -self.orbits[k],
                r["n"],
                k,
            )

        buckets = defaultdict(list)
        seen = Counter()
        order = sorted(ids, key=key)
        if self.shuffle_rng is not None:
            strata = self.clusters
            members = defaultdict(list)
            for k in order:
                members[strata[k]].append(k)
            for group in members.values():
                self.shuffle_rng.shuffle(group)
            order = [members[strata[k]].pop() for k in order]
        for k in order:
            family = self.clusters[k]
            count = occupied[family]
            if count >= FRAMEWORK_CAP:
                continue
            tier = (
                int(not (self.positive(k) or self.ranking.get(k) == (TI, TI)))
                if directed
                else int(count > 0)
            )
            buckets[tier].append((seen[tier, family], k))
            seen[tier, family] += 1
        for rows in buckets.values():
            if self.shuffle_rng is not None:
                # Randomize families only within a tier and visit count.
                self.shuffle_rng.shuffle(rows)
            rows.sort(key=lambda item: item[0])
            rows.reverse()
        for tier in (0, 1):
            while buckets[tier]:
                yield buckets[tier].pop()[1]
