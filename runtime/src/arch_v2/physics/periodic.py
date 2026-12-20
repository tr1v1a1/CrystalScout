"""Pure periodic geometry used both by the host and the isolated interpreter."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import ceil, floor, gcd, sqrt


# ===========================================================
#                 Configuration and Constants
# ===========================================================
EPS = 1e-9
MAX_EDGES = 65536


# ===========================================================
#            Lattice Vectors and Periodic Neighbors
# ===========================================================
def _cross(a, b):
    """计算三维向量叉积。"""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    """计算向量内积。"""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@lru_cache(maxsize=6)
def _images(lattice, frac, cutoff):
    """枚举满足范围约束的周期镜像。"""
    # Reciprocal face spacings give an exact image box, including for skew cells.
    a, b, c = lattice
    volume = abs(_dot(a, _cross(b, c)))
    limits = [
        cutoff * sqrt(_dot(n, n)) / volume + EPS
        for n in (_cross(b, c), _cross(c, a), _cross(a, b))
    ]
    columns = tuple(zip(a, b, c))
    budget = 2_000_000
    edges = []
    for i, p in enumerate(frac):
        for j in range(i, len(frac)):
            dx, dy, dz = delta = tuple(q - x for q, x in zip(frac[j], p))
            box = [
                range(ceil(-d - r), floor(-d + r) + 1) for d, r in zip(delta, limits)
            ]
            budget -= len(box[0]) * len(box[1]) * len(box[2])
            if budget < 0:
                raise ValueError("Image box too large")
            for x, y, z in product(*box):
                if i == j and (x, y, z) == (0, 0, 0):
                    continue
                v = dx + x, dy + y, dz + z
                u, w, t = _dot(columns[0], v), _dot(columns[1], v), _dot(columns[2], v)
                d2 = u * u + w * w + t * t
                if 0 < d2 <= (cutoff + EPS) ** 2:
                    dist = sqrt(d2)
                    edges.append((i, j, x, y, z, dist))
                    if i != j:
                        edges.append((j, i, -x, -y, -z, dist))
                    if len(edges) > MAX_EDGES:
                        raise ValueError("Too many neighbours")
    return tuple(sorted(edges))


def _neighbours(view, distance):
    """查找周期边界下的邻居。"""
    lattice = tuple(map(tuple, view["lattice"]))
    frac = tuple(map(tuple, view["frac_coords"]))
    if not 1 <= len(frac) <= 512 or distance <= 0:
        raise ValueError("Invalid periodic domain")
    return _images(lattice, frac, max(7, ceil(distance + EPS)))


def _indices(view, selection):
    """枚举相应的位点索引。"""
    valid = set(range(len(view["Z"])))
    rows = valid if selection is None else set(selection)
    if not rows <= valid or any(type(x) is not int for x in rows):
        raise ValueError("Invalid site set")
    return rows


def first_shell(cell_view, site_idx, tol=1.18):
    """确定第一近邻壳层。"""
    if not (1 <= tol <= 8):
        raise ValueError("Invalid shell tolerance")
    _indices(cell_view, [site_idx])
    cutoff = 6
    while True:
        near = [
            (j, cell_view["Z"][j], d, x, y, z)
            for i, j, x, y, z, d in _neighbours(cell_view, cutoff)
            if i == site_idx
        ]
        if near:
            radius = min(a[2] for a in near) * tol
            if radius <= cutoff:
                return sorted(
                    (a for a in near if a[2] <= radius + EPS), key=lambda a: a[2]
                )
            cutoff = radius + EPS
        else:
            cutoff *= 2


def bonds(cell_view, el_info, factor=1.35, sites=None):
    """提取周期键记录。"""
    if not (0 < factor <= 8):
        raise ValueError("Invalid radius multiplier")
    keep = _indices(cell_view, sites)
    r = [el_info(z)["radius"] for z in cell_view["Z"]]
    return [
        (i, j, x, y, z, d, d / (r[i] + r[j]))
        for i, j, x, y, z, d in _neighbours(cell_view, 2 * max(r) * (factor + EPS))
        if i in keep and j in keep and d / (r[i] + r[j]) <= factor + EPS
    ]


def minimum_ratio(cell_view, el_info, sites_a=None, sites_b=None):
    """计算最小归一化间距。"""
    a, b = _indices(cell_view, sites_a), _indices(cell_view, sites_b)
    if not a or not b:
        raise ValueError("Empty pair domain")
    r = [el_info(z)["radius"] for z in cell_view["Z"]]
    scale = max(r[i] for i in a) + max(r[i] for i in b)
    radius = 6
    while True:
        value = min(
            (
                d / (r[i] + r[j])
                for i, j, x, y, z, d in _neighbours(cell_view, radius)
                if i in a and j in b
            ),
            default=None,
        )
        if value is not None and value * scale <= radius:
            return value
        radius = radius * 2 if value is None else value * scale + EPS


# ===========================================================
#                        Periodic Ranks
# ===========================================================
def periodic_ranks(node_ids, directed_edges):
    """Offsets lift the spanning tree. The residuals generate all translation cycles."""
    graph = {i: [] for i in node_ids}
    for i, j, x, y, z, *_ in directed_edges:
        if any(type(v) is not int for v in (i, j, x, y, z)):
            raise ValueError("Expected integer edge")
        graph[i].append((j, (x, y, z)))
        graph[j].append((i, (-x, -y, -z)))
    seen, output = set(), []
    for origin in sorted(graph):
        if origin in seen:
            continue
        stack, offsets = [origin], {origin: (0, 0, 0)}
        rank, axis, normal = 0, None, None
        while stack:
            i = stack.pop()
            for j, step in graph[i]:
                d = tuple(x + y for x, y in zip(offsets[i], step))
                if j not in offsets:
                    offsets[j] = d
                    stack.append(j)
                elif rank < 3:
                    cycle = tuple(x - y for x, y in zip(d, offsets[j]))
                    if rank == 0 and any(cycle):
                        rank, axis = 1, cycle
                    elif rank == 1 and any(n := _cross(axis, cycle)):
                        sign = 1 if next(c for c in n if c) > 0 else -1
                        normal = tuple(sign * c // gcd(*n) for c in n)
                        rank = 2
                    elif rank == 2 and _dot(cycle, normal):
                        rank, normal = 3, None
        seen.update(offsets)
        output.append(
            dict(nodes=sorted(offsets), rank=rank, offsets=offsets, normal=normal)
        )
    return output
