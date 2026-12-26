"""结构工具：JSON 读写、编辑、几何检查和去重。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Structure
from pymatgen.io.cif import CifParser, CifWriter


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[2]


# ===========================================================
#                          Read JSON
# ===========================================================
def read_json(path):
    """从文件解析 JSON 数据。"""
    def reject_constant(value):
        """拒绝非有限的 JSON 数值。"""
        raise ValueError(f"Non-finite JSON number: {value}")

    return json.loads(Path(path).read_text(), parse_constant=reject_constant)


def write_json(path, value):
    """将数据序列化为 JSON 文件。"""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)  # 已有文件不覆盖。


def structure_digest(data):
    """Hash a stored Structure dictionary, without recomputing derived coordinates."""
    text = json.dumps(data, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def fingerprint(structure):
    """精确版本身份，不代替 StructureMatcher 的容差去重。"""
    return structure_digest(structure.as_dict())


def make_matcher(config):
    """构建用于比较晶体结构的匹配器。"""
    return StructureMatcher(**config, comparator=ElementComparator())


def validate(structure, limits):
    """只检查几何和输入范围；不判断稳定性、成键、磁性或拓扑。"""
    reasons = []
    if not 1 <= len(structure) <= limits["max_atoms"]:
        return {"valid": False, "reasons": ["atom_count"]}
    if not structure.is_ordered:
        return {"valid": False, "reasons": ["disordered_sites"]}
    if not all(structure.lattice.pbc):
        reasons.append("not_3d_periodic")
    elements = {site.specie.symbol for site in structure}
    if not elements <= set(limits["allowed_elements"]):
        reasons.append("element_not_allowed")
    matrix = structure.lattice.matrix  # (3, 3)，行向量，Å
    coords = structure.frac_coords  # (N, 3)，无量纲
    if not np.isfinite(matrix).all() or not np.isfinite(coords).all():
        return {"valid": False, "reasons": reasons + ["non_finite_geometry"]}
    volume = float(structure.volume)
    if (
        not limits["min_volume_per_atom"]
        <= volume / len(structure)
        <= limits["max_volume_per_atom"]
    ):
        reasons.append("volume_per_atom")
    if abs(np.linalg.det(matrix)) < 1e-8 or np.linalg.cond(matrix) > 100:
        return {"valid": False, "reasons": reasons + ["degenerate_lattice"]}
    if np.any(coords < 0) or np.any(coords >= 1):
        reasons.append("fractional_coordinates_outside_cell")
    # 同时包含跨边界原子对和原子自身的周期像，不能只检查胞内距离。
    centers, points, images, distances = structure.get_neighbor_list(
        r=limits["min_distance_A"], exclude_self=False
    )
    central_self = (centers == points) & np.all(images == 0, axis=1)
    too_close = (~central_self) & (distances < limits["min_distance_A"])
    if np.any(too_close):
        reasons.append("periodic_atoms_too_close")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "n_atoms": len(structure),
        "elements": sorted(elements),
        "volume_A3": volume,
        "volume_per_atom_A3": volume / len(structure),
        "too_close_directed_pairs": int(too_close.sum()),
    }


def roundtrip(structure, path):
    """检查结构序列化后的还原结果。"""
    write_json(path, structure.as_dict())
    restored = Structure.from_dict(read_json(path))
    if fingerprint(restored) != fingerprint(structure):
        raise ValueError("Structure changed during JSON round-trip")
    return restored


def validate_geometry(structure, base_limits, config):
    """Reuse B0 checks and add an element-dependent collision screen, not bonding."""
    check = validate(structure, base_limits)
    if not check["valid"]:
        return check
    radii = np.array([CovalentRadius.radius[s.specie.symbol] for s in structure])
    factor = config["covalent_radius_factor"]
    # 搜索半径覆盖一个晶格矢量，包含自周期像和最近邻原子对。
    radius = max(
        float(min(structure.lattice.abc)) + 1e-6, float(2 * radii.max() * factor)
    )
    centers, points, images, distances = structure.get_neighbor_list(
        radius, exclude_self=False
    )
    mask = ~((centers == points) & np.all(images == 0, axis=1))
    centers, points, distances = centers[mask], points[mask], distances[mask]
    bounds = factor * (radii[centers] + radii[points])
    collisions = distances < bounds
    if collisions.any():
        check["reasons"].append("element_dependent_periodic_collision")
        check["valid"] = False
    check.update(
        {
            "min_periodic_distance_A": float(distances.min()),
            "covalent_radius_factor": factor,
            "covalent_radii_A": {
                s.specie.symbol: float(r) for s, r in zip(structure, radii)
            },
            "collision_directed_pairs": int(collisions.sum()),
        }
    )
    return check


# ===========================================================
#                        Save Structure
# ===========================================================
def save_structure(structure, directory, name):
    """Save JSON/CIF and their hashes; raise ValueError if a round trip changes geometry."""
    json_path, cif_path = directory / f"{name}.json", directory / f"{name}.cif"
    roundtrip(structure, json_path)
    with cif_path.open("x") as stream:
        stream.write(str(CifWriter(structure, symprec=None, significant_figures=10)))
    # 禁止把近有理数坐标吸附到分数值，以免改变科学评价使用的构型。
    restored = CifParser(str(cif_path), frac_tolerance=0).parse_structures(
        primitive=False
    )[0]
    matcher = StructureMatcher(
        ltol=1e-5,
        stol=1e-5,
        angle_tol=1e-3,
        primitive_cell=False,
        scale=False,
        comparator=ElementComparator(),
    )
    if len(restored) != len(structure) or not matcher.fit(structure, restored):
        raise ValueError(f"CIF round trip changed geometry: {cif_path}")
    return {
        "json": str(json_path),
        "cif": str(cif_path),
        "sha256": fingerprint(structure),
        "cif_sha256": hashlib.sha256(cif_path.read_bytes()).hexdigest(),
        "json_roundtrip": True,
        "cif_geometry_roundtrip": True,
    }


def load_structure(files):
    """读回原始 JSON 并核对精确结构身份，防止误用别的构型。"""

    raw = read_json(files["json"])
    if structure_digest(raw) != files["sha256"]:
        raise ValueError(f"Structure hash mismatch: {files['json']}")
    return Structure.from_dict(raw)
