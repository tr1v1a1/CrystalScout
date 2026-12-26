"""官方资源身份、晶胞约定和只读输入。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from physics.device import compute_device


# ===========================================================
#                 Configuration and Constants
# ===========================================================
BENCH = Path(__file__).resolve().parents[3]


RUNTIME = BENCH / "runtime"


OUT = RUNTIME / "data/delivery"


RES = Path(os.environ.get("RESOURCE_DIR") or os.environ.get("C4_RESOURCE_ROOT") or RUNTIME / "resources").resolve()


EVALUATOR = RES / "kaggle_v5/matllmsearch_evaluator"


CSV = RES / "band_gap_processed_5000.csv"


XB = RES / "kaggle_v5/xbert_topology_screening_bundle_20260828/xbert_topology_screening"


PPD = RES / "kaggle_v5/matllmsearch_evaluator/data/2023-02-07-ppd-mp.pkl.gz"


WEIGHTS = XB / "models/xbert_topology_classifier.pth"


SYMPREC = 0.1


# ===========================================================
#               Input Files and Resource Loading
# ===========================================================
def read(path):
    """读取 JSON。"""
    return json.loads(Path(path).read_text())


def digest(path):
    """按原始字节返回文件 SHA-256。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    """同目录临时写入后原子替换，拒绝非有限 JSON 数值。"""
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    os.replace(stream.name, path)


RULES = read(RUNTIME / "configs/structure_rules.json")


def analyzer(cell):
    """全程使用同一 Å 容差和五度角容差。"""
    return SpacegroupAnalyzer(cell, symprec=SYMPREC, angle_tolerance=5)


@lru_cache(maxsize=1)
def official_xbert():
    """从已核验的官方文件加载原始推理函数。"""
    spec = importlib.util.spec_from_file_location(
        "frozen_xbert", XB / "xbert_topology_screen.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def predict_cifs(paths, supplied_cell):
    """调用未改动的官方 CIF 解析、特征和模型前向链。"""
    if not paths:
        return []
    return official_xbert().predict_cifs(
        paths,
        model_path=WEIGHTS,
        asset_dir=XB / "assets",
        device_name=compute_device(),
        batch_size=16,
        symprec=SYMPREC,
        conventional_cell=supplied_cell,
        high_confidence_threshold=0.8,
    )


def resource_root():
    """从配置或本地安装中定位可用的科学资源目录。"""
    candidates = [os.environ.get("RESOURCE_DIR") or os.environ.get("C4_RESOURCE_ROOT"), RUNTIME / "resources"]
    for candidate in filter(None, candidates):
        root = Path(candidate).resolve()
        if (root / "band_gap_processed_5000.csv").is_file():
            return root
    raise FileNotFoundError("Install the scientific resources or set RESOURCE_DIR")


def csv_rows(path):
    """按源文件顺序读取晶体记录。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "structure" not in (reader.fieldnames or []):
            raise ValueError(f"Missing structure column in {path}")
        return list(reader)


def auxiliary(name):
    """定位随包分发的辅助数据。"""
    return OUT / name
