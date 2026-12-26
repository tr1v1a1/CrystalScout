"""Explicit offline classification for optional directed ranking only."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import json
from collections import Counter
from hashlib import blake2b
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from memory import paths
from physics import assets


# ===========================================================
#                 Configuration and Constants
# ===========================================================
STORE = "ranking/dual.json"
LABELS = ("TI_or_TCI", "TSM", "trivial")
VIEWS = ("primitive", "conventional")


# ===========================================================
#                   Ranking Inputs and Cache
# ===========================================================
def sources(lib):
    """选取尚无标签且需要可选排序的母体。"""
    ids = lib.select({})[0]
    return [k for k in ids if k not in lib.tags]


def binding(lib, ids):
    """将排序结果与有序结构、分类器及运行参数关联。"""
    # Bind the exact ordered inputs together. No per-file manifests.
    cells = blake2b(digest_size=20)
    for k in ids:
        cells.update(
            json.dumps(
                [k, lib.rows[k]["structure"]],
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        )
    model = blake2b(digest_size=20)
    for path in [
        assets.WEIGHTS,
        assets.XB / "xbert_topology_screen.py",
        *sorted((assets.XB / "assets").glob("*.json")),
    ]:
        model.update(path.name.encode())
        model.update(path.read_bytes())
    return dict(
        schema=1,
        development=lib._atlas.hexdigest(),
        cells=cells.hexdigest(),
        classifier=model.hexdigest(),
        symprec=assets.SYMPREC,
        angle=5,
        packages={k: version(k) for k in ("pymatgen", "spglib", "torch")},
        writer="CifWriter(10), ordered, magmom removed",
        views=["as supplied, primitive=True", "standard conventional, primitive=False"],
        sort=True,
        merge_tol=0,
        device="cpu",
        batch_size=16,
    )


def load(lib, path=None):
    """读取并核对已有记录的适用条件。"""
    path = path or paths.CACHE_DIR / STORE
    tick = monotonic()
    ids = sources(lib)
    labels = {}
    try:
        data = assets.read(path)
        if data["binding"] == binding(lib, ids):
            for k, values in data["labels"].items():
                if (
                    k in lib.rows
                    and isinstance(values, list)
                    and len(values) == 2
                    and all(v in LABELS for v in values)
                ):
                    labels[k] = tuple(values)
    except (OSError, KeyError, AttributeError, TypeError, ValueError):
        labels.clear()
    lib.ranking = {k: labels[k] for k in ids if k in labels}
    return dict(
        loaded=len(lib.ranking),
        missing=len(ids) - len(lib.ranking),
        read_s=monotonic() - tick,
    )


def build(lib):
    """Only this explicit command loads the classifier. Reuse it across both views."""
    path = paths.CACHE_DIR / STORE
    tick = monotonic()
    ids = sources(lib)
    key = binding(lib, ids)
    import torch
    from pymatgen.io.cif import CifWriter

    from physics.device import compute_device

    if str(compute_device()) != "cpu":
        raise ValueError("Use the registered CPU device")
    xb = assets.official_xbert()
    model = xb._load_model(assets.WEIGHTS, torch.device("cpu"))
    metrics = dict(requested=len(ids), cold_s=monotonic() - tick)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {k: [] for k in ids}
    with TemporaryDirectory(dir=path.parent) as folder:
        for index, name in enumerate(VIEWS):
            files = {}
            tick = monotonic()
            for i, k in enumerate(ids):
                try:
                    c = lib.cell(k)
                    if index:
                        c = assets.analyzer(c).get_conventional_standard_structure()
                    dest = Path(folder) / f"{i}.cif"
                    CifWriter(c, significant_figures=10).write_file(dest)
                    files[k] = dest
                except (ValueError, RuntimeError, ArithmeticError, IndexError):
                    continue
            prepare = monotonic() - tick
            timing = Counter()

            def timed(key, fn, *, timing=timing):
                """记录本次操作的耗时。"""
                def measured(*args, **kwargs):
                    """汇总实测的离线分类开销。"""
                    t = monotonic()
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        timing[key] += monotonic() - t

                return measured

            tick = monotonic()
            with (
                patch.object(xb, "_load_model", return_value=model),
                patch.object(
                    xb.Structure,
                    "from_file",
                    staticmethod(timed("parse_s", xb.Structure.from_file)),
                ),
                patch.object(
                    xb.XBERTFeaturizer,
                    "structure_to_features",
                    timed("features_s", xb.XBERTFeaturizer.structure_to_features),
                ),
                patch.object(model, "forward", timed("forward_s", model.forward)),
            ):
                rows = assets.predict_cifs(list(files.values()), bool(index))
            elapsed = monotonic() - tick
            for (k, p), r in zip(files.items(), rows, strict=True):
                if Path(r["path"]) != p:
                    raise ValueError("Classifier output order changed")
                if r["status"] == "ok" and r["predicted_class"] in LABELS:
                    results[k].append(r["predicted_class"])
            metrics[name] = dict(
                timing,
                prepare_s=prepare,
                batch_s=elapsed,
                complete=sum(r["status"] == "ok" for r in rows),
            )
    labels = {k: pair for k, pair in results.items() if len(pair) == 2}
    if key != binding(lib, sources(lib)):
        raise ValueError("Ranking inputs changed during build")
    metrics.update(
        complete=len(labels),
        missing=len(ids) - len(labels),
        missing_rate=1 - len(labels) / max(len(ids), 1),
    )
    assets.save(path, dict(binding=key, labels=labels, metrics=metrics))
    return metrics
