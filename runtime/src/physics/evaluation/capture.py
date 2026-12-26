"""只观察原版V5的返回值：保存真正参与本次评分的末态，不增加弛豫。"""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import math
import re
import time
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from physics.structures import fingerprint, save_structure, write_json


# ===========================================================
#                       Optimizer Trace
# ===========================================================
def optimizer_trace(path):
    """Read actual original FIRE steps and final cell-filter generalized force from stdout."""
    values = re.findall(
        r"^FIRE:\s+(\d+)\s+\S+\s+([-+\d.eE]+)\s+([-+\d.eE]+)", path.read_text(), re.M
    )
    if not values or [int(v[0]) for v in values] != list(range(int(values[-1][0]) + 1)):
        raise ValueError("Missing or nonsequential original FIRE trace")
    return {"steps": int(values[-1][0]), "filtered_fmax": float(values[-1][2])}


def native(value):
    """Convert NumPy containers at the evidence boundary, preserving original report values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [native(v) for v in value]
    return value


# ===========================================================
#                       Captured Oracle
# ===========================================================
class CapturedOracle:
    """Transparent observer: delegate each input once to the original serial scientific API."""

    def __init__(self, original, entries, directory, cells):
        """Keep the actual oracle and ordered input identities; initialize an empty capture."""
        self.original = original
        self.entries = entries
        self.directory = directory
        # Check for mutation or reordering within this evaluator process.
        self.input_hashes = tuple(fingerprint(cell) for cell in cells)
        self.rows = []
        self.evaluations = []
        self.calls = 0

    def evaluate(self, structures):
        """Return the original objects unchanged; input-level logs retain missing results in place."""
        if self.calls or len(structures) != len(self.entries):
            raise ValueError("Oracle input/call identity changed")
        self.calls += 1
        for cell, entry, expected in zip(
            structures, self.entries, self.input_hashes, strict=True
        ):
            if fingerprint(cell) != expected:
                raise ValueError("Oracle input changed after deserialization")
            folder = self.directory / entry["candidate_id"]
            folder.mkdir(parents=True)
            write_json(
                folder / "started.json",
                {"input_sha256": entry["relaxed_sha256"], "relaxation_inputs": 1},
            )
            started = time.perf_counter()
            with (folder / "oracle.log").open("x") as log, redirect_stdout(
                log
            ), redirect_stderr(log):
                ev = self.original.evaluate([cell])[0]
            content = (folder / "oracle.log").read_text()
            print(content, flush=True)
            if any(
                s in content.lower()
                for s in [
                    "out of memory",
                    "cuda error",
                    "no such file",
                    "cublas",
                    "device-side assert",
                ]
            ):
                raise RuntimeError(
                    "Systemic scientific resource failure; inspect per-input oracle.log"
                )
            row = capture_result(entry, ev, cell, folder, time.perf_counter() - started)
            self.rows.append(row)
            self.evaluations.append(ev)
        return self.evaluations


def capture_result(entry, ev, cell, folder, seconds):
    """Persist actual V5 energies and geometry before running any additional static validation."""
    valid = bool(ev and ev.valid and math.isfinite(ev.e_hull_distance))
    row = {
        **entry,
        "id": entry["candidate_id"],
        "state_scope": "actual_original_V5_evaluation_final",
        "status": (
            "available" if valid and ev.structure_relaxed is not None else "unknown"
        ),
        "official_valid": valid,
        "official_hull_eV_per_atom": float(ev.e_hull_distance) if valid else None,
        "original_energy_eV_per_atom": float(ev.energy_relaxed) if valid else None,
        "relaxation_seconds": seconds,
        "relaxation_inputs": 1,
        "final": None,
        "optimizer": None,
        "topology": None,
    }
    if ev is not None and ev.structure_relaxed is not None:
        final = ev.structure_relaxed
        if final.composition != cell.composition:
            raise ValueError("Scientific output composition changed")
        row["final"] = save_structure(final, folder, "evaluation_final")
        try:
            row["optimizer"] = optimizer_trace(folder / "oracle.log")
        except ValueError:
            row["status"] = "unknown"
    write_json(folder / "capture.json", row)
    return row
