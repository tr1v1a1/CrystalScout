"""One fresh process per interrupted stage, before ordered batch settlement."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryFile
from weakref import finalize

from physics.assets import read, save
from physics.structures import structure_digest
from physics.worker_pool import PersistentPhysicsPool


# ===========================================================
#                      Memory Retry State
# ===========================================================
class _Activation:
    """Autograd may read a tensor multiple times or release it unused."""

    def __init__(self, folder):
        """Initialize _Activation state and dependencies."""
        self.file = TemporaryFile(dir=folder, buffering=0)
        finalize(self, self.file.close)


@contextmanager
def saved_tensors(folder):
    """Spill large contiguous CPU activations losslessly during generation only."""
    import torch

    counts = dict(packed=0, restored=0)

    def pack(t):
        """将输入打包成可传输的请求。"""
        if (
            t.device.type != "cpu"
            or t.layout != torch.strided
            or not t.is_contiguous()
            or t.numel() * t.element_size() < 1024**2
            or t.is_conj()
            or t.is_neg()
            or t.dtype not in (torch.float32, torch.float64, torch.int64, torch.int32)
        ):
            return t.detach()
        raw = memoryview(t.detach().numpy()).cast("B")
        activation = _Activation(folder)
        if activation.file.write(raw) != len(raw):
            raise OSError("Short activation write")
        counts["packed"] += 1
        return activation, t.shape, t.stride(), t.dtype, len(raw)

    def unpack(item):
        """恢复打包前的任务数据。"""
        if isinstance(item, torch.Tensor):
            return item
        activation, shape, stride, dtype, size = item
        t = torch.empty_strided(shape, stride, dtype=dtype, device="cpu")
        activation.file.seek(0)
        if activation.file.readinto(memoryview(t.numpy()).cast("B")) != size:
            raise OSError("Short activation read")
        counts["restored"] += 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
    save(folder / "storage.json", counts)


def _stage(job, result):
    """确定当前评估阶段。"""
    row, src = job["row"], Path(job["folder"])
    if "failure" in result:
        if (
            result["failure"] != "memory"
            or result.get("attempts") != 1
            or not (src / "formal_started.json").is_file()
            or any(
                (src / name).exists()
                for name in (
                    "generation_relax.json",
                    "input.json",
                    "official",
                    "process.json",
                )
            )
        ):
            return None
        return "generation"
    if (
        result.get("candidate_id") != row["candidate_id"]
        or result.get("status") != "resource_quarantined"
        or result.get("official_path") != str(src / "official" / "outcome.json")
    ):
        return None
    outcome = read(result["official_path"])
    if (
        outcome.get("status") == result["status"]
        and outcome.get("reason") == "memory"
        and outcome.get("graphs") == 0
        and outcome.get("official_timeout") is False
        and result.get("relaxation", {}).get("converged") is True
    ):
        return "v5"


def recover_memory(job, result, pool):
    """Keep the first receipts intact. Never reissue a decision or a completed stage."""
    original = Path(job["folder"])
    for stage in ("generation", "v5"):
        if _stage(job, result) != stage:
            continue
        row, src = job["row"], Path(job["folder"])
        if (
            Path(row["raw_path"]) != src / "raw.json"
            or structure_digest(read(src / "raw.json")) != row["edited_sha256"]
            or read(src / "formal_started.json")["edited_sha256"]
            != row["edited_sha256"]
            or read(src / "prescreen.json") != row["prescreen"]
        ):
            raise ValueError("Unbound interrupted candidate")
        files = ["raw.json", "prescreen.json"]
        if stage == "v5":
            if (
                result["input_path"] != str(src / "input.json")
                or result["input_sha256"] != structure_digest(read(src / "input.json"))
                or read(src / "generation_relax.json") != result["relaxation"]
                or read(src / "process.json") != result
            ):
                raise ValueError("Unbound V5 input")
            files.extend(("formal_started.json", "generation_relax.json", "input.json"))
        dst = original / ("retry_" + stage)
        dst.mkdir()  # Exclusive. A failed recovery must remain inspectable.
        save(dst / "interruption.json", result)
        for name in files:
            copyfile(src / name, dst / name)
        job = dict(
            row=dict(row, raw_path=str(dst / "raw.json")),
            folder=str(dst),
            offload_generation=stage == "generation",
        )
        with PersistentPhysicsPool(
            dst, pool.reference, pool.policy, workers=1, isolated=True,
            no_gap_model=True,
        ) as fresh:
            [result] = fresh.map("candidate", [job])
        save(dst / "response.json", result)
        if "failure" in result:
            # Settle this attempt in its own directory. The original V5 receipt
            # may already exist and must never be replaced by a retry failure.
            return dict(result, retry_folder=str(dst), retry_stage=stage)
        if (
            result.get("candidate_id") != row["candidate_id"]
            or result.get("raw_path") != job["row"]["raw_path"]
            or read(dst / "process.json") != result
            or any(
                (dst / name).read_bytes() != (src / name).read_bytes() for name in files
            )
        ):
            raise ValueError("Changed candidate during memory recovery")
    return result
