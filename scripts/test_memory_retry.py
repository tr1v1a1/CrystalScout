"""Recovery is restricted to two verifiable memory interruption points."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import _runtime as _runtime
from arch_v2.assets import read, save
from arch_v2.runtime.memory_retry import recover_memory, saved_tensors
from structure_utils import structure_digest


# ===========================================================
#                      Memory Retry Tests
# ===========================================================
class MemoryRetry(unittest.TestCase):
    """Exercise memory retry behavior in isolation."""
    def setUp(self):
        """为当前用例准备独立的测试环境。"""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        raw = {"sites": [1, 2]}
        row = dict(
            candidate_id="D000058",
            raw_path=str(self.root / "raw.json"),
            edited_sha256=structure_digest(raw),
            prescale=0.975,
            prescreen={"id": "D000058"},
        )
        save(self.root / "raw.json", raw)
        save(self.root / "prescreen.json", row["prescreen"])
        save(
            self.root / "formal_started.json", dict(edited_sha256=row["edited_sha256"])
        )
        self.job = dict(row=row, folder=str(self.root))
        self.pool = SimpleNamespace(reference="ref", policy={"wall_s": 150})
        self.hard = dict(failure="memory", attempts=1)
        mock = patch("arch_v2.runtime.memory_retry.PersistentPhysicsPool")
        self.fresh = mock.start()
        self.addCleanup(mock.stop)
        self.issue = self.fresh.return_value.__enter__.return_value.map

    def receipt(self, job, reason="memory", graphs=0, timeout=False):
        """构造任务回执。"""
        folder = Path(job["folder"])
        if not (folder / "input.json").exists():
            save(folder / "input.json", {"final": 2})
            save(
                folder / "formal_started.json",
                dict(edited_sha256=job["row"]["edited_sha256"]),
            )
            save(folder / "generation_relax.json", dict(converged=True))
        (folder / "official").mkdir()
        path = folder / "official" / "outcome.json"
        status = "resource_quarantined" if reason else "pass"
        save(
            path,
            dict(reason=reason, graphs=graphs, official_timeout=timeout, status=status),
        )
        r = dict(
            job["row"],
            status=status,
            official_path=str(path),
            input_path=str(folder / "input.json"),
            relaxation=read(folder / "generation_relax.json"),
            input_sha256=structure_digest(read(folder / "input.json")),
        )
        save(folder / "process.json", r)
        return r

    def test_generation_then_v5_keep_identity_and_receipts(self):
        """Check generation then V5 keep identity and receipts."""
        seen = []

        def replay(kind, jobs):
            """重放已记录的评估。"""
            self.assertEqual(kind, "candidate")
            [job] = jobs
            folder = Path(job["folder"])
            self.assertEqual(job["row"]["candidate_id"], "D000058")
            self.assertEqual(job["row"]["prescale"], 0.975)
            self.assertEqual(
                (folder / "raw.json").read_bytes(),
                (self.root / "raw.json").read_bytes(),
            )
            seen.append((job["offload_generation"], (folder / "input.json").exists()))
            return [self.receipt(job, "memory" if len(seen) == 1 else None)]

        self.issue.side_effect = replay
        self.pool.no_gap_model = True
        out = recover_memory(self.job, self.hard, self.pool)
        self.assertEqual(seen, [(True, False), (False, True)])
        self.assertEqual(out["status"], "pass")
        for call in self.fresh.call_args_list:
            self.assertEqual(call.kwargs, dict(workers=1, isolated=True, no_gap_model=True))
        self.assertEqual(
            read(self.root / "retry_generation" / "interruption.json"), self.hard
        )
        self.assertEqual(
            read(self.root / "retry_generation" / "process.json")["status"],
            "resource_quarantined",
        )

    def test_quarantine_is_bounded_and_original_is_untouched(self):
        """Check quarantine is bounded and original is untouched."""
        original = self.receipt(self.job)
        self.issue.side_effect = lambda kind, jobs: [self.receipt(jobs[0])]
        out = recover_memory(self.job, original, self.pool)
        self.assertEqual(out["status"], "resource_quarantined")
        self.assertEqual(read(self.root / "process.json"), original)
        self.assertEqual(self.issue.call_count, 1)
        with self.assertRaises(FileExistsError):
            recover_memory(self.job, original, self.pool)
        self.assertEqual(self.issue.call_count, 1)

    def test_dont_retry_other_failures_or_ambiguous_generation(self):
        """Check dont retry other failures or ambiguous generation."""
        for why in ("wall", "worker_crash", "infrastructure_fault"):
            value = dict(failure=why, attempts=1)
            self.assertIs(recover_memory(self.job, value, self.pool), value)
        save(self.root / "input.json", {})
        self.assertIs(recover_memory(self.job, self.hard, self.pool), self.hard)
        self.issue.assert_not_called()

    def test_missing_start_receipt_cannot_authorize_retry(self):
        """Check missing start receipt cannot authorize retry."""
        with TemporaryDirectory() as folder:
            job = dict(self.job, folder=folder)
            self.assertIs(recover_memory(job, self.hard, self.pool), self.hard)
        self.issue.assert_not_called()

    def test_failed_recovery_keeps_original_receipts(self):
        """Check failed recovery keeps original receipts."""
        original = self.receipt(self.job)
        self.issue.return_value = [self.hard]
        out = recover_memory(self.job, original, self.pool)
        self.assertEqual(out["retry_stage"], "v5")
        self.assertEqual(Path(out["retry_folder"]), self.root / "retry_v5")
        self.assertEqual(read(self.root / "process.json"), original)
        self.assertEqual(read(self.root / "retry_v5" / "response.json"), self.hard)
        self.issue.assert_called_once()

    def test_other_official_outcomes_keep_their_status(self):
        """Check other official outcomes keep their status."""
        r = self.receipt(self.job)
        for reason, graphs, timeout in (
            ("memory", 1, False),
            ("memory", 0, True),
            ("collapse", 3, False),
            ("wall", 0, True),
        ):
            save(
                Path(r["official_path"]),
                dict(
                    reason=reason,
                    graphs=graphs,
                    official_timeout=timeout,
                    status=r["status"],
                ),
            )
            self.assertIs(recover_memory(self.job, r, self.pool), r)
        self.issue.assert_not_called()

    def test_reject_changed_identity(self):
        """Check reject changed identity."""
        r = self.receipt(self.job)
        wrong = dict(r, candidate_id="D000059")
        self.assertIs(recover_memory(self.job, wrong, self.pool), wrong)
        save(self.root / "input.json", {"final": 3})
        with self.assertRaises(ValueError):
            recover_memory(self.job, r, self.pool)
        self.issue.assert_not_called()

    def test_spilled_gradient(self):
        """Check spilled gradient."""
        import torch

        x = torch.arange(512**2, dtype=torch.float32, requires_grad=True)
        (ref,) = torch.autograd.grad(x.sin().sum(), x)
        with saved_tensors(self.root):
            (recovered,) = torch.autograd.grad(x.sin().sum(), x)
        self.assertEqual(ref.numpy().tobytes(), recovered.numpy().tobytes())
        self.assertGreater(read(self.root / "storage.json")["restored"], 0)


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    unittest.main()
