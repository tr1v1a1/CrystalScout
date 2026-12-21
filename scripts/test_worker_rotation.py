"""Regression checks for rotating an exhausted worker between ordered jobs."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import _runtime as _runtime
from arch_v2 import memory_guard
from arch_v2.assets import read, save
from arch_v2.worker_pool import PersistentPhysicsPool, worker_limit


# ===========================================================
#                    Worker Rotation Tests
# ===========================================================
class WorkerRotation(unittest.TestCase):
    """Exercise worker rotation behavior in isolation."""
    @patch.dict("os.environ", MAX_WORKERS="2")
    def test_colab_worker_limit(self):
        """Check colab worker limit."""
        self.assertEqual(worker_limit(7), 2)
        self.assertEqual(worker_limit(1), 1)

    def test_peak_units(self):
        """Check peak units."""
        with patch.object(
            memory_guard.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=37)
        ):
            for platform, expected in (("darwin", 37), ("linux", 37 * 1024)):
                with patch.object(memory_guard.sys, "platform", platform):
                    self.assertEqual(memory_guard.peak_rss_bytes(), expected)

    def dispatch(self, kind, peaks, rotate=120):
        """向工作进程派发任务。"""
        with TemporaryDirectory() as tmp:
            pool = PersistentPhysicsPool(
                tmp, tmp, dict(soft_bytes=100, hard_bytes=200), workers=1, rotate=rotate
            )
            sent = []
            stopped = []
            values = [dict(status="resource_quarantined"), dict(status="pass")]

            def launch(slot):
                """启动指定的工作进程。"""
                pool.started += 1
                number = pool.started
                folder = pool.root / f"worker_{number:04d}"
                folder.mkdir()
                save(folder / "ready.json", {})
                proc = Mock()
                proc.poll.return_value = None
                proc.pid = number
                proc.returncode = 0

                def respond(line):
                    """模拟工作进程返回结果。"""
                    path = Path(line.strip())
                    req = read(path / "request.json")
                    sent.append((number, req["value"], req["retry"]))
                    idx = req["value"]
                    save(
                        path / "reply.json",
                        dict(job=path.name, value=values[idx], peak_rss_bytes=peaks[idx]),
                    )

                proc.stdin.write.side_effect = respond
                pool.slots[slot] = dict(proc=proc, dir=folder, count=0, job=None)

            pool.launch = launch
            pool.event = lambda slot, action, **kw: stopped.append(action)
            launch(0)
            self.assertEqual(pool.map(kind, [0, 1]), values)
            self.assertEqual([i[1:] for i in sent], [(0, 0), (1, 0)])
            return [i[0] for i in sent], stopped

    def test_peak_rotates_without_replaying_any_receipt(self):
        """Check peak rotates without replaying any receipt."""
        for kind in ("candidate", "screen"):
            for peak in (100, 101):
                with self.subTest(kind=kind, peak=peak):
                    self.assertEqual(
                        self.dispatch(kind, [peak, 90]), ([1, 2], ["memory_rotation"])
                    )

    def test_below_limit_preserves_worker_and_count_rotation(self):
        """Check below limit preserves worker and count rotation."""
        self.assertEqual(self.dispatch("candidate", [99, 99]), ([1, 1], []))
        self.assertEqual(self.dispatch("screen", [99, 99], rotate=1), ([1, 1], []))
        self.assertEqual(
            self.dispatch("candidate", [99, 99], rotate=1),
            ([1, 2], ["rotation", "rotation"]),
        )


# ===========================================================
#                      Script Entry Point
# ===========================================================
if __name__ == "__main__":
    unittest.main()
