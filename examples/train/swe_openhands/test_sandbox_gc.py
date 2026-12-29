import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import sandbox_gc as gc


class TestSandboxGC(unittest.TestCase):
    def test_writer_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episode.log"
            with path.open("w") as log:
                self.assertFalse(gc.closed(path))
                log.write("still alive")
            self.assertTrue(gc.closed(path))
            self.assertFalse(gc.closed(path.with_name("missing")))

    def test_pressure_grace_and_ownership(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "ROOT", Path(tmp)), \
                patch.object(gc, "docker") as docker, patch.object(gc, "pressure") as pressure, \
                patch.object(gc.time, "monotonic") as clock:
            run = Path(tmp) / "runs" / "r1"
            run.mkdir(parents=True)
            path = run / ("a" * 32 + ".log")
            sessions = ["12345678-1234-1234-1234-123456789abc-" + c * 16 for c in "abc"]
            docker.return_value = "\n".join(f"{i} {state} openhands-runtime-{s}" for i, (state, s)
                                             in enumerate(zip(("running", "created", "running"), sessions)))
            g = gc.Collector()
            pressure.return_value = True
            clock.return_value = 0
            with path.open("w") as f:
                for sid in sessions[:2]:
                    f.write(f"remote_runtime.py:126 - [runtime session_id={sid} runtime_id=unknown] Starting remote runtime\n")
                f.flush()
                g.sweep(True)
                self.assertFalse(g.since)
            g.sweep(True)
            self.assertEqual(set(g.since), {"0", "1"})
            clock.return_value = 11
            pressure.return_value = False
            g.sweep(True)
            self.assertTrue(all(c.args[0] == "ps" for c in docker.call_args_list))
            pressure.return_value = True
            g.sweep(True)
            self.assertEqual([c.args for c in docker.call_args_list if c.args[0] != "ps"],
                             [("stop", "--timeout", "3", "0"), ("rm", "1")])
