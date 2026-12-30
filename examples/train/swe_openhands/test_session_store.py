import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .episode import isolate_session_store


class TestSessionStore(unittest.TestCase):
    def test_agent_and_verifier_store_are_local(self):
        api = SimpleNamespace(create_runtime=lambda config, **kw: (config.file_store_path, kw["sid"]))
        with tempfile.TemporaryDirectory() as folder:
            isolate_session_store(api, folder)
            for role in ("agent", "evaluator"):
                path, sid = api.create_runtime(SimpleNamespace(file_store_path="/tmp/default"), sid=role)
                self.assertEqual(Path(path), Path(folder) / "openhands")
                self.assertEqual(sid, role)
                self.assertEqual(Path(path).stat().st_mode & 0o777, 0o700)
