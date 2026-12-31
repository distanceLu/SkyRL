"""Independent scheduling: real queue capacity, repeated hold, decoded version spans."""

import unittest
import tempfile
from unittest.mock import Mock
from pathlib import Path
from types import SimpleNamespace

from .trial import choose, Progress, validate_spans
from .replica import Replica


class PolicyTest(unittest.IsolatedAsyncioTestCase):
    def test_gates(self):
        self.assertEqual(choose("fixed", 4, True), (16, 4))
        self.assertEqual(choose("static", 0, False), (0, 0))
        self.assertEqual(choose("demand", 4, False), (0, 0))
        self.assertEqual(choose("demand", 3, True), (0, 0))
        self.assertEqual(choose("demand", 3, False), (16, 4))
        self.assertEqual(choose("demand", 2, True), (16, 4))
        with self.assertRaises(ValueError):
            choose("bad", 0, False)

    def test_progress(self):
        import json

        with tempfile.TemporaryDirectory() as f:
            path = Path(f) / "stages.jsonl"
            a = Progress(path)
            self.assertFalse(a.near())
            with path.open("w") as h:
                for ix in range(7):
                    print(json.dumps(dict(event="terminal", group_id="a", index=ix, reward=ix == 2)), file=h)
            self.assertTrue(a.near())
            self.assertTrue(a.near())
            with path.open("a") as h:
                print(json.dumps(dict(event="infrastructure", group_id="a", index=7)), file=h)
            self.assertFalse(a.near())
            with path.open("a") as h:
                print(json.dumps(dict(event="created", group_id="a", index=7)), file=h)
            self.assertTrue(a.near())
            with path.open("a") as h:
                print(json.dumps(dict(event="terminal", group_id="a", index=7, reward=0)), file=h)
            self.assertFalse(a.near())

    def test_contiguous_tags(self):
        v = [dict(start=0, end=4, version="2"), dict(start=4, end=9, version="3")]
        self.assertEqual(validate_spans(v, 9), [[0, 4, 2], [4, 9, 3]])
        for bad in [
            [],
            None,
            v[:1],
            [v[0], dict(v[1], start=3)],
            [v[0], dict(v[1], version="0")],
            [v[0], dict(v[1], start=5)],
        ]:
            with self.assertRaises(ValueError):
                validate_spans(bad, 9)

    async def test_skips_before_full_refresh(self):
        r = object.__new__(Replica)
        r.primary = SimpleNamespace(weight_version=2)
        r.sleeping = True
        r.version = 1
        r.record = Mock()
        for i in range(2, 6):
            r.primary.weight_version = i
            r.hold(i)
            self.assertEqual(r.version, 1)
            self.assertEqual(r.held_version, i)
            with self.assertRaises(RuntimeError):
                await r.bind(i)
            with self.assertRaises(RuntimeError):
                r.hold(i)
        r.primary.weight_version = 7
        with self.assertRaises(RuntimeError):
            r.check_reload(7)
        with self.assertRaises(RuntimeError):
            r.hold(7)
        r.primary.weight_version = 6
        r.check_reload(6)
        r.sleeping = False
        with self.assertRaises(RuntimeError):
            r.check_reload(6)

    async def test_tagged_resume_and_generation(self):
        import os, json
        from unittest.mock import patch, AsyncMock
        from .tagged import tag_client
        from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteInferenceClient

        base = RemoteInferenceClient(
            proxy_url="http://localhost", server_urls=["http://localhost"], data_parallel_size=1
        )
        client = tag_client(base)
        events = []

        async def control(endpoint, **kw):
            events.append((endpoint, kw.get("json")))
            return {}

        client._call_all_servers = control
        await client.resume_generation()
        self.assertEqual(events, [("/update_weight_version", {"new_version": "1"}), ("/resume", None)])
        client.increment_weight_version()
        with tempfile.TemporaryDirectory() as path, patch.dict(os.environ, SWE_RUN=path):
            raw = client._get_generate_client()
            raw._post = AsyncMock(
                return_value={
                    "choices": [
                        dict(
                            token_ids=[1, 2],
                            finish_reason="length",
                            logprobs={"content": [{"logprob": -0.4}, {"logprob": -0.6}]},
                            weight_versions=[dict(version="1", start=0, end=1), dict(version="2", start=1, end=2)],
                        )
                    ]
                }
            )
            result = await client._generate_single([11], {}, "s1", "model")
            self.assertEqual(result["response_ids"], [1, 2])
            self.assertEqual(json.loads((Path(path) / "versions.jsonl").read_text())["spans"], [[0, 1, 1], [1, 2, 2]])
