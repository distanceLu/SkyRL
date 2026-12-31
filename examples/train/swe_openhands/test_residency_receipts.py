"""The HTTP client's status wrapper must not hide either TP worker."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from . import residency


class TestReceipts(unittest.IsolatedAsyncioTestCase):
    async def test_status_wrapped_payload(self):
        copies = {"results": [{"n": 291, "digest": d, "version": 2} for d in ("left", "right")]}
        responses = {k: {"status": 200, "body": copies} for k in ("first", "second")}
        client = SimpleNamespace(weight_version=1, _call_all_servers=AsyncMock(return_value=responses))
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(residency, "root", return_value=Path(root)),
            patch.dict(os.environ, SWE_AUDIT="1"),
        ):
            await residency.before_resume(client)
            row = json.loads((Path(root) / "residency.jsonl").read_text())
            self.assertEqual(row["digests"], ["left", "right"])
            self.assertEqual(len(row["replies"]), 4)
            self.assertEqual(row["version"], 2)
            responses["second"] = {"status": 200, "body": {"results": []}}
            with self.assertRaisesRegex(RuntimeError, "Missing TP workers"):
                await residency.before_resume(client)
