import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from .single_case import prepare_image, select_instance, trace_turn


class TestPilot(unittest.TestCase):
    def test_read_only_selection(self):
        source = [{"instance": {"instance_id": "test__task-1", "patch": "not for the agent"}, "prompt": []}]

        class Frame:
            def __getitem__(self, key):
                return [row[key] for row in source] if isinstance(key, str) else source[key]

        dataset = SimpleNamespace(dataframe=Frame())
        with self.assertRaises(ValueError):
            select_instance(dataset, "missing")
        self.assertEqual(select_instance(dataset, "test__task-1").dataframe[0]["instance"]["patch"], "")
        self.assertEqual(source[0]["instance"]["patch"], "not for the agent")

    def test_bound_image_and_turns(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            receipt = root / "receipt.json"
            receipt.write_text(json.dumps(dict(instance_id="task", tag="xingyaoww/runtime:test", image_id="id")))
            for key, digest in [("other", "id"), ("task", "wrong")]:
                with self.assertRaises(ValueError):
                    prepare_image(d, key, receipt, digest)
            prepare_image(d, "task", receipt, "id")
            self.assertEqual(len(list(root.glob("*.ready"))), 1)
            for probs in ([], [float("nan")], [-1.0, -1.0]):
                with self.assertRaises(ValueError):
                    trace_turn(d, "abc", 1, 1, [1], [2], probs, 1.0, 2.0)
            trace_turn(d, "abc", 1, 1, [1], [2], [-0.1], 1.0, 2.0)
            result = json.loads((root / "turns.jsonl").read_text())
            self.assertEqual(result["response_logprobs"], result["response_tokens"])
            self.assertNotIn("prompt", result)
