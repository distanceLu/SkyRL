"""Tests for the bounded multi-task SWE experiment."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .panel import load_panel, prepare_panel, select_panel, trace_stage


class TestPanel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = self.root / "tasks.txt"
        self.task.write_text("a__b-2\na__b-1\n")
        self.dest = self.root / "images"
        self.dest.mkdir()
        self.run = self.root / "run"
        self.run.mkdir()
        self.ids = ["a__b-2", "a__b-1"]
        self.tags = []
        for i, uid in enumerate(self.ids):
            receipt = dict(instance_id=uid, tag=f"xingyaoww/runtime:task-{i}", image_id="sha256:" + str(i) * 64)
            (self.root / (uid + ".image.json")).write_text(json.dumps(receipt))
            self.tags.append(receipt)

    def test_read_and_select(self):
        self.assertEqual(load_panel(self.task), self.ids)
        rows = [
            {"instance": {"instance_id": name, "patch": "private", "test_patch": "test"}}
            for name in ("a__b-1", "other", "a__b-2")
        ]

        class Frame:
            def __getitem__(self, key):
                return [r[key] for r in rows] if isinstance(key, str) else rows[key]

        d = SimpleNamespace(dataframe=Frame())
        with self.assertRaises(ValueError):
            select_panel(d, ["nonexistent"])
        got = select_panel(d, self.ids)
        self.assertEqual([x["instance"]["instance_id"] for x in got.dataframe], self.ids)
        self.assertTrue(
            all(r["instance"]["patch"] == "" and r["instance"]["test_patch"] == "test" for r in got.dataframe)
        )
        self.assertTrue(all(r["instance"]["patch"] == "private" for r in rows))
        self.assertIs(got, d)

    def test_malformed_task_list(self):
        for raw in ("", "../a\n", "x\nx\n", "UID\nuid\n", "a b"):
            self.task.write_text(raw)
            with self.assertRaises(ValueError):
                load_panel(self.task)

    def test_validate_all_images_before_use(self):
        with patch("subprocess.check_output", side_effect=[self.tags[0]["image_id"], "mismatch"]):
            with self.assertRaises(ValueError):
                prepare_panel(self.task, self.dest, self.run)
        self.assertFalse(list(self.dest.glob("*.ready")))
        with patch("subprocess.check_output", side_effect=[x["image_id"] for x in self.tags]):
            prepare_panel(self.task, self.dest, self.run)
        self.assertEqual(len(list(self.dest.glob("*.ready"))), 2)
        self.assertEqual(json.loads((self.run / "panel.json").read_text())["tasks"], self.ids)
        with self.assertRaises(FileExistsError):
            prepare_panel(self.task, self.dest, self.run)

    def test_stage_contains_only_timings_and_identity(self):
        trace_stage(self.run, "created", "abc", "g", "a__b-1", 7, 1)
        trace_stage(
            self.run,
            "terminal",
            "abc",
            "g",
            "a__b-1",
            7,
            1,
            {"reward": 1, "patch_bytes": 12, "verify_s": 3.0, "error": "private"},
        )
        a, b = [json.loads(x) for x in (self.run / "stages.jsonl").read_text().splitlines()]
        self.assertEqual((a["index"], b["group_id"], b["reward"]), (7, "g", 1))
        self.assertNotIn("error", b)
        self.assertGreaterEqual(b["time"], a["time"])
