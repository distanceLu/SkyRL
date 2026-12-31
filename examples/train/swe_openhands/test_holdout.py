"""Independence and policy-version checks for the held-out SWE evaluation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import episode, tagged
from .panel import load_panel


class HeldOutTest(unittest.TestCase):
    def test_agent_never_sees_grading_fields(self):
        row = dict(
            instance_id="repo__bug-1",
            problem_statement="problem",
            patch="fix",
            test_patch="test",
            hints_text="answer",
            PASS_TO_PASS='["a"]',
            FAIL_TO_PASS='["b"]',
            base_commit="a" * 40,
        )
        agent, grader = episode.holdout_views(row)
        self.assertEqual(agent["problem_statement"], "problem")
        self.assertNotIn("fix", json.dumps([agent, grader]))
        for field in ("test_patch", "hints_text", "PASS_TO_PASS", "FAIL_TO_PASS"):
            self.assertFalse(agent.get(field))
        self.assertEqual(grader["test_patch"], "test")
        self.assertEqual(grader["FAIL_TO_PASS"], ["b"])
        self.assertEqual(grader["PASS_TO_PASS"], ["a"])
        self.assertEqual(row["patch"], "fix")

    def test_holdout_rejects_overlap_and_missing_cases(self):
        from .holdout import verified_rows

        with TemporaryDirectory() as root:
            p = Path(root)
            ids = ["task-" + str(i) for i in range(23)]
            (p / "tasks").write_text("\n".join(ids))
            rows = [dict(instance_id=k, patch="answer", base_commit="a" * 40) for k in ids]
            chosen = verified_rows(rows, load_panel(p / "tasks"), ["train"])
            self.assertEqual(len(chosen), 23)
            self.assertTrue(all(r["patch"] == "" for r in chosen))
            with self.assertRaises(ValueError):
                verified_rows(rows, ids, ["task-2"])
            with self.assertRaises(ValueError):
                verified_rows(rows[:-1], ids, ["other"])

    def test_held_out_report_requires_scoring_evidence(self):
        self.assertFalse(episode.evidence({"resolved": False, "patch_successfully_applied": False}, True))
        self.assertFalse(episode.evidence({"resolved": True}, True))
        self.assertTrue(
            episode.evidence(
                {"resolved": True, "patch_successfully_applied": True, "tests_status": {"FAIL_TO_PASS": {}}}, True
            )
        )
        self.assertTrue(episode.evidence({"resolved": False}, False))


class FinalVersionTest(unittest.IsolatedAsyncioTestCase):
    async def test_reject_foreign_version(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
            RemoteGenerateClient,
        )

        with TemporaryDirectory() as root, patch.dict("os.environ", SWE_RUN=root):
            raw = tagged.TaggedGenerateClient(proxy_url="http://localhost")
            raw.log_dir = Path(root) / "validation"
            raw.log_dir.mkdir()
            raw.required_version = 9
            r = SimpleNamespace(
                response_ids=[1, 2],
                response_logprobs=[-0.3, -0.5],
                raw_response={"choices": [{"weight_versions": [dict(start=0, end=2, version="8")]}]},
            )
            with patch.object(RemoteGenerateClient, "generate", AsyncMock(return_value=r)):
                with self.assertRaises(RuntimeError):
                    await raw.generate(session_id="foo")
                r.raw_response["choices"][0]["weight_versions"][0]["version"] = "9"
                await raw.generate(session_id="foo")
            self.assertFalse((Path(root) / "versions.jsonl").exists())
            self.assertEqual(json.loads((raw.log_dir / "versions.jsonl").read_text())["spans"], [[0, 2, 9]])


class BalanceHeldout(unittest.TestCase):
    def test_balances_both_tp2_engines_before_a_retry(self):
        from .holdout import route

        ids = ["case-" + str(i) for i in range(23)]
        self.assertEqual([route(k, ids, 2) for k in ids], [0, 1] * 11 + [0])
        self.assertEqual(route("case-15", ids, 2), 1)
        self.assertEqual(route("case-15", ids, 1), 0)
        with self.assertRaises(ValueError):
            route("missing", ids, 2)
