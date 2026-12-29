import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from skyrl.train import fully_async_trainer as native
from . import images, bridge
from .episode import verifier_failure


class TestInfrastructure(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.root = self.run / "images"
        self.root.mkdir()
        env = patch.dict(os.environ, SWE_RUN=tmp.name, SWE_IMAGES=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    async def test_retry(self):
        with patch.object(images, "build", side_effect=[OSError(), OSError(), OSError(), None]) as build, \
                patch("time.sleep") as sleep:
            images.prepare("bad", self.root)
        self.assertEqual(build.call_count, 4)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 15, 45])
        self.assertFalse(list(self.root.glob("*.error")))

    async def test_replace_group(self):
        with patch.object(images, "build", side_effect=RuntimeError("DNS failure")) as build, patch("time.sleep"):
            images.prepare("bad", self.root)
        self.assertEqual(build.call_count, 4)
        self.assertEqual(len((self.run / "image_failures.jsonl").read_text().splitlines()), 4)
        (self.root / (images.key("good") + ".ready")).write_text("tag")
        trainer = object.__new__(native.FullyAsyncRayPPOTrainer)
        trainer.sample_full_batch = True
        trainer.cfg = Mock()
        trainer.global_step = 1
        trainer.async_train_dataloader = loader = AsyncMock()
        loader.get_next_non_consumed_data.side_effect = [["bad"], ["good"], None]
        trainer._staleness_manager = manager = native._AsyncStalenessManager(1, 1, 0)
        trainer.generator = generator = bridge.OpenHandsGenerator(None, None)
        generator.episode = AsyncMock(return_value=([([1], [2], [-0.2], "stop")], {"reward": 0}, 1))

        def prepare(items, *args):
            uid = items[0]
            return dict(env_extras=[dict(instance=dict(instance_id=uid))] * 8, prompts=[uid] * 8,
                        batch_metadata=SimpleNamespace(global_step=1), sampling_params={},
                        trajectory_ids=list(range(8))), [uid] * 8

        queue, failure = asyncio.Queue(), Mock()
        with patch.object(native, "prepare_generator_input", prepare), patch.object(native, "get_sampling_params_for_backend"):
            await asyncio.wait_for(trainer._run_generate_for_a_group_loop(queue, failure), 5)
        failure.record.assert_not_called()
        self.assertEqual(manager._stat.rejected, 1)
        self.assertEqual(manager._stat.accepted, 1)
        await manager.notify_capacity_change(2)
        await manager.validate_state_at_epoch_end(2)
        loader.mark_filtered_uids.assert_awaited_once_with(["bad"])
        self.assertEqual(queue.qsize(), 1)
        self.assertEqual(queue.get_nowait().uid, "good")
        self.assertEqual(generator.episode.await_count, 8)
        self.assertEqual(len((self.run / "episodes.jsonl").read_text().splitlines()), 8)
        skip = json.loads((self.run / "infra_failures.jsonl").read_text())
        self.assertIn("DNS failure", skip["reasons"][0])
        self.assertNotIn("reward", skip)

    async def test_invalid_sibling(self):
        generator = bridge.OpenHandsGenerator(None, None)
        batch = dict(env_extras=[dict(instance=dict(instance_id="test"))] * 2,
                     sampling_params={}, batch_metadata=SimpleNamespace(global_step=1))
        with patch.object(bridge, "request_image", return_value="tag"):
            generator.episode = AsyncMock(side_effect=[([], {"reward": 1}, 1), images.InfrastructureError("lost")])
            with self.assertRaises(native.SkipGenerationGroup):
                await generator.generate(batch)
            self.assertFalse((self.run / "episodes.jsonl").exists())
            generator.episode = AsyncMock(side_effect=ValueError("bug"))
            with self.assertRaises(ExceptionGroup):
                await generator.generate(batch)

    def test_verification(self):
        def check(**fields):
            return verifier_failure(fields, "APPLY_FAIL", False)

        self.assertTrue(check(error="Failed to cd to /workspace"))
        self.assertTrue(check(git_patch="x", resolved=False))
        self.assertTrue(check(git_patch="x", eval_error="Runtime unavailable"))
        self.assertIsNone(check(git_patch="x", eval_error="Instance x, trajectory 0 APPLY_FAIL:"))
        self.assertIsNone(check(git_patch=""))
        self.assertIsNone(verifier_failure(dict(git_patch="x", resolved=False), "APPLY_FAIL", True))
        for error in ("AgentStuckInLoopError", "RuntimeError: Agent reached maximum iteration"):
            self.assertIsNone(check(error=error, state=SimpleNamespace(last_error=error)))
