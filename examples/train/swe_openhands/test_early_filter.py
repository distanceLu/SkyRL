import asyncio
import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, Mock, call, patch

from skyrl.train import fully_async_trainer as native
from skyrl.train.config import SkyRLTrainConfig

from .bridge import flatten
from .main import TimedTrainer


class TestEarlyFilter(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, outcomes, capacity):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, SWE_RUN=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        trainer = object.__new__(TimedTrainer)
        trainer.cfg = SkyRLTrainConfig.from_cli_overrides([
            "generator.n_samples_per_prompt=8", "trainer.algorithm.zero_variance_filter=true",
            "trainer.fully_async.sample_full_batch=true",
        ])
        trainer.global_step = 1
        trainer.sample_full_batch = True
        trainer.mini_batch_size = 1
        trainer.all_timings = {}
        trainer.all_metrics = {}
        trainer._phase_gauge = Mock()
        trainer._phase_gauge.timed_phase.side_effect = lambda *a: nullcontext()
        loader = trainer.async_train_dataloader = AsyncMock()
        loader.get_next_non_consumed_data.side_effect = [[str(i)] for i in range(len(outcomes))] + [None]
        manager = trainer._staleness_manager = native._AsyncStalenessManager(1, 1, capacity - 1)
        trainer.generator = Mock()

        async def generate(batch):
            successes = outcomes[int(batch["prompts"][0])]
            turns = [([1], [2, 3], [-.2, -.5], "stop")]
            return flatten([(turns, int(i < successes), 1) for i in range(8)], list(range(8)))

        trainer.generator.generate = generate
        queue = asyncio.Queue(maxsize=capacity)
        failure = Mock()
        with patch.object(native, "prepare_generator_input", lambda items, *a: ({"prompts": items}, items)), \
                patch.object(native, "get_sampling_params_for_backend"):
            await asyncio.wait_for(trainer._run_generate_for_a_group_loop(queue, failure), 5)
        failure.record.assert_not_called()
        self.assertEqual(queue.qsize(), sum(0 < s < 8 for s in outcomes))
        self.assertEqual(manager._stat.running, 0)
        self.assertEqual(manager._stat.rejected, 0)
        self.assertEqual(manager._stat.filtered, len(outcomes) - queue.qsize())
        self.assertEqual(manager._stat.accepted, queue.qsize())
        self.assertEqual(loader.mark_filtered_uids.await_args_list,
                         [call([str(i)]) for i, s in enumerate(outcomes) if s in (0, 8)])
        done = asyncio.Event()
        done.set()
        return trainer, (queue, done, failure), Path(tmp.name) / "batches.jsonl"

    async def test_one_slot_no_consumer(self):
        t, args, log = await self.exercise([0, 8, 0, 2], 1)
        kept, dropped, exhausted = await t._collect_generation_mini_batch(*args)
        self.assertFalse(exhausted)
        self.assertEqual([g.uid for g in kept], ["3"])
        self.assertEqual(dropped, [])
        self.assertEqual(t._num_dropped_groups(dropped), 3)
        t.postprocess_generator_output(kept[0].generator_output, ["3"] * 8)
        self.assertEqual(t.all_metrics["reward/avg_raw_reward"], 10 / 32)
        self.assertEqual(t.all_metrics["reward/avg_pass_at_8"], .5)
        self.assertEqual(t.all_metrics["swe_kept/episode_reward_mean"], .25)
        self.assertEqual(t.all_metrics["swe/episode_reward_mean"], 10 / 32)
        self.assertEqual(t._batch["selection"]["discarded_tokens"], 48)
        await t._staleness_manager.notify_capacity_change(2)
        await t._staleness_manager.validate_state_at_epoch_end(2)

    async def test_prefetch_while_training_and_epoch_tail(self):
        t, args, log = await self.exercise([0, 2, 8, 1, 0], 3)
        for size in (2, 2, 1):
            _, _, exhausted = await t._collect_generation_mini_batch(*args)
            row = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(row["selection"]["episodes"], size * 8)
            self.assertEqual(exhausted, size == 1)
            if not exhausted:
                t.global_step += 1
                await t._staleness_manager.notify_capacity_change(t.global_step)
        self.assertEqual(row["event"], "epoch_exhausted")
        self.assertFalse(t._decisions)
        await t._staleness_manager.validate_state_at_epoch_end(3)

    async def test_zero_usable_groups(self):
        t, args, log = await self.exercise([0, 8, 0], 1)
        self.assertEqual(await t._collect_generation_mini_batch(*args), ([], [], True))
        self.assertEqual(t._batch, None)
        self.assertEqual(json.loads(log.read_text().splitlines()[-1])["selection"]["episodes"], 24)
        await t._staleness_manager.validate_state_at_epoch_end(1)

