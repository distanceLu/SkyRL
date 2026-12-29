"""CPU checks using the real SkyRL merge, GRPO collation and DP padding."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.generators.base import TrajectoryID

from .bridge import flatten
from .main import TimedTrainer


class TestBatchMetrics(unittest.IsolatedAsyncioTestCase):
    async def test_batch(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SWE_RUN=directory):
            trainer = object.__new__(TimedTrainer)
            trainer.cfg = SkyRLTrainConfig.from_cli_overrides([
                "trainer.train_batch_size=1", "trainer.policy_mini_batch_size=1",
                "generator.n_samples_per_prompt=2", "generator.step_wise_trajectories=false",
                "generator.merge_stepwise_output=false", "trainer.balance_dp_tokens=true",
            ])
            trainer.global_step = 1
            trainer.sample_full_batch = False
            trainer.dispatch = Mock()
            trainer.dispatch.get_lcm_dp_size.return_value = 2
            trainer.tokenizer = SimpleNamespace(pad_token_id=0)
            trainer.all_metrics = {}
            trainer.all_timings = {}
            trainer.instrument_dispatch()
            with patch.object(FullyAsyncRayPPOTrainer, "_collect_generation_mini_batch", return_value=None):
                await trainer._collect_generation_mini_batch()
            a = ([1], [2], [-0.5], "stop")
            b = ([1, 2, 3], [4], [-0.4], "stop")
            c = ([1, 2, 5], [6], [-0.6], "stop")
            rows = flatten([([a, b], 1, 1), ([a, c], 0, 1)], [TrajectoryID("x", i) for i in range(2)])
            output, ids = trainer.postprocess_generator_output(rows, ["x"] * 2)
            batch = trainer.convert_to_training_input(output, ids)
            self.assertEqual(batch.metadata["pad_size"], 0)
            log = Path(directory) / "batches.jsonl"
            record = json.loads(log.read_text())
            self.assertEqual(record["event"], "prepared")
            self.assertEqual(record["sequences_before_merge"], 4)
            self.assertEqual(record["sequences_after_merge"], 2)
            self.assertEqual(record["tokens_before_merge"], 12)
            self.assertEqual(record["train_tokens"], 8)
            self.assertEqual(record["loss_tokens"], 4)
            self.assertEqual(record["max_sequence_tokens"], 4)
            with patch.object(FullyAsyncRayPPOTrainer, "_execute_forward_pass", return_value=None):
                trainer._execute_forward_pass("ref")
                trainer._execute_forward_pass("policy")
            trainer.dispatch.forward_backward_from_staged("policy", [])
            trainer.dispatch.optim_step("policy")
            with patch.object(FullyAsyncRayPPOTrainer, "_fire"):
                trainer._fire("on_log", logs={"trainer/global_step": 1})
            last = json.loads(log.read_text().splitlines()[-1])
            self.assertEqual(last["event"], "completed")
            for key in ("ref_forward", "policy_forward", "policy_forward_backward", "policy_optimizer"):
                self.assertIn(key, last["timings_s"])

    async def test_failure_records_elapsed_without_optimizer(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SWE_RUN=directory):
            trainer = object.__new__(TimedTrainer)
            trainer.all_timings = {"wait_for_generation_buffer": 3.0}
            trainer.global_step = 1
            trainer.sample_full_batch = False
            trainer.dispatch = Mock()
            trainer.dispatch.forward_backward_from_staged.side_effect = MemoryError("oom")
            trainer.instrument_dispatch()

            async def fail():
                await trainer._collect_generation_mini_batch()
                trainer.dispatch.forward_backward_from_staged("policy", [])

            with patch.object(FullyAsyncRayPPOTrainer, "_collect_generation_mini_batch", return_value=None), \
                    patch.object(FullyAsyncRayPPOTrainer, "train", side_effect=fail):
                with self.assertRaises(MemoryError):
                    await trainer.train()
            record = json.loads((Path(directory) / "batches.jsonl").read_text())
            self.assertEqual(record["event"], "failed")
            self.assertEqual(record["error_type"], "MemoryError")
            self.assertIn("policy_forward_backward", record["timings_s"])
            self.assertNotIn("policy_optimizer", record["timings_s"])

    async def test_async_filter_and_refill(self):
        from contextlib import nullcontext
        from asyncio import Queue, Event

        def group(uid, successes):
            turns = [([1], [2], [-0.5], "stop"), ([1, 2, 3], [4], [-0.4], "stop")]
            rows = flatten([(turns, int(i < successes), 1) for i in range(8)],
                           [TrajectoryID(uid, i) for i in range(8)])
            return SimpleNamespace(uid=uid, generator_output=rows)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SWE_RUN=directory):
            trainer = object.__new__(TimedTrainer)
            trainer.cfg = SkyRLTrainConfig.from_cli_overrides([
                "generator.n_samples_per_prompt=8", "trainer.algorithm.zero_variance_filter=true",
                "trainer.fully_async.sample_full_batch=true",
            ])
            trainer.global_step = 1
            trainer.sample_full_batch = True
            trainer.mini_batch_size = 4
            trainer.all_metrics = {}
            trainer.all_timings = {}
            trainer._phase_gauge = Mock()
            trainer._phase_gauge.timed_phase.side_effect = lambda *a: nullcontext()
            trainer._staleness_manager = AsyncMock()
            trainer.async_train_dataloader = AsyncMock()
            groups = [group(str(i), n) for i, n in enumerate([0, 1, 8, 3, 4, 7, 5])]
            trainer._drain_next_group = AsyncMock(side_effect=[*groups, None])
            kept, dropped, exhausted = await trainer._collect_generation_mini_batch(Queue(), Event(), Mock())
            self.assertFalse(exhausted)
            self.assertEqual([g.uid for g in kept], ["1", "3", "4", "5"])
            self.assertEqual([g.uid for g in dropped], ["0", "2"])
            self.assertEqual(trainer._staleness_manager.on_rollout_filtered.await_count, 2)
            self.assertEqual(trainer._batch["selection"]["generated_tokens"], 96)
            self.assertEqual(trainer._batch["selection"]["discarded_tokens"], 32)
            _, _, exhausted = await trainer._collect_generation_mini_batch(Queue(), Event(), Mock())
            self.assertTrue(exhausted)
            last = json.loads((Path(directory) / "batches.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last["event"], "epoch_exhausted")
            self.assertEqual(last["selection"]["discarded_tokens"], 16)


class TestQwenHistory(unittest.TestCase):
    def test_exact_action_and_observation(self):
        from transformers import AutoTokenizer
        from .history import EpisodeHistory

        tokenizer = AutoTokenizer.from_pretrained(".swe/model", local_files_only=True)
        history = EpisodeHistory(tokenizer)
        kwargs = dict(add_generation_prompt=True, tokenize=True, enable_thinking=False, return_dict=False)
        messages = [{"role": "system", "content": "Tools"}, {"role": "user", "content": "Fix it"}]
        first = history.apply_chat_template(messages, **kwargs)
        self.assertEqual(first, tokenizer.apply_chat_template(messages, **kwargs))
        action = tokenizer.encode("  exact action<|im_end|>", add_special_tokens=False)
        history.commit(action)
        messages += [{"role": "assistant", "content": "rewritten action"},
                     {"role": "user", "content": "tool result"}]
        second = history.apply_chat_template(messages, **kwargs)
        self.assertEqual(second[:len(first + action)], first + action)
        delta = tokenizer.decode(second[len(first + action):])
        self.assertEqual(delta, "\n<|im_start|>user\ntool result<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        history.commit([123])
        third = history.apply_chat_template(messages, **kwargs)
        self.assertEqual(third[:len(second)+2], second + [123, history.end])
        self.assertEqual(tokenizer.decode(third).count("tool result"), 1)
