"""SWE groups at the synchronous barrier and in native partial rollout."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteInferenceClient,
)
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer, SkipGenerationGroup
from skyrl.train.generators.utils import prepare_generator_input
from skyrl.train.partial_rollout_trainer import PartialRolloutRayPPOTrainer
from skyrl.train.trainer import RayPPOTrainer

from . import main
from .bridge import flatten
from .tagged import tag_client
from .trial import validate_trial


def configure(mode):
    cfg = SkyRLTrainConfig()
    t = cfg.trainer
    t.fully_async.enabled = mode != "sync"
    t.fully_async.sample_full_batch = mode != "sync"
    t.fully_async.num_parallel_generation_workers = 16
    t.algorithm.zero_variance_filter = True
    t.algorithm.dynamic_sampling.type = "filter" if mode == "sync" else None
    t.placement.colocate_all = True
    t.placement.resident_async = mode == "resident"
    t.placement.policy_num_gpus_per_node = 4
    t.epochs = 1
    t.max_training_steps = 8
    t.train_batch_size = t.policy_mini_batch_size = 4
    t.ckpt_interval = t.hf_save_interval = -1
    t.resume_mode = "none"
    cfg.generator.n_samples_per_prompt = 8
    ie = cfg.generator.inference_engine
    ie.max_num_seqs = 32
    ie.num_engines = 2
    ie.tensor_parallel_size = 2
    return cfg


def batch(first):
    items = [
        dict(prompt=[i], env_class="swegym", env_extras={"instance": {"instance_id": str(i)}}, uid=str(i))
        for i in range(first, first + 4)
    ]
    return prepare_generator_input(items, 8, {}, "swegym", "train", 1)


class LocalEpisodes:
    async def generate(self, group):
        ids = group["trajectory_ids"]
        uid = int(ids[0].instance_id)
        assert all(t.instance_id == str(uid) for t in ids)
        assert [t.repetition_id for t in ids] == list(range(8))
        assert all(x["instance"]["instance_id"] == str(uid) for x in group["env_extras"])
        if uid == 2:
            raise SkipGenerationGroup("infrastructure")
        n = 0 if uid == 0 else 8 if uid == 3 else 2
        episodes = [([([1, 3], [9], [-0.6], "stop")], int(j < n), 1) for j in range(8)]
        return dict(flatten(episodes, ids), rollout_metrics={})


class TestPlacement(unittest.IsolatedAsyncioTestCase):
    def test_select_trainer(self):
        for mode in ("sync", "partial", "resident"):
            cfg = configure(mode)
            with self.subTest(mode=mode), patch.dict(os.environ, SWE_TRIAL=mode, SWE_PANEL="tasks", SWE_BORROW="0"):
                validate_trial(cfg)
                cls = main.swe_trainer(cfg)
                if mode == "sync":
                    self.assertTrue(issubclass(cls, RayPPOTrainer))
                    self.assertFalse(issubclass(cls, FullyAsyncRayPPOTrainer))
                elif mode == "partial":
                    self.assertTrue(issubclass(cls, PartialRolloutRayPPOTrainer))
                else:
                    self.assertTrue(issubclass(cls, FullyAsyncRayPPOTrainer))
                    self.assertFalse(issubclass(cls, PartialRolloutRayPPOTrainer))
                with patch.dict(os.environ, SWE_BORROW="1"), self.assertRaises(ValueError):
                    validate_trial(cfg)
                cfg.trainer.placement.resident_async = not cfg.trainer.placement.resident_async
                with self.assertRaises(ValueError):
                    validate_trial(cfg)

    def test_partial_cannot_save_over_awake_engines(self):
        with patch.dict(os.environ, SWE_TRIAL="partial", SWE_BORROW="0", SWE_PANEL="tasks"):
            for key in ("ckpt_interval", "hf_save_interval"):
                cfg = configure("partial")
                setattr(cfg.trainer, key, 1)
                with self.assertRaises(ValueError):
                    validate_trial(cfg)

    async def test_sync_filters_complete_groups_across_rounds(self):
        cfg = configure("sync")
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, SWE_RUN=root, SWE_TRIAL="sync"):
            obj = object.__new__(main.swe_trainer(cfg))
            obj.cfg, obj.generator, obj.global_step = cfg, LocalEpisodes(), 1
            obj.all_timings, obj.all_metrics, obj.dynamic_sampling_state = {}, {}, None
            for i in (0, 4):
                prompt, uids = batch(i)
                reply = await obj.generate(prompt)
                result, kept, more = obj.handle_dynamic_sampling(reply, uids)
                self.assertEqual(more, i == 0)
            self.assertEqual(kept, [str(i) for i in (1, 4, 5, 6) for _ in range(8)])
            self.assertEqual(len(result["response_ids"]), 32)
            self.assertEqual(len(result["swe_turn_counts"]), 32)
            self.assertEqual(sum(result["rewards"]), 8)
            self.assertEqual(obj._batch["selection"]["mixed_groups"], 4)
            self.assertEqual(obj._batch["selection"]["overflow_groups"], 1)
            self.assertEqual(obj._batch["selection"]["discarded_tokens"], 24)
            self.assertTrue((Path(root) / "batches.jsonl").exists())

    async def test_initial_wakeup_labels_the_live_policy(self):
        base = RemoteInferenceClient(
            proxy_url="http://localhost", server_urls=["http://localhost"], data_parallel_size=1
        )
        client = tag_client(base)
        events = []

        async def send(endpoint, **kw):
            events.append((endpoint, kw.get("json")))
            return {}

        client._call_all_servers = send
        await client.wake_up(tags=["weights"])
        await client.wake_up(tags=["kv_cache"])
        self.assertEqual(events.count(("/update_weight_version", {"new_version": "1"})), 1)
        self.assertNotIn(("/resume", None), events)
