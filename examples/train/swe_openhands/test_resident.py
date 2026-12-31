"""Check that physical colocation does not imply a trainer or engine offload."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from skyrl.backends.skyrl_train.inference_servers.utils import build_vllm_cli_args
from skyrl.backends.skyrl_train.workers.worker_dispatch import WorkerDispatch
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer
from skyrl.train.utils.utils import validate_cfg


def resident_cfg():
    cfg = SkyRLTrainConfig()
    t = cfg.trainer
    t.strategy = "fsdp"
    t.logger = "console"
    t.fully_async.enabled = True
    t.policy.optimizer_config.offload_after_step = False
    t.policy.fsdp_config.cpu_offload = False
    t.algorithm.use_kl_loss = False
    t.algorithm.use_kl_in_reward = False
    t.placement.colocate_all = True
    t.placement.resident_async = True
    t.placement.colocate_policy_ref = False
    t.placement.policy_num_gpus_per_node = 4
    t.policy.model.path = "Qwen/Qwen3-8B"
    t.train_batch_size = t.policy_mini_batch_size = 4
    engine = cfg.generator.inference_engine
    engine.num_engines = 2
    engine.tensor_parallel_size = 2
    engine.weight_sync_backend = "nccl"
    return cfg


class Recorder:
    def __init__(self):
        self.events = []

    async def pause_generation(self):
        self.events.append("pause")

    async def resume_generation(self):
        self.events.append("resume")

    def increment_weight_version(self):
        self.events.append("increment")

    async def is_sleeping(self):
        return False

    async def sleep(self):
        self.events.append("sleep")

    async def wake_up(self, tags):
        self.events.append("wake")

    def offload_to_cpu(self, **kwargs):
        self.events.append("offload")

    def backload_to_gpu(self, **kwargs):
        self.events.append("backload")

    def empty_cache(self):
        self.events.append("empty")


class TestResident(unittest.IsolatedAsyncioTestCase):
    def test_physical_placement_only(self):
        cfg = resident_cfg()
        args = build_vllm_cli_args(cfg)
        self.assertFalse(args.enable_sleep_mode)
        self.assertEqual(args.weight_transfer_config.backend, "skyrl_ipc")
        cfg.trainer.placement.resident_async = False
        self.assertTrue(build_vllm_cli_args(cfg).enable_sleep_mode)

    def test_async_capacity_enforced(self):
        obj = SimpleNamespace(
            cfg=resident_cfg(),
            colocate_all=True,
            mini_batch_size=4,
            num_parallel_generation_workers=16,
            max_staleness_steps=3,
        )
        validate = FullyAsyncRayPPOTrainer._validate_placement_and_capacity
        validate(obj)
        obj.max_staleness_steps = 2
        with self.assertRaises(AssertionError):
            validate(obj)
        obj.max_staleness_steps = 3
        obj.cfg.trainer.placement.resident_async = False
        with self.assertRaises(AssertionError):
            validate(obj)

    def test_invalid_residency_fails_before_ray(self):
        for path, value in (
            ("trainer.fully_async.enabled", False),
            ("trainer.placement.colocate_all", False),
            ("trainer.policy.fsdp_config.cpu_offload", True),
            ("trainer.policy.optimizer_config.offload_after_step", True),
            ("trainer.algorithm.use_kl_loss", True),
            ("trainer.critic.model.path", "some-critic"),
            ("generator.inference_engine.offload_kv_for_weight_sync", True),
            ("generator.inference_engine.weight_sync_backend", "delta"),
        ):
            cfg = resident_cfg()
            parent = cfg
            *fields, last = path.split(".")
            for field in fields:
                parent = getattr(parent, field)
            setattr(parent, last, value)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "resident_async"):
                validate_cfg(cfg)

    async def test_publication_has_one_bracket_and_keeps_policy_resident(self):
        recorder = Recorder()
        dispatch = WorkerDispatch(resident_cfg(), recorder, inference_engine_client=recorder)
        self.assertFalse(dispatch._should_manage_offload("policy"))
        with patch.object(
            dispatch, "_broadcast_to_inference_engines", side_effect=lambda *a, **k: recorder.events.append("transfer")
        ):
            await dispatch.save_weights_for_sampler()
            dispatch.offload_for_sampling()
        self.assertEqual(recorder.events, ["pause", "transfer", "resume", "increment"])
        self.assertTrue(dispatch._gpu_state["policy"].optimizer_on_gpu)
        self.assertTrue(dispatch._gpu_state["policy"].model_on_gpu)

    async def test_no_resume_or_publication_on_partial_transfer(self):
        recorder = Recorder()
        dispatch = WorkerDispatch(resident_cfg(), recorder, inference_engine_client=recorder)
        with patch.object(dispatch, "_broadcast_to_inference_engines", side_effect=RuntimeError("IPC failure")):
            with self.assertRaisesRegex(RuntimeError, "IPC failure"):
                await dispatch.save_weights_for_sampler()
        self.assertEqual(recorder.events, ["pause"])
