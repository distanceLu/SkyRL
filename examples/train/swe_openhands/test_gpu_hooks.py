"""Placement receipts and smoke checks for both inference engines."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
    RemoteInferenceClient,
)
from skyrl.train.fully_async_trainer import FullyAsyncRayPPOTrainer

from . import main, tagged, trial
from .test_placement import configure


class GPUHooksTest(unittest.IsolatedAsyncioTestCase):
    def test_select_schedule(self):
        cfg = configure("resident")
        with patch.dict(os.environ, SWE_TRIAL="scheduled", SWE_BORROW="0", SWE_PANEL="tasks"):
            trial.validate_trial(cfg)
            cls = main.swe_trainer(cfg)
            self.assertTrue(issubclass(cls, FullyAsyncRayPPOTrainer))
            obj = object.__new__(cls)
            obj.num_parallel_generation_workers = 16
            obj.mini_batch_size = 4
            obj.max_staleness_steps = 24
            self.assertTrue(hasattr(obj._build_admission_controller(), "restrict"))
            self.assertEqual(trial.choose("scheduled", 0, False), (0, 0))
        with patch.dict(os.environ, SWE_TRIAL="resident"):
            obj = object.__new__(main.swe_trainer(cfg))
            obj.num_parallel_generation_workers = 16
            obj.mini_batch_size = 4
            obj.max_staleness_steps = 24
            self.assertFalse(hasattr(obj._build_admission_controller(), "restrict"))

    async def test_counter_survives_cancellation(self):
        client = tagged.TaggedClient(proxy_url="local", server_urls=["local"], data_parallel_size=1)
        entered = asyncio.Event()

        async def block(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        with patch.object(RemoteInferenceClient, "generate", block):
            job = asyncio.create_task(client.generate({}))
            await entered.wait()
            try:
                self.assertEqual(client.inflight, 1)
            finally:
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
        self.assertEqual(client.inflight, 0)

    def test_weight_proof(self):
        from .residency import check_replicas

        copies = [{"results": [{"n": 291, "digest": x} for x in ("a", "b")]} for _ in range(2)]
        self.assertEqual(check_replicas(copies), ["a", "b"])
        copies[1]["results"][1]["digest"] = "c"
        with self.assertRaises(RuntimeError):
            check_replicas(copies)
        with self.assertRaises(RuntimeError):
            check_replicas(copies[:1])

    def test_driver_uses_weaver_stream_context(self):
        from .residency import load_pace

        if not os.environ.get("SWE_WEAVER_PACE"):
            self.skipTest("Requires the reference implementation")
        module = load_pace()
        self.assertEqual(module.SIZES, (24, 48))
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "pace.py"
            f.write_text("raise RuntimeError('unexpected import')")
            with patch.dict(os.environ, SWE_WEAVER_PACE=str(f)), self.assertRaisesRegex(ValueError, "revision"):
                load_pace()

    async def test_smoke_rejects_partial_publication(self):
        c = tagged.TaggedClient(proxy_url="local", server_urls=["x", "y"], data_parallel_size=1)
        c._call_all_servers = AsyncMock(return_value={"x": {"results": []}})
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, SWE_TRIAL="resident", SWE_RUN=root, SWE_AUDIT="1"),
        ):
            with self.assertRaises(RuntimeError):
                await c.resume_generation()
            self.assertNotIn("/resume", [row.args[0] for row in c._call_all_servers.await_args_list])


class NumericalAuditTest(unittest.TestCase):
    def test_stationary_probe_does_not_ignore_argument_mismatch(self):
        from .residency import compare_probe

        reference = dict(response_ids=[[1] * 8], response_logprobs=[[-0.8] * 8])
        altered = dict(response_ids=[[1] * 8], response_logprobs=[[-0.77] * 8])
        self.assertAlmostEqual(compare_probe(reference, altered)["max_delta"], 0.03)
        altered["response_ids"][0][5] = 4
        self.assertFalse(compare_probe(reference, altered)["tokens_match"])
        altered["response_logprobs"][0][3] = float("nan")
        with self.assertRaises(RuntimeError):
            compare_probe(reference, altered)
