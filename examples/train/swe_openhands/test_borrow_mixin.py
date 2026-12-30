"""Integration tests with simulated trainer endpoints. No actor processes or sockets outside the test."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from .borrow_mixin import BorrowMixin
from .replica import child_env, server_command, Replica


class Trainer:
    def build_models(self):
        self.built = True

    async def train(self):
        return "native"

    async def _before_training_step(self):
        self.training = True

    async def _sync_weights_after_training_step(self):
        self.inference_engine_client.weight_version += 1

    async def _collect_generation_mini_batch(self):
        await asyncio.sleep(0)
        return ["group"], [], False

    def _record_decision(self, uid, successes, tokens):
        return bool(0 < successes < 8)


class Host(BorrowMixin, Trainer):
    pass


class TestLoan(unittest.IsolatedAsyncioTestCase):
    async def test_unmodified_path(self):
        t = Host()
        with patch.dict(os.environ, SWE_BORROW="0"):
            t.build_models()
        self.assertTrue(t.built)
        self.assertEqual(await t.train(), "native")
        self.assertEqual((await t._collect_generation_mini_batch())[0], ["group"])
        self.assertTrue(t._record_decision("job", 2, 42))

    async def test_barrier_precedes_training(self):
        t = Host()
        t.global_step = 1
        t.replica = Mock(sleeping=False)
        t.loan = Mock()
        t.loan.arm = AsyncMock()
        t.loan.served = [1, 2]
        t.loan.return_before_update = AsyncMock()
        await t._collect_generation_mini_batch()
        t.loan.arm.assert_awaited_once_with(1)
        t._batch = {"selection": {"mixed_groups": 3}}
        t._record_decision("job", 2, 42)
        t.loan.recall.assert_called_with("three_groups")
        with self.assertRaisesRegex(RuntimeError, "sleeping"):
            await t._before_training_step()
        self.assertFalse(hasattr(t, "training"))
        t.replica.sleeping = True
        await t._before_training_step()
        self.assertTrue(t.training)

    async def test_late_start_does_not_reopen(self):
        t = Host()
        t.global_step = 1
        t.inference_engine_client = Mock()
        t.replica = Mock(client=None)
        t.replica.ready = AsyncMock()
        t.replica._probe = AsyncMock()
        t.loan = Mock(arm=AsyncMock())
        await t._collect_generation_mini_batch()
        t.loan.arm.assert_not_awaited()
        t.loan.recall.assert_called_once_with("batch_ready")

    async def test_publication_and_reload(self):
        t = Host()
        t.global_step = 1
        t.all_timings = {}
        t.inference_engine_client = SimpleNamespace(weight_version=1)
        t.cfg = SimpleNamespace(trainer=SimpleNamespace(max_training_steps=2))
        t.replica = Mock(sleeping=True)
        t.replica.refresh = AsyncMock()
        t.loan = Mock(open=False)
        await t._sync_weights_after_training_step()
        t.replica.refresh.assert_awaited_once_with(2)
        t.global_step = 2
        await t._sync_weights_after_training_step()
        self.assertEqual(t.replica.refresh.await_count, 1)

    def test_service_isolation(self):
        with patch.dict(os.environ, ALLHANDS_API_KEY="private", HF_TOKEN="private", RAY_ADDRESS="local"):
            env = child_env([6, 7])
        self.assertFalse({"ALLHANDS_API_KEY", "HF_TOKEN", "RAY_ADDRESS"} & set(env))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "6,7")
        cmd = server_command("/model", "/private/test.sock", 40, 42)
        self.assertIn("--uds", cmd)
        self.assertIn("--enable-scale-out", cmd)
        self.assertNotIn("--port", cmd)

    async def test_client_parity(self):
        r = object.__new__(Replica)
        r.primary = SimpleNamespace(weight_version=1)
        r.client = SimpleNamespace(_weight_version=0)
        r.reference = ([1, 2], [-0.01, -0.02])
        r.sleeping = r.pending_bind = True
        r.version = 1
        r.primary_probe = None
        r._probe = AsyncMock(return_value=([1, 3], [-0.01, -0.02]))
        r.record = Mock()
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            await r.bind(1)
        self.assertEqual(r.client._weight_version, 0)
        r._probe = AsyncMock(return_value=r.reference)
        await r.bind(1)
        self.assertEqual(r.client._weight_version, 1)

    async def test_uds_generate(self):
        from aiohttp import web, ClientSession, UnixConnector
        from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
            RemoteInferenceClient,
            RemoteGenerateClient,
        )
        from .replica import connected_view

        async def generate(req):
            body = await req.json()
            self.assertEqual(body["token_ids"], [1, 2])
            self.assertEqual(req.headers["X-Session-ID"], "x")
            return web.json_response(
                dict(choices=[dict(token_ids=[3], finish_reason="stop", logprobs={"content": [{"logprob": -0.5}]})])
            )

        app = web.Application()
        app.router.add_post("/inference/v1/generate", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sock = str(Path(tmp) / "test.sock")
                await web.UnixSite(runner, sock).start()
                async with ClientSession(connector=UnixConnector(path=sock)) as session:
                    tokenizer = Mock()
                    tokenizer.batch_decode.return_value = ["out"]
                    main = RemoteInferenceClient(
                        proxy_url="http://primary",
                        server_urls=["http://primary"],
                        data_parallel_size=1,
                        tokenizer=tokenizer,
                    )
                    main._generate_client = RemoteGenerateClient(proxy_url="http://primary")
                    aux = connected_view(main, session)
                    reply = await aux.generate(
                        {"prompt_token_ids": [[1, 2]], "sampling_params": {"logprobs": 1}, "session_ids": ["x"]}, "base"
                    )
                    self.assertEqual(reply["response_ids"], [[3]])
                    self.assertEqual(reply["response_logprobs"], [[-0.5]])
                    self.assertEqual(main.proxy_url, "http://primary")
                    self.assertEqual(main._generate_client._sessions, {})
        finally:
            await runner.cleanup()
