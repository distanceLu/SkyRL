import asyncio
import unittest
from types import SimpleNamespace

from .dispatch import TurnDispatcher


class Client:
    server_urls = ["a", "b"]
    version = 0

    def __init__(self):
        self.raw = SimpleNamespace(proxy_url="router", sessions={})
        self.calls = []

    def _get_generate_client(self):
        return self.raw

    async def generate(self, batch, model):
        self.calls.append((self._generate_client.proxy_url, self.version))
        assert self._generate_client.sessions is self.raw.sessions
        return await batch["future"]


class TestDispatch(unittest.IsolatedAsyncioTestCase):
    async def test_busy_backend_and_cancel(self):
        c = Client()
        pool = TurnDispatcher(c, 1)
        fs = [asyncio.get_running_loop().create_future() for _ in range(4)]
        jobs = [asyncio.create_task(pool.generate({"prompt_token_ids": [[1]], "future": f}, "m")) for f in fs]
        await asyncio.sleep(0)
        self.assertEqual(c.calls, [("a", 0), ("b", 0)])
        c.version = 1
        fs[1].set_result(7)
        self.assertEqual(await jobs[1], 7)
        await asyncio.sleep(0)
        self.assertEqual(c.calls[-1], ("b", 1))
        jobs[0].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await jobs[0]
        await asyncio.sleep(0)
        self.assertEqual(c.calls[-1], ("a", 1))
        fs[2].set_exception(ValueError())
        fs[3].set_result(8)
        with self.assertRaises(ValueError):
            await jobs[2]
        self.assertEqual(await jobs[3], 8)
        self.assertEqual(pool.active, [0, 0])
        self.assertEqual(c.raw.proxy_url, "router")

    async def test_skyrl_client(self):
        from unittest.mock import patch, AsyncMock, Mock
        from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
            RemoteInferenceClient, RemoteGenerateClient,
        )
        client = RemoteInferenceClient(proxy_url="http://router", server_urls=["http://a", "http://b"],
                                       data_parallel_size=1, tokenizer=Mock())
        client.tokenizer.batch_decode.return_value = ["action"]
        d = TurnDispatcher(client, 16)
        batch = dict(prompt_token_ids=[[1]], session_ids=["same"], sampling_params={"logprobs": 1})
        reply = {"choices": [{"token_ids": [2], "finish_reason": "stop",
                              "logprobs": {"content": [{"logprob": -0.25}]}}]}
        with patch.object(RemoteGenerateClient, "_post", new=AsyncMock(return_value=reply)) as post:
            for url in client.server_urls:
                out = await d.generate(batch, "m")
                self.assertTrue(post.await_args.args[0].startswith(url + "/"))
                self.assertEqual(out["response_logprobs"], [[-.25]])
                self.assertEqual(out["responses"], ["action"])
            self.assertEqual(client._get_generate_client().proxy_url, "http://router")
