"""Check admission, routing, cancellation and the optimizer barrier without CUDA."""

import asyncio
import unittest

from .borrow import LoanRouter, choose_device_pair


class Fake:
    def __init__(self):
        self.weight_version = 1
        self.calls = []
        self.delays = {}
        self.model = "model"

    async def generate(self, batch, model):
        sid = batch["session_ids"][0]
        self.calls.append(sid)
        await self.delays[sid].wait()
        return {"response_ids": [[17]], "response_logprobs": [[-0.3]], "responses": ["test"], "stop_reasons": ["stop"]}


class Service:
    def __init__(self, second):
        self.client = second
        self.awake = asyncio.Event()
        self.sleep_count = 0
        self.ready_count = 0
        self.log = []

    def record(self, event, **kw):
        self.log.append(dict(event=event, **kw))

    async def wake(self):
        self.ready_count += 1
        await self.awake.wait()

    async def sleep(self):
        self.sleep_count += 1

    async def bind(self, version):
        self.client.weight_version = version


class Routing(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.main, self.aux = Fake(), Fake()
        self.server = Service(self.aux)
        self.pool = LoanRouter(self.main, self.server, capacity=2)
        await self.pool.arm(1)

    async def dispatch(self, sid):
        block = self.main.delays[sid] = self.aux.delays[sid] = asyncio.Event()
        batch = dict(session_ids=[sid], prompt_token_ids=[[0]], sampling_params={"logprobs": 1})
        job = asyncio.create_task(self.pool.generate(batch, "model"))
        for _ in range(6):
            await asyncio.sleep(0)
        return block, job

    async def test_capacity_sleep_before_update(self):
        self.server.awake.set()
        a, b = await self.dispatch("a"), await self.dispatch("b")
        self.assertEqual(self.server.ready_count, 0)
        c, d, e = await self.dispatch("c"), await self.dispatch("d"), await self.dispatch("e")
        self.assertEqual(self.main.calls, ["a", "b", "e"])
        self.assertEqual(self.aux.calls, ["c", "d"])
        self.assertEqual(self.server.ready_count, 1)
        self.pool.recall("three groups")
        f = await self.dispatch("f")
        self.assertIn("f", self.main.calls)
        waiting = asyncio.create_task(self.pool.return_before_update())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        self.assertEqual(self.server.sleep_count, 0)
        for ev, j in (c, d):
            ev.set()
            await j
        await asyncio.wait_for(waiting, 2)
        self.assertEqual(self.server.sleep_count, 1)
        self.assertEqual(self.pool.live[1], 0)
        self.assertFalse(a[1].done())
        for ev, j in (a, b, e, f):
            ev.set()
            await j
        self.assertEqual(len([x for x in self.server.log if x["event"] == "response"]), 6)

    async def test_recall_while_waking(self):
        a, b, c = await self.dispatch("a"), await self.dispatch("b"), await self.dispatch("c")
        self.pool.recall("ready")
        self.server.awake.set()
        await asyncio.wait_for(self.pool.return_before_update(), 2)
        self.assertEqual(self.server.sleep_count, 1)
        self.assertEqual(self.aux.calls, [])
        for ev, j in (a, b, c):
            ev.set()
            await j
        self.assertCountEqual(self.main.calls, ["a", "b", "c"])

    async def test_cancel_and_rearm(self):
        self.server.awake.set()
        a, b, c = await self.dispatch("a"), await self.dispatch("b"), await self.dispatch("c")
        c[1].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await c[1]
        self.assertEqual(self.pool.live[1], 0)
        self.pool.recall("end of epoch")
        await self.pool.return_before_update()
        await self.pool.arm(1)
        d = await self.dispatch("d")
        self.assertEqual(self.aux.calls, ["c", "d"])
        for ev, j in (a, b, d):
            ev.set()
            await j
        await self.pool.return_before_update()
        self.assertEqual(self.server.ready_count, 2)
        self.assertEqual(self.server.sleep_count, 2)

    async def test_bad_version_denied(self):
        self.main.weight_version = 2
        with self.assertRaisesRegex(RuntimeError, "version"):
            await self.pool.generate({"session_ids": ["x"], "prompt_token_ids": [[11]]}, "model")

    async def test_idle_noop(self):
        await self.pool.return_before_update()
        self.assertEqual(self.server.ready_count, 0)
        self.assertEqual(self.server.sleep_count, 0)

    async def test_assignment(self):
        self.assertEqual(choose_device_pair("4,5,6,7", {4: 115792, 5: 115792, 6: 76, 7: 76}), [6, 7])
        with self.assertRaises(ValueError):
            choose_device_pair("4,5,6,7", {4: 115792, 5: 115792, 6: 2000, 7: 76})
        with self.assertRaises(ValueError):
            choose_device_pair("0,1,2,3", {4: 115792, 5: 115792, 6: 76, 7: 76})
