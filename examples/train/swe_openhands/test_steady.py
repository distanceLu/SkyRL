"""Schedule, data and safety invariants of the sustained SWE benchmark."""

import random
import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace

from .steady import make_stream, arrange, regime, cutoff, end_after, expand


class TestSteady(unittest.TestCase):
    def test_balance(self):
        from collections import Counter

        seq = [regime(i) for i in range(1, 17)]
        all_modes = {(32, 3), (16, 3), (16, 4), (32, 4)}
        for i in range(4):
            self.assertEqual(set(seq[i * 4 : i * 4 + 4]), all_modes)
            self.assertEqual(set(seq[i::4]), all_modes)
        pairs = Counter((seq[i], seq[i + 1]) for i in range(16) if i % 4 != 3)
        self.assertEqual(len(pairs), 12)
        self.assertEqual(max(pairs.values()), 1)
        self.assertEqual(regime(17), regime(1))

    def test_repeated_slots(self):
        ids = [f"task-{i}" for i in range(24)]
        order = make_stream(ids, 32, 42, 16)
        self.assertEqual(order[:24], ids)
        self.assertEqual(order, make_stream(ids, 32, 42, 16))
        self.assertNotEqual(order, make_stream(ids, 32, 43, 16))
        for k in range(0, len(order), 24):
            self.assertEqual(set(order[k : k + 24]), set(ids))
        for k in range(len(order) - 15):
            self.assertEqual(len(set(order[k : k + 16])), 16)
        with self.assertRaises(ValueError):
            make_stream(ids + ids[:1], 10, 0, 16)
        with self.assertRaises(ValueError):
            make_stream(ids, 4, 0, 25)
        positions = list(range(len(order)))
        random.Random(19).shuffle(positions)
        rows = {k: {"prompt": [k], "instance": {"instance_id": k, "patch": ""}} for k in ids}
        scheduled = arrange(rows, order, positions)
        self.assertEqual([scheduled[k]["instance"]["instance_id"] for k in positions], order)
        scheduled[positions[0]].pop("prompt")
        self.assertEqual(sum("prompt" in x for x in scheduled), len(order) - 1)
        with self.assertRaises(ValueError):
            arrange(rows, order, positions[1:] + positions[1:2])

    def test_stop_only_after_update(self):
        self.assertIsNone(cutoff(""))
        with self.assertRaises(ValueError):
            cutoff("2026-12-31T10:00:00")
        stop = cutoff("2026-12-31T10:00:00+08:00")
        cfg = SimpleNamespace(max_training_steps=512)
        self.assertFalse(end_after(cfg, 19, stop, stop - 0.01))
        self.assertEqual(cfg.max_training_steps, 512)
        self.assertTrue(end_after(cfg, 20, stop, stop))
        self.assertEqual(cfg.max_training_steps, 20)
        self.assertFalse(end_after(cfg, 2, None, stop + 20))

    def test_dataloader(self):
        from torchdata.stateful_dataloader import StatefulDataLoader
        import torch

        items = [{"instance": {"instance_id": str(i), "patch": ""}, "prompt": ["test"]} for i in range(24)]
        d = SimpleNamespace(dataframe=items)
        with tempfile.TemporaryDirectory() as path:
            data = expand(d, Path(path), 42, 16, cycles=4)
            meta = json.loads((Path(path) / "stream.json").read_bytes())
            loader = StatefulDataLoader(
                list(range(len(data.dataframe))),
                batch_size=1,
                shuffle=True,
                generator=torch.Generator().manual_seed(42),
                num_workers=2,
                drop_last=True,
            )
            actual = [data.dataframe[int(x[0])]["instance"]["instance_id"] for x in loader]
            self.assertEqual(meta["dispatch"], actual)
            self.assertEqual(meta["uids"], [v["instance"]["instance_id"] for v in data.dataframe])
            self.assertEqual(len(set(actual[:24])), 24)


class ControlFlow(unittest.IsolatedAsyncioTestCase):
    async def test_early_threshold_and_last_group(self):
        import asyncio
        from .test_borrow import Fake, Service
        from .test_borrow_mixin import Host
        from .borrow import LoanRouter

        h = Host()
        h.global_step = 2
        h.stop_at = 1e12
        h.replica = Service(Fake())
        h.replica.awake.set()
        h.loan = LoanRouter(Fake(), h.replica, 32)
        h.loan.primary.weight_version = 2
        await h.loan.arm(2)
        h.loan.wake_after = 16
        h.loan.live[0] = 16
        ready = asyncio.Event()
        ready.set()
        h.replica.client.delays["test"] = ready
        h.loan.primary.delays["test"] = ready
        await h.loan.generate({"session_ids": ["test"], "prompt_token_ids": [[1]]}, "model")
        self.assertEqual(h.replica.ready_count, 1)
        self.assertEqual(h.replica.client.calls, ["test"])
        h.release_group = 4
        h._batch = {"selection": {"mixed_groups": 3}}
        h._record_decision("job", 1, 123)
        self.assertTrue(h.loan.open)
        h._batch["selection"]["mixed_groups"] = 4
        h._record_decision("job", 1, 123)
        self.assertFalse(h.loan.open)
        await h.loan.return_before_update()
        self.assertEqual(h.replica.sleep_count, 1)

    async def test_failed_parity_never_arms(self):
        from unittest.mock import Mock, AsyncMock
        from .test_borrow_mixin import Host
        from .replica import ProbeMismatch

        h = Host()
        h.global_step = 7
        h.late = False
        h.stop_at = 1e12
        h.replica = Mock(sleeping=True)
        h.loan = Mock(open=False, arm=AsyncMock(side_effect=ProbeMismatch("test")))
        await h._activate()
        self.assertEqual(h.loan.arm.await_count, 2)
        self.assertFalse(h.loan.open)
        h.replica.record.assert_called_with("skipped_probe", step=7)
        h.stop_at = None
        with self.assertRaises(ProbeMismatch):
            await h._activate()

    async def test_real_publication_stops_before_refresh(self):
        from .test_borrow_mixin import Host
        from unittest.mock import Mock, AsyncMock

        h = Host()
        h.loan = Mock(open=False)
        h.global_step = 9
        h.stop_at = 1
        h.cfg = SimpleNamespace(trainer=SimpleNamespace(max_training_steps=512))
        h.replica = Mock(sleeping=True, refresh=AsyncMock())
        h.inference_engine_client = SimpleNamespace(weight_version=9)
        await h._sync_weights_after_training_step()
        self.assertEqual(h.cfg.trainer.max_training_steps, 9)
        h.replica.refresh.assert_not_awaited()
        self.assertEqual(h.inference_engine_client.weight_version, 10)


class TestPrimaryOnly(unittest.IsolatedAsyncioTestCase):
    def test_fixed_assignment(self):
        from .steady import window
        from collections import Counter

        for seed in [42, 43]:
            positions = []
            dynamic = []
            self.assertEqual(window(1, seed), (32, 3))
            for b in range(14):
                batch = [window(b * 9 + i + 2, seed) for i in range(9)]
                self.assertEqual(Counter(batch), Counter({(0, 0): 1, (16, 3): 2, (32, 3): 2, (16, 4): 2, (32, 4): 2}))
                positions.append(batch.index((0, 0)))
                dynamic.extend(w for w in batch if w != (0, 0))
            self.assertEqual(sorted(positions), sorted(list(range(1, 8)) * 2))
            self.assertEqual(dynamic, [regime(i + 1) for i in range(len(dynamic))])
        with self.assertRaises(ValueError):
            window(0, 42)

    async def test_primary_only_no_arm_or_reload(self):
        from .steady import window
        from .test_borrow_mixin import Host
        from unittest.mock import AsyncMock, Mock

        h = Host()
        h.stop_at = 1e12
        h.cfg = SimpleNamespace(trainer=SimpleNamespace(max_training_steps=512, seed=42))
        c = next(i for i in range(2, 11) if window(i, 42) == (0, 0))
        h.all_timings = {}
        h.global_step = c - 1
        h.inference_engine_client = SimpleNamespace(weight_version=c - 1)
        h.replica = Mock(sleeping=True, refresh=AsyncMock())
        h.loan = Mock(open=False, arm=AsyncMock(), return_before_update=AsyncMock())
        await h._sync_weights_after_training_step()
        h.replica.hold.assert_called_once_with(c)
        h.replica.refresh.assert_not_awaited()
        h.global_step = c
        await h._collect_generation_mini_batch()
        h.loan.arm.assert_not_awaited()
        self.assertEqual(h.release_group, 0)
        await h._before_training_step()
        await h._sync_weights_after_training_step()
        h.replica.refresh.assert_awaited_once_with(c + 1)

    async def test_hold_requires_immutable_version_and_sleep(self):
        from .replica import Replica
        from unittest.mock import Mock

        r = object.__new__(Replica)
        r.primary = SimpleNamespace(weight_version=3)
        r.version = 2
        r.record = Mock()
        r.sleeping = False
        with self.assertRaises(RuntimeError):
            r.hold(3)
        r.sleeping = True
        with self.assertRaises(RuntimeError):
            r.hold(4)
        r.hold(3)
        self.assertEqual(r.version, 2)
        with self.assertRaises(RuntimeError):
            r.hold(3)
        with self.assertRaises(RuntimeError):
            await r.bind(3)
        with self.assertRaises(RuntimeError):
            await r.refresh(3)
        r.primary.weight_version = 5
        with self.assertRaises(RuntimeError):
            await r.refresh(5)
        r.primary.weight_version = 4
        r.check_reload(4)
        r.sleeping = False
        with self.assertRaises(RuntimeError):
            r.check_reload(4)

    async def test_twenty_publications(self):
        from unittest.mock import Mock
        from .test_borrow_mixin import Host
        from .test_borrow import Fake
        from .borrow import LoanRouter
        from .replica import Replica
        from .steady import window

        class Dormant(Replica):
            def __init__(self, primary):
                self.primary = primary
                self.client = SimpleNamespace(weight_version=1)
                self.version = 1
                self.sleeping = True
                self.pending_bind = False
                self.record = Mock()
                self.steps = []
                self.loads = []

            async def bind(self, step):
                await super().bind(step)
                self.steps.append(step)

            async def refresh(self, version):
                self.check_reload(version)
                self.loads.append(version)
                self.version = version
                self.held_version = None
                self.client.weight_version = version

        primary = Fake()
        h = Host()
        h.inference_engine_client = primary
        h.replica = Dormant(primary)
        h.loan = LoanRouter(primary, h.replica, 32)
        h.stop_at = 1e12
        h.all_timings = {}
        h.cfg = SimpleNamespace(trainer=SimpleNamespace(max_training_steps=512, seed=42))
        for step in range(1, 21):
            h.global_step = step
            await h._collect_generation_mini_batch()
            self.assertEqual(h.release_group, window(step, 42)[1])
            await h._before_training_step()
            self.assertFalse(h.loan.open)
            self.assertTrue(h.replica.sleeping)
            if step == 20:
                h.stop_at = 1
            await h._sync_weights_after_training_step()
            self.assertEqual(primary.weight_version, step + 1)
        with_loan = [s for s in range(1, 21) if window(s, 42) != (0, 0)]
        self.assertEqual(h.replica.steps, with_loan)
        self.assertEqual(h.replica.loads, with_loan[1:])
        self.assertEqual(h.cfg.trainer.max_training_steps, 20)
