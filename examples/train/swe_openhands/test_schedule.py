"""Exercise control decisions without requiring CUDA or a Ray cluster."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from . import schedule, sm_state


class SchedulingTest(unittest.TestCase):
    def test_deficit_and_surplus(self):
        self.assertEqual(schedule.choose(0, 60, 64, False, False)[:3], (56, 78, False))
        self.assertEqual(schedule.choose(1, 31, 64, False, False)[:3], (78, 78, False))
        self.assertEqual(schedule.choose(0, 0, 64, False, False)[:3], (78, 78, False))
        self.assertEqual(schedule.choose(0, 8, 64, False, False)[:3], (78, 48, False))
        self.assertEqual(schedule.choose(2, 50, 64, False, False)[:3], (78, 78, False))
        self.assertEqual(schedule.choose(3, 60, 64, True, False)[:3], (78, 48, False))
        self.assertEqual(schedule.choose(4, 38, 64, False, False)[:3], (78, 48, True))
        self.assertEqual(schedule.choose(3, 7, 64, False, True)[:3], (78, 24, True))
        self.assertEqual(schedule.choose(1, 55, 64, False, True)[:3], (78, 78, False))
        with self.assertRaises(ValueError):
            schedule.choose(-1, 1, 1, False, False)

    def test_bounds_of_training_work(self):
        for i in (0, 7):
            self.assertEqual(sm_state.train_width(56, i, 8), 78)
        for i in range(1, 7):
            self.assertEqual(sm_state.train_width(56, i, 8), 56)
            self.assertEqual(sm_state.train_width(78, i, 8), 78)
        with self.assertRaises(ValueError):
            sm_state.train_width(56, 8, 8)

    def test_stale_or_missing_control_fails_open(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            read = sm_state.StateReader(path)
            self.assertEqual(read.sample(8.0)["actor"], 78)
            sm_state.publish(path, dict(stamp=10.0, step=1, actor=56, engine=78, hold=False))
            self.assertEqual(read.sample(10.1)["actor"], 56)
            self.assertEqual(read.sample(16.0)["actor"], 78)
            sm_state.publish(path, dict(stamp=20.0, step=2, actor=78, engine=48, hold=False))
            self.assertEqual(read.sample(19.9)["engine"], 78)
            self.assertEqual(read.sample(20.6)["engine"], 48)
            self.assertEqual(json.loads((path / "allocation.json").read_bytes())["step"], 2)

    def test_placements_require_all_eight_owners(self):
        owners = [dict(pid=i + 1, device=f"gpu{i%4}", count=78, role="actor" if i < 4 else "engine") for i in range(8)]
        cards = {f"gpu{i}" for i in range(4)}
        clients = set(range(1, 9))
        sm_state.check_placement(owners, cards, clients)
        for bad in (
            owners[:-1],
            [*owners[:-1], owners[0]],
            [*owners[:-1], dict(owners[-1], count=76)],
            [*owners[:-1], dict(owners[-1], device="gpu2")],
        ):
            with self.assertRaises(RuntimeError):
                sm_state.check_placement(bad, cards, clients)
        with self.assertRaises(RuntimeError):
            sm_state.check_placement(owners, cards, clients - {4})

    def test_bidirectional_state_plan_has_no_future_signal(self):
        self.assertFalse(schedule.risk({}))
        self.assertTrue(schedule.risk({"async/staleness_mean": 3.0, "policy/loss_metrics/clip_ratio": 0.2}))
        self.assertFalse(schedule.risk({"async/staleness_mean": 1.0, "policy/loss_metrics/clip_ratio": 0.04}))


class AdmissionTest(unittest.IsolatedAsyncioTestCase):
    async def test_gate_never_drops_an_inflight_group(self):
        ctrl = schedule.Admission(4, 2, 3)
        await ctrl.acquire_submission_slot()
        await ctrl.restrict(True)
        contender = asyncio.create_task(ctrl.acquire_submission_slot())
        await asyncio.sleep(0)
        await ctrl.on_rollout_accepted()
        self.assertFalse(contender.done())
        self.assertEqual(ctrl._stat.accepted, 1)
        await ctrl.restrict(False)
        await asyncio.wait_for(contender, 1)
        self.assertEqual(ctrl._stat.submitted, 2)
        self.assertEqual(ctrl._stat.running, 1)
        self.assertEqual(ctrl._stat.rejected, 0)

    async def test_stop_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = schedule.Admission(16, 4, 24)
            trainer = NS(
                global_step=3,
                trial_queue=NS(qsize=lambda: 4),
                inference_engine_client=NS(inflight=10),
                _staleness_manager=ctrl,
                progress=NS(near=lambda: False),
            )
            c = schedule.Controller(Path(root), trainer, 64)
            await c.start()
            self.assertTrue(ctrl.held)
            await c.stop()
            self.assertFalse(ctrl.held)
            state = json.loads((Path(root) / "allocation.json").read_bytes())
            self.assertEqual([state[k] for k in ("actor", "engine", "hold")], [78, 78, False])

    async def test_publication_releases_only_after_version_change(self):
        with tempfile.TemporaryDirectory() as root:
            ctrl = schedule.Admission(16, 4, 24)
            trainer = NS(
                global_step=1,
                trial_queue=NS(qsize=lambda: 4),
                inference_engine_client=NS(inflight=40),
                _staleness_manager=ctrl,
                progress=NS(near=lambda: False),
            )
            c = schedule.Controller(Path(root), trainer, 64)
            await c.start()
            await c.stop(publishing=True)
            self.assertTrue(ctrl.held)
            await ctrl.notify_capacity_change(2)
            self.assertFalse(ctrl.held)
            self.assertEqual(ctrl._current_global_step, 2)

    async def test_ablation_turns_off_only_selected_actuators(self):
        self.assertEqual(schedule.limit((78, 48, True, "backlog"), "both"), (78, 48, True, "backlog"))
        self.assertEqual(schedule.limit((78, 48, True, "backlog"), "compute")[:3], (78, 48, False))
        self.assertEqual(schedule.limit((78, 48, True, "backlog"), "gate")[:3], (78, 78, True))
        self.assertEqual(schedule.limit((56, 78, False, "deficit"), "engine")[:3], (78, 78, False))
        self.assertEqual(schedule.limit((56, 78, False, "deficit"), "actor")[:3], (56, 78, False))
        with self.assertRaises(ValueError):
            schedule.limit((78, 78, False, "balanced"), "disabled")
