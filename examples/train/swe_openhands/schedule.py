"""SWE admission and bidirectional compute control for joint FSDP and decoding."""

import asyncio
import os
import time

from skyrl.train.fully_async_trainer import _AsyncStalenessManager

from .sm_state import FULL, append, publish


def choose(ready, active, slots, near, stale):
    """Count only real inference requests and post-filter groups, never future outcomes."""
    if ready < 0 or active < 0 or slots <= 0:
        raise ValueError("Bad progress signals")
    hold = ready >= 4 or (stale and ready >= 3)
    if not active:
        return FULL, FULL, hold, "no_turn"
    if hold:
        return FULL, (24 if active * 4 <= slots else 48), True, "backlog"
    if active * 4 <= slots or (ready == 3 and near):
        return FULL, 48, False, "thin" if active * 4 <= slots else "near"
    if not stale and ready < 2 and active * 2 >= slots:
        return 56, FULL, False, "deficit"
    return FULL, FULL, False, "balanced"


def limit(decision, control):
    """Factor the same proposal into direction and admission ablations."""
    actor, engine, hold, reason = decision
    if control not in ("both", "actor", "engine", "gate", "compute"):
        raise ValueError("Unrecognized SWE control")
    if control not in ("both", "actor", "compute"):
        actor = FULL
    if control not in ("both", "engine", "compute"):
        engine = FULL
    return actor, engine, hold and control in ("gate", "both"), reason


def risk(previous):
    """The previous published step can veto overlap, without changing a reward."""
    lag = previous.get("async/staleness_mean", 0.0)
    clip = previous.get("policy/loss_metrics/clip_ratio", 0.0)
    return lag >= 3 or (lag >= 2 and clip >= 0.2)


class Admission(_AsyncStalenessManager):
    held = False

    def _compute_capacity_unlocked(self):
        return 0 if self.held else super()._compute_capacity_unlocked()

    async def notify_capacity_change(self, new_global_step):
        # The parent notifies waiters after advancing its actual training step.
        self.held = False
        await super().notify_capacity_change(new_global_step)

    async def restrict(self, hold):
        async with self._cond:
            changed = hold != self.held
            self.held = hold
            if changed and not hold:
                self._cond.notify_all()


class Controller:
    def __init__(self, root, trainer, slots):
        self.root, self.trainer, self.slots = root, trainer, slots
        self.task = None
        self.publishing = False
        self.control = os.environ.get("SWE_CONTROL", "both")
        self.stop_requested = asyncio.Event()

    async def _tick(self, final=False):
        trainer = self.trainer
        ready = trainer.trial_queue.qsize()
        active = trainer.inference_engine_client.inflight
        near = not final and ready == 3 and trainer.progress.near()
        stale = risk(getattr(trainer, "previous_receipt", {}))
        if final:
            hold = self.publishing and trainer._staleness_manager.held
            actor, engine, reason = FULL, FULL, "publish"
        else:
            actor, engine, hold, reason = limit(choose(ready, active, self.slots, near, stale), self.control)
        await trainer._staleness_manager.restrict(hold)
        state = dict(
            stamp=time.monotonic(),
            step=trainer.global_step,
            actor=actor,
            engine=engine,
            hold=hold,
            reason=reason,
            ready=ready,
            active=active,
            near=near,
            stale=stale,
            control=self.control,
        )
        publish(self.root, state)
        append(self.root / "decisions.jsonl", state)

    async def _loop(self):
        try:
            while not self.stop_requested.is_set():
                try:
                    await asyncio.wait_for(self.stop_requested.wait(), 0.5)
                except asyncio.TimeoutError:
                    await self._tick()
        finally:
            await self._tick(True)

    async def start(self):
        if self.task is not None:
            raise RuntimeError("Duplicate control loop")
        await self._tick()
        self.task = asyncio.create_task(self._loop())

    async def stop(self, publishing=False):
        self.publishing = publishing
        self.stop_requested.set()
        try:
            if self.task is not None:
                await self.task
        finally:
            if not publishing:
                await self.trainer._staleness_manager.restrict(False)
