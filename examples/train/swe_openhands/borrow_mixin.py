"""Integration at the fully asynchronous collection and optimizer boundaries."""

import asyncio
import os
import time

from .borrow import LoanRouter
from .replica import ProbeMismatch, Replica
from .steady import cutoff, end_after, window


class BorrowMixin:
    """Keep the native inference client, staleness manager and optimizer intact."""

    loan = None
    replica = None
    stop_at = None
    trial = None
    release_group = 3

    def build_models(self, *args, **kwargs):
        if os.environ.get("SWE_BORROW") != "1":
            return super().build_models(*args, **kwargs)

        # The primary pair is already resident, trainer GPUs are not yet initialized.
        self.stop_at = cutoff(os.environ.get("SWE_UNTIL"))
        self.replica = Replica(self)
        self.replica.launch()
        try:
            result = super().build_models(*args, **kwargs)
            self.replica.record("trainer_built")
            return result
        except BaseException:
            self.replica.stop_process()
            raise

    async def train(self):
        if self.replica is None:
            return await super().train()

        try:
            self.loan = LoanRouter(self.inference_engine_client, self.replica, 32)
            self.generator.client = self.loan
            return await super().train()
        finally:
            if self.loan is not None:
                self.generator.client = self.inference_engine_client
            await self.replica.shutdown()

    async def _activate(self):
        # Do not stall the primary or agent startup while the sidecar warms up.
        if self.replica.client is None:
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self.replica.ready())
                main = tasks.create_task(self.replica._probe(self.inference_engine_client))
            self.replica.primary_probe = main.result()
        if self.late:
            return
        for attempt in range(2):
            try:
                await self.loan.arm(self.global_step)
                if self.late:
                    self.loan.recall("late_activation")
                break
            except ProbeMismatch:
                if (self.stop_at is None and not self.trial) or self.loan.open or not self.replica.sleeping:
                    raise
                # A failed parity check never grants a loan. Keep the primary
                # operational if the second check also fails under batching.
                if self.late or attempt:
                    self.replica.record("skipped_probe", step=self.global_step)
                    return
                self.replica.record("recheck", step=self.global_step)

    async def _collect_generation_mini_batch(self, *args, **kwargs):
        if self.loan is None:
            return await super()._collect_generation_mini_batch(*args, **kwargs)
        if self.stop_at is not None:
            self.loan.wake_after, self.release_group = window(self.global_step, self.cfg.trainer.seed)
            self.replica.record(
                "policy",
                step=self.global_step,
                wake_after=self.loan.wake_after,
                release_group=self.release_group,
                stop_at=self.stop_at,
            )
        if self.trial:
            self.loan.wake_after, self.release_group = self.plan
            self.replica.record(
                "policy",
                step=self.global_step,
                wake_after=self.loan.wake_after,
                release_group=self.release_group,
                trial=self.trial,
            )
        self.replica.record("wait_begin", step=self.global_step)
        self.late = False
        async with asyncio.TaskGroup() as tasks:
            if self.release_group:
                tasks.create_task(self._activate())
            elif self.loan.open or not self.replica.sleeping:
                raise RuntimeError("A primary-only window requires a sleeping replica")
            result = await super()._collect_generation_mini_batch(*args, **kwargs)
            self.late = True
            self.replica.record("batch_ready", step=self.global_step, exhausted=result[2])
            self.loan.recall("exhausted" if result[2] else "batch_ready")
        if result[2]:
            await self.loan.return_before_update()
        return result

    def _record_decision(self, uid, successes, tokens):
        keep = super()._record_decision(uid, successes, tokens)
        if keep and self.loan is not None and self._batch["selection"]["mixed_groups"] == self.release_group:
            self.late = True
            self.loan.recall("three_groups" if self.release_group == 3 else "four_groups")
        return keep

    async def _before_training_step(self):
        if self.loan is not None:
            await self.loan.return_before_update()
            if not self.replica.sleeping:
                raise RuntimeError("Optimizer requires a sleeping replica")
            self.replica.record("train_enter", step=self.global_step, served=self.loan.served.copy())
        return await super()._before_training_step()

    async def _sync_weights_after_training_step(self):
        if self.loan is not None:
            if self.loan.open or not self.replica.sleeping:
                raise RuntimeError("Weight synchronization with an unreturned loan")
            self.replica.record("sync_begin", step=self.global_step)
        await super()._sync_weights_after_training_step()
        if self.loan is not None:
            next_version = self.inference_engine_client.weight_version
            if next_version != self.global_step + 1:
                raise RuntimeError("Unexpected primary publication version")
            self.replica.record("published", step=self.global_step, version=next_version)
            if end_after(self.cfg.trainer, self.global_step, self.stop_at, time.time()):
                self.replica.record("deadline", step=self.global_step, stop_at=self.stop_at)
                return
            if self.global_step < self.cfg.trainer.max_training_steps:
                if (self.trial and self.plan_next(next_version)) or (
                    self.stop_at is not None and window(next_version, self.cfg.trainer.seed) == (0, 0)
                ):
                    self.replica.hold(next_version)
                    return
                t = time.monotonic()
                await self.replica.refresh(next_version)
                self.all_timings["borrow_reload"] = time.monotonic() - t
