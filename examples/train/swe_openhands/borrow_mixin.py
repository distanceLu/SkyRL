"""Integration at the fully asynchronous collection and optimizer boundaries."""

import asyncio
import os
import time

from .borrow import LoanRouter
from .replica import Replica


class BorrowMixin:
    """Keep the native inference client, staleness manager and optimizer intact."""

    loan = None
    replica = None

    def build_models(self, *args, **kwargs):
        if os.environ.get("SWE_BORROW") != "1":
            return super().build_models(*args, **kwargs)

        # The primary pair is already resident, trainer GPUs are not yet initialized.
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
        if not self.late:
            await self.loan.arm(self.global_step)
            if self.late:
                self.loan.recall("late_activation")

    async def _collect_generation_mini_batch(self, *args, **kwargs):
        if self.loan is None:
            return await super()._collect_generation_mini_batch(*args, **kwargs)
        self.replica.record("wait_begin", step=self.global_step)
        self.late = False
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._activate())
            result = await super()._collect_generation_mini_batch(*args, **kwargs)
            self.late = True
            self.replica.record("batch_ready", step=self.global_step, exhausted=result[2])
            self.loan.recall("exhausted" if result[2] else "batch_ready")
        if result[2]:
            await self.loan.return_before_update()
        return result

    def _record_decision(self, uid, successes, tokens):
        keep = super()._record_decision(uid, successes, tokens)
        if keep and self.loan is not None and self._batch["selection"]["mixed_groups"] == 3:
            self.late = True
            self.loan.recall("three_groups")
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
            if self.global_step < self.cfg.trainer.max_training_steps:
                t = time.monotonic()
                await self.replica.refresh(next_version)
                self.all_timings["borrow_reload"] = time.monotonic() - t
