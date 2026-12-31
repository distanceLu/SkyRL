"""Group-wise OpenHands adapter for SkyRL's synchronous dynamic_sampling=filter."""

import asyncio
import time
import uuid
from functools import wraps

from skyrl.train.fully_async_trainer import SkipGenerationGroup
from skyrl.train.generators.utils import concatenate_generator_outputs

from .trial import trace


def groups(batch, n):
    """Split only the row fields. Each OpenHands call uses one task image."""
    if not batch["trajectory_ids"] or len(batch["trajectory_ids"]) % n:
        raise ValueError("Incomplete SWE batch")
    for i in range(0, len(batch["trajectory_ids"]), n):
        part = dict(batch)
        for key in ("prompts", "env_classes", "env_extras", "trajectory_ids"):
            part[key] = batch[key][i : i + n]
        ids = part["trajectory_ids"]
        if len({t.instance_id for t in ids}) != 1 or [t.repetition_id for t in ids] != list(range(n)):
            raise ValueError("Synchronous input must be grouped by task and repetition")
        yield part


class SyncGroups:
    """Keep the native synchronous step, barrier, filtering, sleep and IPC."""

    def build_models(self, *args, **kwargs):
        super().build_models(*args, **kwargs)
        publish = self.dispatch.save_weights_for_sampler

        @wraps(publish)
        async def timed(*args, **kwargs):
            step = self.global_step
            if step:
                trace("sync", step=step)
            await publish(*args, **kwargs)
            if step:
                trace("published", step=step, version=self.inference_engine_client.weight_version)
                if step < self.cfg.trainer.max_training_steps:
                    trace("decision", step=step + 1, ready=0, near=False, plan=[0, 0])

        self.dispatch.save_weights_for_sampler = timed

    async def generate(self, input_batch):
        if self._batch is None:
            self._discarded = []
            self._batch_start = time.monotonic()
            self._batch = dict(
                batch_id=uuid.uuid4().hex,
                step=self.global_step,
                selection=dict.fromkeys(
                    (
                        "generated_tokens",
                        "episodes",
                        "successes",
                        "mixed_groups",
                        "all_success_groups",
                        "all_failure_groups",
                        "discarded_tokens",
                        "overflow_groups",
                    ),
                    0,
                ),
            )
            trace("wait", step=self.global_step, ready=0, plan=[0, 0])
        n = self.cfg.generator.n_samples_per_prompt

        async def run(group):
            try:
                return await self.generator.generate(group)
            except SkipGenerationGroup:
                return None

        parts = list(groups(input_batch, n))
        async with asyncio.TaskGroup() as pool:
            jobs = [pool.create_task(run(part)) for part in parts]
        rows = []
        counts = self._batch["selection"]
        for part, job in zip(parts, jobs, strict=True):
            group = job.result()
            if group is None:
                continue
            if group["trajectory_ids"] != part["trajectory_ids"]:
                raise RuntimeError("Generator changed synchronous row order")
            uid, successes, tokens = self._decision(part["trajectory_ids"][0].instance_id, group)
            # SkyRL truncates mixed groups after reaching its fixed target. Charge
            # their generation and wall time but never credit those tokens to loss.
            if 0 < successes < n and counts["mixed_groups"] == self.cfg.trainer.train_batch_size:
                counts["overflow_groups"] += 1
                counts["generated_tokens"] += tokens
                counts["discarded_tokens"] += tokens
                counts["episodes"] += n
                counts["successes"] += successes
                self._snapshot("overflow", uid=str(uid), successes=successes)
            else:
                self._record_decision(uid, successes, tokens)
            rows.append(group)
        if not rows:
            raise RuntimeError("All synchronous groups were unscorable")
        result = concatenate_generator_outputs(rows)
        self.all_metrics.update(result.pop("rollout_metrics") or {})
        return result

    def handle_dynamic_sampling(self, generator_output, uids):
        # The driver supplies pre-rollout UIDs, including infrastructure failures.
        live = [t.instance_id for t in generator_output["trajectory_ids"]]
        if not set(live) <= set(uids):
            raise RuntimeError("Unknown task returned at synchronous barrier")
        output, kept, more = super().handle_dynamic_sampling(generator_output, live)
        if not more:
            expected = self.cfg.trainer.train_batch_size * self.cfg.generator.n_samples_per_prompt
            if len(kept) != expected or len(set(kept)) != self.cfg.trainer.train_batch_size:
                raise RuntimeError("Unexpected number of retained SWE groups")
            if [t.instance_id for t in output["trajectory_ids"]] != kept:
                raise RuntimeError("Dynamic sampling misaligned SWE identities")
            self._snapshot("barrier")
        return output, kept, more
