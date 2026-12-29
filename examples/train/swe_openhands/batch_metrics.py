"""Driver-side SWE batch measurements. The trainer runs one update at a time."""
import json
import os
import time
import uuid
from collections import deque
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


class BatchMetricsMixin:
    _batch = None

    def _snapshot(self, event, **extra):
        if self._batch is None:
            return
        record = {
            **self._batch, "event": event, "time": time.time(),
            "elapsed_s": time.monotonic() - self._batch_start,
            "timings_s": dict(self.all_timings), **extra,
        }
        with (Path(os.environ["SWE_RUN"]) / "batches.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")

    async def train(self):
        try:
            return await super().train()
        except BaseException as exc:
            self._snapshot("failed", error_type=type(exc).__name__)
            raise


    def _decision(self, uid, rows):
        rewards = rows["rewards"]
        if len(rewards) != self.cfg.generator.n_samples_per_prompt or any(r not in (0, 1) for r in rewards):
            raise ValueError(f"Invalid SWE terminal rewards for {uid}: {rewards}")
        return uid, int(sum(rewards)), sum(map(sum, rows["loss_masks"]))

    def _filter_before_enqueue(self, uid, output):
        # Called on the event loop immediately before put_nowait. Store only
        # scalar counters, never the dropped token arrays or log probabilities.
        if not hasattr(self, "_decisions"):
            self._decisions = deque()
        decision = self._decision(uid, output)
        self._decisions.append(decision)
        return decision[1] in (0, self.cfg.generator.n_samples_per_prompt)

    def _record_decision(self, uid, successes, tokens):
        n = self.cfg.generator.n_samples_per_prompt
        keep = 0 < successes < n
        counts = self._batch["selection"]
        counts["generated_tokens"] += tokens
        counts["episodes"] += n
        counts["successes"] += successes
        if keep:
            counts["mixed_groups"] += 1
        else:
            counts["all_success_groups" if successes else "all_failure_groups"] += 1
            counts["discarded_tokens"] += tokens
            self._discarded.append((uid, successes))
        self._snapshot("group_decision", uid=str(uid), successes=successes, keep=keep)
        return keep

    def _should_keep_group(self, group):
        # Match producer completion order even if it ran ahead during training.
        if not hasattr(self, "_decisions"):
            return self._record_decision(*self._decision(group.uid, group.generator_output))
        while self._decisions:
            decision = self._decisions.popleft()
            if self._record_decision(*decision):
                if decision[0] != group.uid:
                    raise RuntimeError("SWE producer and consumer order differ")
                return True
        raise RuntimeError("Missing SWE producer decision")

    def _num_dropped_groups(self, dropped_groups):
        return len(self._discarded)

    async def _collect_generation_mini_batch(self, *args, **kwargs):
        self._discarded = []
        self._batch_start = time.monotonic()
        self._batch = {"batch_id": uuid.uuid4().hex, "step": self.global_step}
        if self.sample_full_batch:
            self._batch["selection"] = dict.fromkeys((
                "generated_tokens", "episodes", "successes", "mixed_groups",
                "all_success_groups", "all_failure_groups", "discarded_tokens",
            ), 0)
        result = await super()._collect_generation_mini_batch(*args, **kwargs)
        if self.sample_full_batch and result[2]:
            # All producers have exited. Attribute trailing uniform groups once.
            while getattr(self, "_decisions", None):
                if self._record_decision(*self._decisions.popleft()):
                    raise RuntimeError("Unconsumed mixed group at epoch end")
            counts = self._batch["selection"]
            counts["discarded_tokens"] = counts["generated_tokens"]
            self._snapshot("epoch_exhausted")
            self._batch = None
        return result

    def postprocess_generator_output(self, generator_output, *args, **kwargs):
        self._batch["tokens_before_merge"] = sum(generator_output["swe_unmerged_tokens"])
        self._batch["sequences_before_merge"] = sum(generator_output["swe_turn_counts"])
        if self._discarded and kwargs.get("metrics_generator_output") is None:
            # Only rewards and UIDs are read for the all-group reward metrics.
            n = self.cfg.generator.n_samples_per_prompt
            rewards = list(generator_output["rewards"])
            uids = list(args[0] if args else kwargs["uids"])
            kept_mean = sum(rewards) / len(rewards)
            for uid, successes in self._discarded:
                rewards.extend([float(successes == n)] * n)
                uids.extend([uid] * n)
            kwargs.update(metrics_generator_output={"rewards": rewards}, metrics_uids=uids)
            counts = self._batch["selection"]
            dropped_mean = counts["all_success_groups"] / len(self._discarded)
            self.all_metrics.update({
                "swe/episode_reward_mean": sum(rewards) / len(rewards),
                "swe/uniform_group_mean": len(self._discarded) * n / len(rewards),
                "swe_kept/episode_reward_mean": kept_mean,
                "swe_dropped/episode_reward_mean": dropped_mean,
                "reward_dropped/avg_raw_reward": dropped_mean,
                "reward_dropped/mean_positive_reward": dropped_mean,
                f"reward_dropped/avg_pass_at_{n}": dropped_mean,
            })
        return super().postprocess_generator_output(generator_output, *args, **kwargs)

    def convert_to_training_input(self, generator_output, uids):
        batch = super().convert_to_training_input(generator_output, uids)
        # SkyRL appends dummy rows to reach DP divisibility. Never count those as real data.
        n = len(generator_output["response_ids"])
        if n != self.cfg.trainer.train_batch_size * self.cfg.generator.n_samples_per_prompt:
            raise ValueError("Expected exactly one training row per episode")
        attention = batch["attention_mask"][:n]
        self._batch.update(
            sequences_after_merge=n,
            train_tokens=int(attention.sum().item()),
            loss_tokens=int(batch["loss_mask"][:n].sum().item()),
            max_sequence_tokens=int(attention.sum(dim=1).max().item()),
        )
        self.all_metrics.update({f"swe/{k}": v for k, v in self._batch.items()
                                 if k not in ("batch_id", "step", "selection")})
        self._snapshot("prepared")
        return batch

    @contextmanager
    def _measure_call(self, name):
        start = time.monotonic()
        try:
            yield
        finally:
            self.all_timings[name] = self.all_timings.get(name, 0.0) + time.monotonic() - start

    def _execute_forward_pass(self, model, *args, **kwargs):
        with self._measure_call(f"{model}_forward"):
            result = super()._execute_forward_pass(model, *args, **kwargs)
        self._snapshot(f"{model}_forward_done")
        return result

    def instrument_dispatch(self):
        # Wrap only this experiment's driver calls, leaving Ray workers unchanged.
        def timed(method, phase):
            @wraps(method)
            def call(model, *args, **kwargs):
                with self._measure_call(f"{model}_{phase}"):
                    return method(model, *args, **kwargs)
            return call

        self.dispatch.forward_backward_from_staged = timed(
            self.dispatch.forward_backward_from_staged, "forward_backward"
        )
        self.dispatch.optim_step = timed(self.dispatch.optim_step, "optimizer")

    def _fire(self, event_name, **fields):
        if event_name == "on_log" and "trainer/global_step" in fields["logs"]:
            from numbers import Real
            metrics = {k: float(v) for k, v in fields["logs"].items() if isinstance(v, Real)}
            self._snapshot("completed", metrics=metrics)
            self._batch = None
        return super()._fire(event_name, **fields)
