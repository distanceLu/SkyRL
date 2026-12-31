"""Opt-in independent SWE runs. No change to admission, reward filtering or optimizer."""

import json
import os
import time
from pathlib import Path


def validate_trial(cfg):
    if not os.environ.get("SWE_TRIAL"):
        return
    t = cfg.trainer
    mode = os.environ["SWE_TRIAL"]
    engine = cfg.generator.inference_engine
    placement = (engine.num_engines, engine.tensor_parallel_size, t.placement.policy_num_gpus_per_node)
    static = mode == "static"
    shared = mode in ("partial", "sync", "resident", "scheduled")
    synchronous = mode == "sync"
    if (
        (not shared and mode not in ("static", "fixed", "demand"))
        or os.environ.get("SWE_UNTIL")
        or os.environ.get("SWE_BORROW") != ("1" if mode in ("fixed", "demand") else "0")
        or os.environ.get("SWE_SHARED_QUEUE", "0") != "0"
        or not os.environ.get("SWE_PANEL")
        or t.fully_async.sample_full_batch == synchronous
        or not t.algorithm.zero_variance_filter
        or t.fully_async.enabled == synchronous
        or (synchronous and t.algorithm.dynamic_sampling.type != "filter")
        or (mode == "partial" and (t.ckpt_interval > 0 or t.hf_save_interval > 0))
        or t.fully_async.simulate_training
        or t.placement.colocate_all != shared
        or t.placement.resident_async != (mode in ("resident", "scheduled"))
        or t.fully_async.num_parallel_generation_workers != 16
        or engine.data_parallel_size != 1
        or engine.max_num_seqs not in ((16, 32, 64) if static or shared else (32,))
        or (shared and placement != (2, 2, 4))
        or (not shared and placement != (1, 2, 2) and not (static and placement == (3, 1, 1)))
        or cfg.generator.n_samples_per_prompt != 8
        or t.policy_mini_batch_size != 4
        or t.train_batch_size != 4
        or t.epochs != 1
        or not 1 <= t.max_training_steps <= 512
        or str(t.resume_mode).lower() not in ("none", "resumemode.none")
    ):
        raise ValueError("Independent trials require a fresh 4x8 stream, 16 workers and a supported four-GPU placement")


def choose(mode, ready, near):
    """Decide before an export. The confirmed group count is the native post-filter queue."""
    if mode in ("sync", "partial", "resident", "scheduled") and ready >= 0:
        return 0, 0
    if mode not in ("static", "fixed", "demand") or ready < 0:
        raise ValueError("Unknown mode or negative queue size")
    if mode == "static" or (mode == "demand" and (ready >= 4 or (ready == 3 and near))):
        return 0, 0
    return 16, 4


class Progress:
    """Read only the prefix already written by OpenHands. Retire completed groups."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.pending = {}
        self.failed = set()

    def near(self):
        if not self.path.is_file():
            return False
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                e = json.loads(line)
                key = e["group_id"]
                slot = (key, e["index"])
                if e["event"] == "created":
                    self.failed.discard(slot)
                elif e["event"] == "cancelled":
                    self.pending.pop(key, None)
                    self.failed.add(slot)
                elif e["event"] in ("infrastructure", "timeout"):
                    self.failed.add(slot)
                elif e["event"] == "terminal":
                    scores = self.pending.setdefault(key, {})
                    scores[e["index"]] = int(e["reward"])
                    if len(scores) == 8:
                        del self.pending[key]
                self.offset = stream.tell()
        unavailable = {key for key, index in self.failed}
        return any(
            key not in unavailable and len(v) == 7 and 0 < sum(v.values()) < 7 for key, v in self.pending.items()
        )


def validate_spans(spans, n):
    if not spans or n < 1:
        raise ValueError("Missing version metadata")
    out = []
    pos = 0
    for span in spans:
        version = int(span["version"])
        end = span["end"]
        if span["start"] != pos or end <= pos or end > n or version < 1 or (out and version < out[-1][2]):
            raise ValueError("Invalid span offsets or weight version order")
        out.append([pos, end, version])
        pos = end
    if pos != n:
        raise ValueError("Version spans do not cover the generated tokens")
    return out


def trace(event, **values):
    with (Path(os.environ["SWE_RUN"]) / "trial.jsonl").open("a") as f:
        f.write(
            json.dumps(dict(event=event, time=time.time(), **values), separators=(",", ":"), allow_nan=False) + "\n"
        )


class TrialMixin:
    """Attach to the queue once and inspect it before the next auxiliary weight export."""

    trial = None
    plan = None
    progress = None

    def build_models(self, *args, **kwargs):
        self.trial = os.environ.get("SWE_TRIAL")
        if self.trial:
            self.progress = Progress(Path(os.environ["SWE_RUN"]) / "stages.jsonl")
            self.plan = choose(self.trial, 0, False)
            trace(
                "start",
                mode=self.trial,
                seed=self.cfg.trainer.seed,
                clear_cache=self.cfg.trainer.fully_async.clear_kv_cache_on_weight_sync,
            )
        return super().build_models(*args, **kwargs)

    async def _collect_generation_mini_batch(self, *args, **kwargs):
        if self.trial:
            self.trial_queue = args[0] if args else kwargs["generation_output_group_buffer"]
            trace("wait", step=self.global_step, ready=self.trial_queue.qsize(), plan=self.plan)
        return await super()._collect_generation_mini_batch(*args, **kwargs)

    def plan_next(self, next_version):
        count = self.trial_queue.qsize()
        near = self.progress.near()
        self.plan = choose(self.trial, count, near)
        trace("decision", step=next_version, ready=count, near=near, plan=self.plan)
        return not self.plan[0]

    def _record_decision(self, uid, successes, tokens):
        if (
            self.trial == "demand"
            and self.loan is not None
            and self.release_group == 4
            and 0 < successes < 8
            and self._batch["selection"]["mixed_groups"] == 2
        ):
            count = self.trial_queue.qsize()
            near = self.progress.near()
            if count or near:
                self.release_group = 3
            trace("release_choice", step=self.global_step, ready=count, near=near, release=self.release_group)
        return super()._record_decision(uid, successes, tokens)

    async def _sync_weights_after_training_step(self):
        if self.trial:
            trace("sync", step=self.global_step)
        await super()._sync_weights_after_training_step()
        if self.trial and self.loan is None:
            trace("published", step=self.global_step, version=self.inference_engine_client.weight_version)
            if self.global_step < self.cfg.trainer.max_training_steps:
                self.plan_next(self.global_step + 1)
