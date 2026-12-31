"""Worker extension for vLLM 0.33. Only real full CUDA-graph replays are scheduled."""

import hashlib
import json
import os
import time
from functools import wraps

from skyrl.backends.skyrl_train.inference_servers.new_inference_worker_wrap import (
    NewInferenceWorkerWrap,
)

from .residency import ResourceMeter, green_streams, owner, root
from .sm_state import FULL, StateReader


def instrument(manager, meter, state, lanes):
    """The inference worker owns this graph manager for its full lifetime."""
    replay = manager.run_fullgraph

    @wraps(replay)
    def run(*args, **kwargs):
        now = time.monotonic()
        allocation = state.sample(now)
        requested = allocation["engine"] if lanes is not None else FULL
        if requested == FULL:
            result = replay(*args, **kwargs)
            actual = FULL
        else:
            result, actual = lanes.run(requested, lambda: replay(*args, **kwargs))
        meter.tick(allocation["step"], actual, now)
        return result

    manager.run_fullgraph = run


class SweWorkerExtension(NewInferenceWorkerWrap):
    def swe_residency(self, version, audit):
        import torch

        if version == 1:
            self.swe_owner = owner("engine")
            self.swe_meter = ResourceMeter(root() / f"engine-{os.getpid()}.jsonl")
            scheduled = os.environ["SWE_TRIAL"] == "scheduled"
            lanes = green_streams((24, 48)) if scheduled else None
            manager = self.model_runner.cudagraph_manager
            if manager is None or not callable(getattr(manager, "run_fullgraph", None)):
                raise RuntimeError("The resident benchmark requires vLLM V2 CUDA graphs")
            instrument(manager, self.swe_meter, StateReader(root()), lanes)
            self.swe_version = 0
        if version != self.swe_version + 1:
            raise RuntimeError("Unexpected policy version")
        self.swe_meter.flush(time.monotonic())
        self.swe_version = version
        result = dict(
            self.swe_owner,
            version=version,
            peak_bytes=torch.cuda.max_memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
        )
        if audit:
            tensors = self.skyrl_param_digest()
            result.update(
                n=len(tensors),
                digest=hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            )
        return result
