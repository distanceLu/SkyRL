"""Instrument identical FSDP updates with optional per-microbatch Green streams."""

import os
import time

import ray
import torch

from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import FSDPPolicyWorkerBase

from .residency import green_streams, owner, root
from .sm_state import FULL, StateReader, append, train_width


class JointPolicy(FSDPPolicyWorkerBase):
    def init_model(self, *args, **kwargs):
        result = super().init_model(*args, **kwargs)
        self.swe_owner = owner("actor")
        self.swe_lanes = green_streams((56,)) if os.environ["SWE_TRIAL"] == "scheduled" else None
        self.swe_reader = StateReader(root())
        self.swe_log = root() / f"actor-{os.getpid()}.jsonl"
        self.swe_calls = 0
        self.swe_last = FULL
        return result

    def forward_backward(self, *args, **kwargs):
        self.swe_calls += 1
        forward = super().forward_backward
        self.swe_pass = "live"
        if os.getenv("SWE_AUDIT") != "1" or self.swe_lanes is None or self.swe_calls != 1:
            return forward(*args, **kwargs)
        from .audit import repeat_backward

        def run(role):
            self.swe_pass = role
            return forward(*args, **kwargs)

        result, checks = repeat_backward(self.model, self.optimizer, run, torch.cuda.current_device())
        append(root() / f"audit-{os.getpid()}.jsonl", dict(rank=self._rank, update=self.swe_calls, **checks))
        self.swe_pass = "live"
        return result

    def _policy_micro(self, index, count, experience, **kwargs):
        start = time.monotonic()
        state = self.swe_reader.sample(start)
        ask = state["actor"] if self.swe_lanes is not None else FULL
        if self.swe_pass != "live":
            ask = 56 if self.swe_pass == "green" else FULL
        width = train_width(ask, index, count)
        if self.swe_last != width:
            # Green streams may hold disjoint allocator pools. Only release
            # this process's unused blocks at a microbatch boundary.
            free, _ = torch.cuda.mem_get_info()
            slack = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if free < 32 * (1 << 30) and slack >= 12 * (1 << 30):
                torch.cuda.empty_cache()
            self.swe_last = width
        base = torch.cuda.current_stream()
        seen = []

        def forward(module, inputs, value):
            if value.requires_grad:
                seen.append(["forward", torch.cuda.current_stream().cuda_stream])
                value.register_hook(backward)

        def backward(gradient):
            seen.append(["backward", torch.cuda.current_stream().cuda_stream])

        def compute():
            target = torch.cuda.current_stream().cuda_stream
            hook = self.model.model.get_output_embeddings().register_forward_hook(forward)
            try:
                answer = self._forward_backward_micro(experience, **kwargs)
                return answer, target
            finally:
                hook.remove()

        if width == FULL:
            (result, target), actual = compute(), FULL
        else:
            (result, target), actual = self.swe_lanes.run(width, compute)
        # References to the full logits never outlive this microbatch.
        matching = {k for k, lane in seen if lane == target}
        restored = torch.cuda.current_stream().cuda_stream == base.cuda_stream
        observed = matching == {"forward", "backward"} and all(lane == target for _, lane in seen)
        append(
            self.swe_log,
            dict(
                rank=self._rank,
                update=self.swe_calls,
                index=index,
                count=count,
                phase=self.swe_pass,
                start=start,
                end=time.monotonic(),
                step=state["step"],
                requested=ask,
                actual=actual,
                reason=state["reason"],
                matched=observed,
                restored=restored,
                allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),
                peak_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            ),
        )
        if not restored or not observed:
            raise RuntimeError("Unexpected model forward/backward stream")
        return result


JointWorker = ray.remote(num_gpus=1)(JointPolicy)
