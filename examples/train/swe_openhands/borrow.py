"""Route whole SWE turns onto the two waiting FSDP GPUs. Only one controller loop."""

import asyncio
import hashlib
import json
import math
import time


def choose_device_pair(gpu_ids, used):
    """Reject an unverified mapping or any unexplained allocation before starting FSDP."""
    devices = [int(i) for i in gpu_ids.split(",")]
    if len(devices) != 4 or len(set(devices)) != 4 or set(used) != set(devices):
        raise ValueError("Four assigned GPU IDs must match the local memory query")
    occupied = [i for i in devices if used[i] >= 90000]
    empty = [i for i in devices if used[i] <= 1024]
    if len(occupied) != 2 or len(empty) != 2:
        raise ValueError(f"Expected one loaded TP2 primary and two unused training GPUs, got {used}")
    return empty


class LoanRouter:
    """Pass through to the primary except during a version-checked collection window.

    Primary requests are never cancelled to rebalance. A turn that has started stays
    on its endpoint. Closing admission is synchronous, before any await. The
    optimizer can proceed only after the auxiliary HTTP calls and sleep complete.
    """

    def __init__(self, primary, service, capacity):
        if capacity < 1:
            raise ValueError("Invalid per-engine capacity")
        self.primary = primary
        self.service = service
        self.capacity = capacity
        self.wake_after = capacity
        self.live = [0, 0]
        self.served = [0, 0]
        self.last = {}
        self.empty = asyncio.Event()
        self.empty.set()
        self.open = False
        self.waking = None
        self.returning = None
        self.version = None
        self.window = 0
        self.track = 0

    async def arm(self, step):
        if self.open or self.live[1] or (self.returning is not None and not self.returning.done()):
            raise RuntimeError("Borrow window still active")
        if self.primary.weight_version != step:
            raise RuntimeError("Primary weight version is not the expected collection step")
        await self.service.bind(step)
        if self.service.client.weight_version != step:
            raise RuntimeError("No matching replica version")
        self.waking = None
        self.returning = None
        self.last.clear()
        self.version = step
        self.window += 1
        self.open = True
        self.service.record("armed", version=step, window=self.window, primary_inflight=self.live[0])

    def recall(self, reason):
        if not self.open:
            return
        self.open = False
        self.service.record("recall", reason=reason, version=self.version, window=self.window, live=self.live.copy())
        self.returning = asyncio.create_task(self._drain())

    async def _drain(self):
        start = time.monotonic()
        if self.waking is not None:
            await asyncio.shield(self.waking)
            await self.empty.wait()
            self.service.record("drained", window=self.window, drain_s=time.monotonic() - start)
            await self.service.sleep()
        self.service.record(
            "returned",
            version=self.version,
            window=self.window,
            seconds=time.monotonic() - start,
            used=self.waking is not None,
            live=self.live.copy(),
        )

    async def return_before_update(self):
        self.recall("batch_ready")
        since = time.monotonic()
        if self.returning is not None:
            await asyncio.wait_for(asyncio.shield(self.returning), timeout=360)
        if self.live[1] or self.open:
            raise RuntimeError("Cannot train while borrowed requests remain")
        self.service.record("barrier", window=self.window, visible_s=time.monotonic() - since, live=self.live.copy())

    def _select(self, sid):
        if not self.open or self.waking is None:
            return 0
        if self.live[1] >= self.capacity:
            return 0
        if self.live[0] >= self.capacity:
            return 1
        # Keep prefix affinity unless one engine has at least eight more outstanding RPCs.
        if sid in self.last and abs(self.live[1] - self.live[0]) < 8:
            return self.last[sid]
        return int(self.live[1] < self.live[0])

    async def generate(self, batch, model):
        if len(batch["prompt_token_ids"]) != 1 or len(batch["session_ids"]) != 1:
            raise ValueError("Expected one turn per RPC")
        sid = batch["session_ids"][0]
        self.track += 1
        req = self.track
        arrival = time.time()
        if self.open and self.primary.weight_version != self.version:
            raise RuntimeError("Unexpected primary version change during borrowing")
        if self.open and self.waking is None and self.live[0] >= self.wake_after:
            self.service.record("trigger", version=self.version, window=self.window, primary_inflight=self.live[0])
            self.waking = asyncio.create_task(self.service.wake())
        if self.open and self.waking is not None:
            await asyncio.shield(self.waking)
        which = self._select(sid)
        version = self.primary.weight_version
        if which and not (version == self.service.client.weight_version == self.version):
            raise RuntimeError("Attempt to serve a stale replica version")
        endpoint = self.service.client if which else self.primary
        self.last[sid] = which
        self.live[which] += 1
        if which:
            self.empty.clear()
        window = self.window
        self.service.record(
            "admit",
            request=req,
            id=sid,
            replica=which,
            window=window,
            version=version,
            arrival=arrival,
            inputs=len(batch["prompt_token_ids"][0]),
            live=self.live.copy(),
        )
        try:
            result = await endpoint.generate(batch, model=model)
            if which and self.primary.weight_version != version:
                raise RuntimeError("Weight version changed during borrowed call")
            ids = result["response_ids"][0]
            logs = result["response_logprobs"][0]
            if len(ids) != len(logs) or not ids or not all(math.isfinite(v) for v in logs):
                raise RuntimeError("Incomplete tokens or logprobs")
            digest = hashlib.sha256(json.dumps([ids, logs], separators=(",", ":")).encode()).hexdigest()
            self.served[which] += 1
            self.service.record(
                "response",
                request=req,
                id=sid,
                replica=which,
                window=window,
                version=version,
                complete_version=self.primary.weight_version,
                tokens=len(ids),
                sha=digest,
            )
            return result
        except BaseException as exc:
            self.service.record(
                "interrupted", request=req, id=sid, replica=which, window=window, error=type(exc).__name__
            )
            raise
        finally:
            self.live[which] -= 1
            if which and self.live[1] == 0:
                self.empty.set()
