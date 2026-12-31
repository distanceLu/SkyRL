"""Verify physical colocation and attach the existing WEAVER execution streams."""

import asyncio
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import time
from pathlib import Path

from .sm_state import FULL, append, check_placement, publish

PACE_SHA = "bf96c1aeacf455a68d4cdb220f733909d0e249b7e3e466b079aee90f1ec9380d"


def load_pace():
    """Load only the pinned, dependency-free stream module from the WEAVER checkout."""
    path = Path(os.environ["SWE_WEAVER_PACE"]).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PACE_SHA:
        raise ValueError("Unexpected WEAVER pace.py revision")
    spec = importlib.util.spec_from_file_location("weaver_pace", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def green_streams(sizes):
    """Use the Torch 2.14 constructor with WEAVER's stream handoff and driver checks."""
    import torch
    from torch.cuda.green_contexts import GreenContext

    pace = load_pace()
    if sizes not in (pace.SIZES, (56,)) or pace.FULL != FULL:
        raise ValueError("Unsupported SM request")

    class Lanes(pace.Streams):
        def __init__(self):
            self.device = torch.cuda.current_device()
            self.ctx = {}
            self.streams = {}
            self.driver = ctypes.CDLL("libcuda.so.1")
            for count in sizes:
                ctx = GreenContext(num_sms=count, device_id=self.device)
                stream = ctx.Stream()
                if stream.device.index != self.device or pace.bound_sms(self.driver, stream) != count:
                    raise RuntimeError("Unexpected Green Context allocation")
                self.ctx[count] = ctx
                self.streams[count] = stream
            if len({s.cuda_stream for s in self.streams.values()}) != len(sizes):
                raise RuntimeError("Green Context stream alias")

    lanes = Lanes()
    if os.getenv("SWE_AUDIT") == "1":
        # No model state or RNG is used for the stream self-test.
        x = torch.arange(256 * 256, device="cuda").remainder(17).to(torch.bfloat16).view(256, 256)
        correct = x @ x
        for count in sizes:
            value, actual = lanes.run(count, lambda: x @ x)
            if actual != count or not torch.equal(correct, value):
                raise RuntimeError("Green stream self-test failed")
    return lanes


def uuid(s):
    return str(s).lower().removeprefix("gpu-")


def root():
    path = Path(os.environ["SWE_RUN"])
    expected = Path(__file__).resolve().parents[3] / ".swe" / "runs"
    if path.parent != expected or path.resolve(strict=True) != path or path.stat().st_uid != os.getuid():
        raise RuntimeError("Invalid residency journal path")
    return path


def owner(role):
    import torch

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE") != "100" or props.multi_processor_count != FULL:
        raise RuntimeError("The SWE overlap experiment requires full-size H20 MPS clients")
    row = dict(pid=os.getpid(), role=role, device=uuid(props.uuid), count=props.multi_processor_count)
    if row["device"] not in {uuid(x) for x in os.environ["SWE_GPU_UUIDS"].split(",")}:
        raise RuntimeError("Worker is outside the assigned quartet")
    target = root() / f"owner-{role}-{os.getpid()}.json"
    with target.open("x") as fp:
        json.dump(row, fp)
    return row


def mps_clients():
    """Read the current server's client list without modifying any MPS setting."""

    def query(line):
        return subprocess.check_output(["nvidia-cuda-mps-control"], input=line + "\n", text=True, timeout=6).split()

    servers = query("get_server_list")
    if len(servers) != 1 or not servers[0].isdigit():
        raise RuntimeError("Expected one personal MPS server")
    return set(map(int, query("get_client_list " + servers[0])))


def check_replicas(result):
    if len(result) != 2 or any(len(r.get("results", [])) != 2 for r in result):
        raise RuntimeError("Expected two TP2 residency acknowledgements")
    left, right = [r["results"] for r in result]
    if any(
        not x.get("n") or x["n"] != y.get("n") or not x.get("digest") or x["digest"] != y.get("digest")
        for x, y in zip(left, right, strict=True)
    ):
        raise RuntimeError("TP weights do not match across engines")
    return [x["digest"] for x in left]


async def before_resume(client):
    """Called after the last IPC chunk and before any decoded token of the new policy."""
    version = client.weight_version + 1
    audit = os.environ.get("SWE_AUDIT") == "1"
    results = await client._call_all_servers(
        "/collective_rpc",
        {
            "method": "swe_residency",
            "kwargs": {"version": version, "audit": audit},
            "timeout": 180,
        },
    )
    copies = [r.get("body") or {} for r in results.values() if r.get("status") == 200]
    if len(copies) != 2 or any(len(x.get("results", [])) != 2 for x in copies):
        raise RuntimeError("Missing TP workers")
    hashes = check_replicas(copies) if audit else None
    directory = root()
    if version == 1:
        owners = [json.loads(p.read_bytes()) for p in directory.glob("owner-*.json")]
        devices = {uuid(s) for s in os.environ["SWE_GPU_UUIDS"].split(",")}
        clients = await asyncio.to_thread(mps_clients)
        check_placement(owners, devices, clients)
        append(directory / "residency.jsonl", dict(event="placement", owners=owners, matched=8))
    if hashes and getattr(client, "last_hashes", None) == hashes:
        raise RuntimeError("An optimizer update did not change either TP shard")
    client.last_hashes = hashes
    append(
        directory / "residency.jsonl",
        dict(event="ipc", version=version, digests=hashes, replies=[v for c in copies for v in c["results"]]),
    )


class ResourceMeter:
    """Aggregate per-second counters instead of logging each GPU kernel."""

    def __init__(self, path):
        self.path = path
        self.since = time.monotonic()
        self.calls = {}

    def tick(self, version, sm, stamp):
        key = (version, sm)
        self.calls[key] = self.calls.get(key, 0) + 1
        if stamp - self.since >= 1:
            self.flush(stamp)

    def flush(self, stamp):
        if self.calls:
            append(
                self.path,
                dict(
                    first=self.since, last=stamp, launches=[[version, sm, n] for (version, sm), n in self.calls.items()]
                ),
            )
        self.since = stamp
        self.calls.clear()


def compare_probe(ref, other):
    left, right = ref["response_logprobs"][0], other["response_logprobs"][0]
    a, b = ref["response_ids"][0], other["response_ids"][0]
    if (
        len(a) != 8
        or len(b) != 8
        or len(left) != 8
        or len(right) != 8
        or not all(math.isfinite(x) for x in [*left, *right])
    ):
        raise RuntimeError("Invalid policy probe")
    return dict(tokens_match=list(a) == list(b), max_delta=max(abs(x - y) for x, y in zip(left, right, strict=True)))


async def compare_idle(trainer):
    """No live generation, a fixed final policy, and the original probe on each TP pair."""
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import (
        RemoteInferenceClient,
    )

    client = trainer.inference_engine_client
    ids = trainer.tokenizer.encode(
        "Check the result of this test with a concise explanation. Code: 1 + 2 =", add_special_tokens=False
    )
    params = dict(max_tokens=8, temperature=0.0, top_k=-1, top_p=1.0, min_tokens=1, logprobs=1, ignore_eos=True)
    peers = [
        RemoteInferenceClient(
            proxy_url=u, server_urls=[u], data_parallel_size=1, model_name=client.model_name, tokenizer=client.tokenizer
        )
        for u in client.server_urls
    ]
    reference = None
    directory = root()
    widths = (FULL, 24, 48, FULL) if os.environ["SWE_TRIAL"] == "scheduled" else (FULL, FULL)
    try:
        for w in widths:
            await client.pause(mode="abort", clear_cache=True)
            await client.reset_prefix_cache(reset_running_requests=True)
            publish(directory, dict(stamp=time.monotonic(), step=-1, actor=FULL, engine=w, hold=False, reason="probe"))
            # Allow a full reader refresh interval before measuring a new lane.
            await asyncio.sleep(0.25)
            await client.resume()
            replies = await asyncio.gather(
                *(
                    peer.generate(
                        dict(prompt_token_ids=[ids], session_ids=["swe-check"], sampling_params=dict(params)),
                        model=trainer.generator.model,
                    )
                    for peer in peers
                )
            )
            if reference is None:
                reference = replies[0]
            values = [compare_probe(reference, v) for v in replies]
            append(
                directory / "residency.jsonl",
                dict(event="probe", version=client.weight_version, width=w, n=len(ids), comparisons=values),
            )
    finally:
        publish(directory, dict(stamp=time.monotonic(), step=0, actor=FULL, engine=FULL, hold=False, reason="inactive"))
