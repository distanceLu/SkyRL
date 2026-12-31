"""A private, sleeping TP2 vLLM replica on the FSDP device pair.

The primary remains the sole target of SkyRL's normal NCCL sync. A borrowed
replica has its own data-plane client. It cannot serve the next update until
a new BF16 export has been loaded and checked against the primary.
"""

import asyncio
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from .borrow import choose_device_pair


def memory(devices):
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            ",".join(map(str, devices)),
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return {int(i): int(n) for i, n in (r.split(",") for r in text.splitlines())}


class ProbeMismatch(RuntimeError):
    """The current snapshot is not eligible for sampling."""


def validate(cfg):
    from .steady import cutoff

    t = cfg.trainer
    stop = cutoff(os.environ.get("SWE_UNTIL"))
    if stop is not None:
        if (
            stop <= time.time()
            or t.max_training_steps != 512
            or t.epochs != 1
            or t.fully_async.num_parallel_generation_workers != 16
            or t.ckpt_interval < 1
        ):
            raise ValueError("Expected future timezone-aware stop, one epoch, 16 workers and a 512-step ceiling")
    engine = cfg.generator.inference_engine
    if (
        t.strategy != "fsdp"
        or t.placement.policy_num_gpus_per_node != 2
        or t.placement.colocate_all
        or engine.num_engines != 1
        or engine.tensor_parallel_size != 2
        or engine.max_num_seqs != 32
        or t.train_batch_size != 4
        or cfg.generator.n_samples_per_prompt != 8
        or (stop is None and not os.environ.get("SWE_TRIAL") and t.max_training_steps not in (1, 2))
        or not os.environ.get("SWE_PANEL")
        or os.environ.get("SWE_SHARED_QUEUE", "0") != "0"
        or t.fully_async.simulate_training
    ):
        raise ValueError("Borrowing requires the verified 2+2 SWE panel with 4x8 groups, TP2 and 32 slots")
    if t.max_training_steps > 1 and t.hf_export_dtype != "bfloat16":
        raise ValueError("Use bfloat16 exports for multi-step borrowing")
    if str(t.resume_mode).lower() not in ("none", "resumemode.none"):
        raise ValueError("Borrowing must start from shared model weights with resume_mode=none")
    if Path(t.policy.model.path).resolve() != Path(os.environ["MODEL"]).resolve():
        raise ValueError("Different policy sources")


def server_command(model, socket_path, kv, seed):
    return [
        sys.executable,
        "-B",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model,
        "--uds",
        str(socket_path),
        "--tensor-parallel-size",
        "2",
        "--distributed-executor-backend",
        "mp",
        "--kv-cache-memory-bytes",
        str(kv * 1024**3),
        "--gpu-memory-utilization",
        "0.46",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "8192",
        "--max-model-len",
        "32768",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--enable-sleep-mode",
        # The standard CLI disables SkyRL's /inference/v1/generate by default.
        "--enable-scale-out",
        "--logprobs-mode",
        "processed_logprobs",
        "--generation-config",
        "vllm",
        "--dtype",
        "bfloat16",
        "--seed",
        str(seed),
    ]


def child_env(devices):
    # No Ray credentials, runtime keys, Docker configuration or agent tokens.
    keys = (
        "PATH",
        "HOME",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "HF_HOME",
        "LANG",
        "VLLM_CACHE_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_CACHE_PATH",
    )
    env = {k: os.environ[k] for k in keys if k in os.environ}
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(map(str, devices)),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_SERVER_DEV_MODE="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        NCCL_CUMEM_ENABLE="0",
    )
    return env


def connected_view(primary, session):
    """Use precisely SkyRL's raw-token generation and detokenization on the private socket."""
    from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteGenerateClient

    view = copy(primary)
    view.proxy_url = "http://localhost"
    if os.environ.get("SWE_TRIAL"):
        from .tagged import TaggedGenerateClient

        view._generate_client = TaggedGenerateClient(proxy_url=view.proxy_url)
        view._generate_client.role = 1
    else:
        view._generate_client = RemoteGenerateClient(proxy_url=view.proxy_url)
    view._generate_client._sessions[asyncio.get_running_loop()] = session
    return view


class Replica:
    held_version = None

    def __init__(self, trainer):
        validate(trainer.cfg)
        self.trainer = trainer
        self.primary = trainer.inference_engine_client
        self.model = trainer.generator.model
        self.root = Path(os.environ["SWE_RUN"])
        if (
            self.root.resolve() != self.root
            or self.root.stat().st_uid != os.getuid()
            or self.root.stat().st_mode & 0o077
            or not self.root.is_relative_to(Path.cwd() / ".swe/runs")
        ):
            raise PermissionError("Use a private run directory owned by the training account")
        self.kv = int(os.environ.get("SWE_BORROW_KV_GIB", "40"))
        if self.kv not in (24, 40):
            raise ValueError("Unsupported KV size")
        self.socket = self.root / "replica.sock"
        if self.socket.exists() or self.socket.is_symlink() or len(os.fsencode(self.socket)) >= 104:
            raise ValueError("Invalid private replica socket path")
        self.gpus = list(map(int, os.environ["SWE_GPU_IDS"].split(",")))
        self.pair = choose_device_pair(os.environ["SWE_GPU_IDS"], memory(self.gpus))
        self.child = None
        self.session = None
        self.client = None
        self.version = 0
        self.sleeping = False
        self.reference = None
        self.probe_ids = trainer.tokenizer.encode(
            "Check the result of this test with a concise explanation. Code: 1 + 2 =", add_special_tokens=False
        )
        self.pending_bind = False
        self.primary_probe = None
        self.monitor = None

    def record(self, event, **values):
        line = dict(event=event, time=time.time(), mono=time.monotonic(), **values)
        with (self.root / "loan.jsonl").open("a") as f:
            f.write(json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n")

    def launch(self):
        cmd = server_command(
            self.trainer.cfg.trainer.policy.model.path, self.socket, self.kv, self.trainer.cfg.trainer.seed + 10000
        )
        self.started = time.monotonic()
        self.record("launch", gpu_ids=self.pair, kv_gib=self.kv, cap=32, usage=memory(self.gpus))
        with (self.root / "replica.log").open("x") as f:
            self.child = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=child_env(self.pair),
                umask=0o077,
            )

    def stop_process(self):
        proc = self.child
        if proc is None:
            return
        t = time.monotonic()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                # Private process group created by this launch only.
                if proc.poll() is None and os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=15)
        self.record("shutdown", returncode=proc.returncode, shutdown_s=time.monotonic() - t)

    async def _http(self, method, path, body=None, timeout=150):
        async with self.session.request(method, "http://localhost" + path, json=body, timeout=timeout) as r:
            r.raise_for_status()
            return await r.json(content_type=None) if r.content_length != 0 else {}

    async def _usage(self):
        return await asyncio.to_thread(memory, self.gpus)

    async def ready(self):
        import aiohttp

        t = time.monotonic()
        self.session = aiohttp.ClientSession(
            connector=aiohttp.UnixConnector(path=str(self.socket), limit=64, keepalive_timeout=2),
            timeout=aiohttp.ClientTimeout(total=240),
            trust_env=False,
        )
        while True:
            if self.child.poll() is not None:
                raise RuntimeError(f"Replica exited at startup: {self.child.returncode}. Check replica.log")
            if time.monotonic() - self.started > 720:
                raise TimeoutError("Replica startup timeout")
            if self.socket.is_socket():
                if self.socket.stat().st_uid != os.getuid():
                    raise PermissionError("Socket owner changed")
                try:
                    async with self.session.get("http://localhost/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except (aiohttp.ClientConnectionError, asyncio.TimeoutError):
                    pass
            await asyncio.sleep(0.3)
        cold = time.monotonic() - self.started
        exposed = time.monotonic() - t
        self.client = connected_view(self.primary, self.session)
        if os.environ.get("SWE_TRIAL"):
            await self._http("POST", "/update_weight_version", dict(new_version="1"))
        self.monitor = asyncio.create_task(self._monitor())
        self.record("ready", cold_s=cold, health_wait_s=exposed, usage=await self._usage())
        self.reference = await self._probe(self.client)
        await self.sleep()
        self.version = 1
        self.pending_bind = True
        self.record("primed", version=1, prepare_s=time.monotonic() - t, elapsed_s=time.monotonic() - self.started)

    async def _monitor(self):
        from .swe_tb import engine_metrics

        previous = None
        while True:
            try:
                async with self.session.get("http://localhost/metrics", timeout=3) as r:
                    r.raise_for_status()
                    values, previous = engine_metrics(await r.text(), time.time(), previous)
                self.record("engine", **values)
            except Exception as exc:
                self.record("metrics_error", error=type(exc).__name__)
            await asyncio.sleep(5)

    async def _probe(self, client):
        params = dict(max_tokens=8, temperature=0.0, top_k=-1, top_p=1.0, min_tokens=1, logprobs=1, ignore_eos=True)
        batch = dict(prompt_token_ids=[self.probe_ids], session_ids=["swe-check"], sampling_params=params)
        async with asyncio.timeout(210):
            reply = await client.generate(batch, model=self.model)
        ids = reply["response_ids"][0]
        logps = reply["response_logprobs"][0]
        if len(ids) != 8 or len(logps) != 8 or not all(math.isfinite(x) for x in logps):
            raise RuntimeError("Empty or invalid policy probe")
        return ids, logps

    async def bind(self, version):
        if (
            self.held_version is not None
            or self.version != version
            or self.primary.weight_version != version
            or not self.sleeping
        ):
            raise RuntimeError("Cannot bind a stale or active replica")
        if self.pending_bind:
            start = time.monotonic()
            ids, lp = self.primary_probe if self.primary_probe is not None else await self._probe(self.primary)
            self.primary_probe = None
            ref, rlp = self.reference
            same = list(ids) == list(ref)
            delta = max(abs(x - y) for x, y in zip(lp, rlp))
            self.record(
                "parity",
                version=version,
                match=same,
                max_logp=delta,
                probe_s=time.monotonic() - start,
                probe_sha=hashlib.sha256(json.dumps(list(ref)).encode()).hexdigest(),
            )
            if not same or delta > 0.08:
                raise ProbeMismatch("Primary and replica probe mismatch")
            self.client._weight_version = version
            self.pending_bind = False

    async def sleep(self):
        t = time.monotonic()
        if self.sleeping:
            raise RuntimeError("Repeated sleep")
        await self._http("POST", "/sleep?level=1&mode=wait")
        if not (await self._http("GET", "/is_sleeping"))["is_sleeping"]:
            raise RuntimeError("Replica did not sleep")
        duration = time.monotonic() - t
        self.sleeping = True
        usage = await self._usage()
        self.record("sleep", seconds=duration, usage=usage, version=self.version)
        if max(usage[i] for i in self.pair) > 75000:
            raise RuntimeError("Unexpected residual training GPU memory use after sleep")

    async def wake(self):
        t = time.monotonic()
        if not self.sleeping:
            raise RuntimeError("Repeated wake")
        reply = await self._http("POST", "/wake_up")
        if reply.get("status") != "awake" or (await self._http("GET", "/is_sleeping"))["is_sleeping"]:
            raise RuntimeError("Replica did not wake")
        duration = time.monotonic() - t
        self.sleeping = False
        self.record("awake", seconds=duration, version=self.version, usage=await self._usage())

    def hold(self, version):
        """Advance the acknowledged version; never relabel the loaded snapshot."""
        last = self.version if self.held_version is None else self.held_version
        if not self.sleeping or last < self.version or last + 1 != version or self.primary.weight_version != version:
            raise RuntimeError("Invalid primary-only version transition")
        self.held_version = version
        self.record("primary_only", version=version, asleep_version=self.version)

    def check_reload(self, version):
        expected = self.version + 1
        if self.held_version is not None:
            if self.held_version < expected:
                raise RuntimeError("Unexpected skipped version")
            expected = self.held_version + 1
        if not self.sleeping or expected != version or self.primary.weight_version != version:
            raise RuntimeError("Unexpected policy transition")

    async def refresh(self, version):
        self.check_reload(version)
        t = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="policy-", dir=self.root) as tmp:
            target = Path(tmp) / "snapshot"
            await asyncio.to_thread(self.trainer.dispatch.save_hf_model, "policy", str(target), self.trainer.tokenizer)
            size = sum(p.stat().st_size for p in target.glob("*.safetensors"))
            if not size:
                raise RuntimeError("Missing BF16 weights")
            export = time.monotonic() - t
            await self.wake()
            send = time.monotonic()
            response = await self._http(
                "POST",
                "/collective_rpc",
                dict(method="reload_weights", kwargs={"weights_path": str(target)}, timeout=180),
                timeout=200,
            )
            if len(response.get("results", [])) != 2:
                raise RuntimeError("Reload did not finish on both shards")
            transfer = time.monotonic() - send
            if os.environ.get("SWE_TRIAL"):
                await self._http("POST", "/update_weight_version", dict(new_version=str(version)))
            self.reference = await self._probe(self.client)
            await self.sleep()
            self.version = version
            self.held_version = None
            self.pending_bind = True
        self.record(
            "refresh", version=version, export_s=export, load_s=transfer, bytes=size, seconds=time.monotonic() - t
        )

    async def shutdown(self):
        if self.monitor is not None:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        if self.session is not None:
            await self.session.close()
        await asyncio.to_thread(self.stop_process)
