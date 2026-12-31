"""SkyRL episode-level GRPO with the original v0 CodeAct agent and verifier."""

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from .images import InfrastructureError, reason, request_image


def flatten(episodes, ids):
    """Emit one row per trajectory, with zero loss on environment tokens."""
    rows = {
        k: []
        for k in (
            "prompt_token_ids",
            "response_ids",
            "loss_masks",
            "rollout_logprobs",
            "trajectory_ids",
            "stop_reasons",
            "rewards",
            "trajectory_generation_times",
            "swe_turn_counts",
            "swe_unmerged_tokens",
        )
    }
    for (turns, reward, duration), tid in zip(episodes, ids, strict=True):
        if not turns or reward not in (0, 1):
            raise ValueError("No generated action or invalid terminal reward")
        initial = turns[0][0]
        history = list(initial)
        mask, logprobs = [], []
        unmerged = 0
        for prompt, response, logs, stop_reason in turns:
            if not response or len(response) != len(logs) or len(prompt) + len(response) > 32768:
                raise ValueError("Invalid turn length or missing behavior logprobs")
            if prompt[: len(history)] != history:
                raise ValueError("Non-append-only rollout: cannot align behavior logprobs")
            gap = len(prompt) - len(history)
            mask.extend([0] * gap + [1] * len(response))
            logprobs.extend([0.0] * gap + list(logs))
            history = prompt + response
            unmerged += len(history)
        values = (
            initial,
            history[len(initial) :],
            mask,
            logprobs,
            tid,
            stop_reason,
            float(reward),
            duration,
            len(turns),
            unmerged,
        )
        for key, value in zip(rows, values, strict=True):
            rows[key].append(value)
    return rows


class SandboxStartError(InfrastructureError):
    pass


def action_text(text, thinking, truncated):
    """Expose only the final answer to tools, leaving sampled IDs and logprobs intact."""
    if not thinking:
        return text
    reasoning, end, action = text.partition("</think>")
    if end:
        return action.lstrip()
    if truncated or "<think>" in reasoning:
        return ""
    return text


class OpenHandsGenerator:
    def __init__(self, client, model, *, thinking=False, response_limit=1536, validation=False):
        self.thinking = thinking
        self.response_limit = response_limit
        self.client, self.model = client, model
        limit = int(os.environ.get("EPISODES", "128"))
        if limit < 1:
            raise ValueError("EPISODES must be positive")
        self.slots = asyncio.Semaphore(limit)
        self.validation = validation
        self.directory = Path(os.environ["SWE_RUN"])
        if validation:
            self.directory = self.directory / "validation"
        self.directory.mkdir(parents=True, exist_ok=True)

    async def episode(self, instance, params, version, image, trace=None):
        for attempt in range(5):
            try:
                return await self._episode(instance, params, version, image, trace)
            except SandboxStartError as exc:
                if attempt == 4:
                    raise
                print(f"{exc} Retrying sandbox startup ({attempt + 1}/4)", flush=True)
                await asyncio.sleep(2**attempt)

    async def _episode(self, instance, params, version, image, trace=None):
        async with self.slots:
            start = time.monotonic()
            sid = uuid.uuid4().hex
            turns = []

            def stage(name, result=None):
                if trace is not None:
                    from .panel import trace_stage

                    trace_stage(self.directory, name, sid, trace[0], instance["instance_id"], trace[1], version, result)

            stage("created")
            with (self.directory / f"{sid}.log").open("w") as log:
                env = {
                    k: os.environ[k]
                    for k in (
                        "HOME",
                        "PATH",
                        "LD_PRELOAD",
                        "MODEL",
                        "ALLHANDS_API_KEY",
                        "SANDBOX_REMOTE_RUNTIME_API_URL",
                        "EVAL_DOCKER_IMAGE_PREFIX",
                    )
                    if k in os.environ
                }
                env.update(
                    SWE_RUN=str(self.directory.resolve()),
                    TMPDIR=str(self.directory.resolve()),
                    SWE_THINKING=str(int(self.thinking)),
                    SWE_RESPONSE_LIMIT=str(self.response_limit),
                    SWE_IMAGE=image,
                    SWE_STRICT_VERIFY="1",
                    SWE_VALIDATING=str(int(self.validation)),
                    SWE_EPISODE_V2="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                    PYTHONPATH=os.environ["LEGACY_ROOT"],
                )
                proc = await asyncio.create_subprocess_exec(
                    os.environ["AGENT_PYTHON"],
                    str(Path(__file__).with_name("episode.py")),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=log,
                    limit=2**21,
                    env=env,
                    cwd=os.environ["LEGACY_ROOT"],
                )
                try:
                    deadline = asyncio.timeout(7200)
                    async with deadline:
                        proc.stdin.write((json.dumps(instance, default=lambda x: x.tolist()) + "\n").encode())
                        await proc.stdin.drain()
                        while line := await proc.stdout.readline():
                            packet = json.loads(line)
                            if "infra_error" in packet:
                                raise InfrastructureError(f"{sid}: {packet['infra_error']}")
                            if "reward" in packet:
                                if not turns:
                                    raise SandboxStartError(f"No model action. See {sid}.log")
                                if await proc.wait():
                                    raise InfrastructureError(f"Agent shutdown failed: {sid}")
                                elapsed = time.monotonic() - start
                                packet.update(
                                    scheduled_step=version,
                                    instance_id=instance["instance_id"],
                                    seconds=elapsed,
                                    time=time.time(),
                                    tokens=sum(len(t[1]) for t in turns),
                                    turns=len(turns),
                                    id=sid,
                                )
                                stage("terminal", packet)
                                return turns, packet, elapsed
                            prompt = packet["prompt"]
                            requested = time.time()
                            out = await self.client.generate(
                                dict(prompt_token_ids=[prompt], session_ids=[sid], sampling_params=dict(params)),
                                model=self.model,
                            )
                            turns.append(
                                (prompt, out["response_ids"][0], out["response_logprobs"][0], out["stop_reasons"][0])
                            )
                            if os.environ.get("SWE_TRACE_TIMES") == "1":
                                from .single_case import trace_turn

                                trace_turn(
                                    self.directory,
                                    sid,
                                    version,
                                    len(turns),
                                    prompt,
                                    turns[-1][1],
                                    turns[-1][2],
                                    requested,
                                    time.time(),
                                )
                            text = action_text(
                                out["responses"][0],
                                self.thinking,
                                len(out["response_ids"][0]) >= self.response_limit
                                or out["stop_reasons"][0] == "length",
                            )
                            proc.stdin.write(
                                (json.dumps({"text": text, "ids": out["response_ids"][0]}) + "\n").encode()
                            )
                            await proc.stdin.drain()
                        if not turns:
                            raise SandboxStartError(f"OpenHands failed before generation. See {sid}.log")
                        raise InfrastructureError(f"OpenHands exited before verification. See {sid}.log")
                except asyncio.CancelledError:
                    stage("cancelled")
                    raise
                except InfrastructureError:
                    stage("infrastructure")
                    raise
                except TimeoutError as exc:
                    stage("timeout")
                    if not deadline.expired():
                        raise
                    raise InfrastructureError(f"Episode timed out. See {sid}.log") from exc
                except (BrokenPipeError, ConnectionResetError) as exc:
                    if proc.returncode is None and not proc.stdout.at_eof():
                        raise
                    raise InfrastructureError(f"Agent pipe closed. See {sid}.log") from exc
                finally:
                    if proc.returncode is None:
                        proc.stdin.close()
                        try:
                            await asyncio.wait_for(proc.wait(), 10)
                        except TimeoutError:
                            proc.kill()
                            await proc.wait()

    async def generate(self, input_batch):
        from skyrl.train.fully_async_trainer import SkipGenerationGroup
        from skyrl.train.generators.utils import get_rollout_metrics

        uid = input_batch["env_extras"][0]["instance"]["instance_id"]
        step = input_batch["batch_metadata"].global_step
        failures = []
        group_id = uuid.uuid4().hex
        panel = bool(os.environ.get("SWE_PANEL"))
        try:
            image = await request_image(uid)
            async with asyncio.TaskGroup() as group:
                jobs = [
                    group.create_task(
                        self.episode(
                            extra["instance"],
                            input_batch["sampling_params"],
                            step,
                            image,
                            (group_id, index) if panel else None,
                        )
                    )
                    for index, extra in enumerate(input_batch["env_extras"])
                ]
        except* InfrastructureError as errors:
            failures.extend(reason(exc) for exc in errors.exceptions)
        if failures:
            event = dict(
                time=time.time(),
                instance_id=uid,
                scheduled_step=step,
                group_size=len(input_batch["env_extras"]),
                reasons=failures,
            )
            with (self.directory / "infra_failures.jsonl").open("a") as out:
                out.write(json.dumps(event) + "\n")
            raise SkipGenerationGroup(f"{uid}: {failures[0]}")

        results = [job.result() for job in jobs]
        episodes = [(turns, packet["reward"], elapsed) for turns, packet, elapsed in results]
        rows = flatten(episodes, input_batch["trajectory_ids"])
        if os.environ.get("SWE_TRACE_TIMES") == "1":
            for idx, (_, packet, _) in enumerate(results):
                packet.update(
                    group_id=group_id,
                    trajectory_id=str(input_batch["trajectory_ids"][idx]),
                    loss_tokens=sum(rows["loss_masks"][idx]),
                )
                if packet["loss_tokens"] != packet["tokens"]:
                    raise RuntimeError("SWE loss mask does not match the generated tokens")
        with (self.directory / "episodes.jsonl").open("a") as out:
            for _, packet, _ in results:
                print(json.dumps(dict(packet, group_size=len(results))), file=out)
        rows["rollout_metrics"] = get_rollout_metrics(
            [[token for turn in turns for token in turn[1]] for turns, _, _ in episodes],
            [float(reward) for _, reward, _ in episodes],
        )
        rewards = [reward for _, reward, _ in episodes]
        # Native concatenation recomputes reward per row (one episode).
        rows["rollout_metrics"]["swe/episode_reward_mean"] = sum(rewards) / len(rewards)
        rows["rollout_metrics"]["swe/uniform_group_mean"] = float(len(set(rewards)) == 1)
        return rows


class SaveTimer:
    interval = 5 * 3600

    def __init__(self, start):
        self.deadline = start + self.interval

    def due(self, now):
        return now >= self.deadline

    def mark(self, now):
        while self.due(now):
            self.deadline += self.interval
