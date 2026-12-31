"""Evaluate the final published version on all 23 disjoint SWE validation tasks."""

import asyncio
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from .bridge import OpenHandsGenerator
from .images import InfrastructureError
from .tagged import TaggedClient


def verified_rows(rows, ids, training):
    """Only task metadata and test fields enter the isolated grading process."""
    source = {r["instance_id"]: r for r in rows}
    if len(rows) != 23 or len(source) != 23 or len(ids) != 23 or set(ids) != set(source) or set(ids) & set(training):
        raise ValueError("Need all 23 unique validation tasks and no training task")
    return [dict(source[i], patch="") for i in ids]


def route(uid, ids, engines):
    """Use a stable panel ordinal even when only a few tasks need a retry."""
    if engines not in (1, 2):
        raise ValueError("Expected one or two TP2 validation endpoints")
    return ids.index(uid) % engines


def write(target, values):
    with target.open("a") as stream:
        print(json.dumps(values, allow_nan=False, separators=(",", ":")), file=stream)


async def evaluate(trainer):
    """Measure pass@1 after cancelling producers, outside the update clock."""
    import pyarrow.parquet as pq

    from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
        get_sampling_params_for_backend,
    )

    run = Path(os.environ["SWE_RUN"])
    output = run / "validation"
    client = trainer.inference_engine_client
    version = client.weight_version
    if version != trainer.cfg.trainer.max_training_steps + 1:
        raise RuntimeError("Cannot validate an unpublished or incomplete run")
    val = Path(trainer.cfg.data.val_data[0])
    panel = json.loads((output / "panel.json").read_bytes())
    train = json.loads((run / "panel.json").read_bytes())
    data = pq.read_table(val, columns=["instance"])["instance"].to_pylist()
    rows = verified_rows(data, panel["tasks"], train["tasks"])
    # Use fresh KV at every endpoint and retain the final policy version.
    await client.pause(mode="abort", clear_cache=True)
    await client.reset_prefix_cache(reset_running_requests=True)
    await client.resume()
    gen = trainer.cfg.generator
    sampling = dict(get_sampling_params_for_backend(gen.inference_engine.backend, gen.sampling_params))
    sampling.update(temperature=0.0, top_p=1.0, top_k=-1)
    workers = []
    for chosen in client.server_urls:
        direct = TaggedClient(
            proxy_url=chosen,
            server_urls=[chosen],
            data_parallel_size=1,
            tokenizer=client.tokenizer,
            model_name=client.model_name,
            _weight_version=version,
        )
        raw = direct._get_generate_client()
        raw.log_dir = output
        raw.required_version = version
        workers.append(
            OpenHandsGenerator(
                direct,
                trainer.generator.model,
                thinking=trainer.generator.thinking,
                response_limit=trainer.generator.response_limit,
                validation=True,
            )
        )
    start = time.time()
    write(
        output / "events.jsonl",
        dict(
            event="start",
            time=start,
            version=version,
            samples=1,
            greedy=True,
            engines=len(workers),
            val_sha256=hashlib.sha256(val.read_bytes()).hexdigest(),
        ),
    )
    results = {}

    async def score(row, attempt):
        uid = row["instance_id"]
        image = (output / "images" / (hashlib.sha256(uid.lower().encode()).hexdigest() + ".ready")).read_text()
        endpoint = route(uid, panel["tasks"], len(workers))
        worker = workers[endpoint]
        try:
            _, packet, _ = await worker.episode(row, sampling, version, image, (uuid.uuid4().hex, 0))
        except InfrastructureError as error:
            write(
                output / "events.jsonl",
                dict(event="unscored", time=time.time(), instance_id=uid, attempt=attempt, reason=type(error).__name__),
            )
            return
        if packet["reward"] not in (0, 1) or packet["scheduled_step"] != version or uid in results:
            raise RuntimeError("Invalid evaluation receipt")
        results[uid] = int(packet["reward"])
        write(
            output / "results.jsonl",
            {
                key: packet[key]
                for key in (
                    "id",
                    "instance_id",
                    "reward",
                    "turns",
                    "tokens",
                    "no_patch",
                    "seconds",
                    "ready_s",
                    "agent_s",
                    "verify_s",
                    "scheduled_step",
                )
            }
            | {"attempt": attempt, "endpoint": endpoint},
        )

    for attempt in range(1, 3):
        async with asyncio.TaskGroup() as group:
            for row in rows:
                if row["instance_id"] not in results:
                    group.create_task(score(row, attempt))
    write(
        output / "events.jsonl",
        dict(
            event="finish",
            time=time.time(),
            version=version,
            scored=len(results),
            resolved=sum(results.values()),
            total=len(rows),
        ),
    )
    if version != client.weight_version:
        raise RuntimeError("Policy changed during validation")
