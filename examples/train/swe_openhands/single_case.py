"""One-instance acceptance checks for the local SWE-Gym baseline."""

import hashlib
import json
import math
import re
import time
from pathlib import Path


def select_instance(dataset, instance_id):
    """Restrict the existing dataset in memory and exclude the known fix."""
    index = [i for i, row in enumerate(dataset.dataframe["instance"]) if row["instance_id"] == instance_id]
    if len(index) != 1:
        raise ValueError("The single-case smoke run needs exactly one matching training instance")
    row = dict(dataset.dataframe[index[0]])
    row["instance"] = dict(row["instance"], patch="")
    dataset.dataframe = [row]
    return dataset


def prepare_image(directory, instance_id, image, image_id):
    """Publish one verified local image without starting an image builder."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", instance_id):
        raise ValueError("Invalid SWE instance ID")
    record = json.loads(Path(image).read_text())
    if record["instance_id"] != instance_id or record["image_id"] != image_id:
        raise ValueError("Image receipt does not match the task and Docker image ID")
    tag = record["tag"]
    if not re.fullmatch(r"xingyaoww/runtime:[a-zA-Z0-9_.-]+", tag):
        raise ValueError("Use the local OpenHands runtime tag")
    key = hashlib.sha256(instance_id.lower().encode()).hexdigest()
    with (Path(directory) / (key + ".ready")).open("x") as out:
        out.write("docker.io/" + tag)


def trace_turn(run, sid, step, turn, prompt, response, probabilities, start, end):
    """Record round trips and alignment evidence, never prompts, code or keys."""
    if not response or len(response) != len(probabilities) or not all(math.isfinite(v) for v in probabilities):
        raise ValueError("Missing or non-finite behavior logprob")
    digest = hashlib.sha256(json.dumps([response, probabilities], separators=(",", ":")).encode()).hexdigest()
    item = dict(
        id=sid,
        scheduled_step=step,
        turn=turn,
        prompt_tokens=len(prompt),
        response_tokens=len(response),
        response_logprobs=len(probabilities),
        response_sha256=digest,
        request_at=start,
        received_at=end,
        written_at=time.time(),
    )
    with (Path(run) / "turns.jsonl").open("a") as file:
        file.write(json.dumps(item) + "\n")


if __name__ == "__main__":
    import os
    import subprocess

    receipt = Path(os.environ["SWE_IMAGE_RECEIPT"])
    tag = json.loads(receipt.read_bytes())["tag"]
    if not re.fullmatch(r"xingyaoww/runtime:[a-zA-Z0-9_.-]+", tag):
        raise ValueError("Expected runtime image")
    digest = subprocess.check_output(
        [".swe/docker-bin/docker", "image", "inspect", "--format", "{{.Id}}", tag],
        text=True,
    ).strip()
    prepare_image(os.environ["SWE_IMAGES"], os.environ["SWE_SMOKE_CASE"], receipt, digest)
