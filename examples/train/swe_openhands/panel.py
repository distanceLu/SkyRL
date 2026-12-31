"""Run a named set of cached SWE tasks and track arrivals before group completion."""

import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path


def load_panel(path):
    ids = Path(path).read_text().splitlines()
    if not ids or len({k.lower() for k in ids}) != len(ids) or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", k) for k in ids):
        raise ValueError("Expected one unique SWE task ID per line")
    return ids


def select_panel(dataset, ids):
    """Preserve the manifest order before SkyRL shuffles. Never pass reference fixes to the agent."""
    positions = {}
    for i, row in enumerate(dataset.dataframe["instance"]):
        key = row["instance_id"]
        if key in positions:
            raise ValueError("Duplicate instance in the training dataset")
        positions[key] = i
    if not ids or any(k not in positions for k in ids):
        raise ValueError("A selected task is missing from the filtered training split")
    rows = []
    for key in ids:
        row = dict(dataset.dataframe[positions[key]])
        row["instance"] = dict(row["instance"], patch="")
        rows.append(row)
    dataset.dataframe = rows
    return dataset


def prepare_panel(task_file, directory, run):
    """Recheck the actual local image IDs before publishing any ready markers."""
    if __package__:
        from .single_case import prepare_image
    else:
        from single_case import prepare_image
    source = Path(task_file)
    target = Path(run) / "panel.json"
    if target.exists():
        raise FileExistsError(target)
    ids = load_panel(source)
    images = {}
    for uid in ids:
        record = json.loads((source.parent / (uid + ".image.json")).read_text())
        tag = record["tag"]
        if record["instance_id"] != uid or not re.fullmatch(r"xingyaoww/runtime:[a-zA-Z0-9_.-]+", tag):
            raise ValueError(f"Invalid image receipt for {uid}")
        digest = subprocess.check_output(
            [".swe/docker-bin/docker", "image", "inspect", "--format", "{{.Id}}", tag],
            text=True,
            timeout=30,
        ).strip()
        if digest != record["image_id"] or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"Unexpected local image ID for {uid}")
        images[uid] = digest
    for uid, digest in images.items():
        prepare_image(directory, uid, source.parent / (uid + ".image.json"), digest)
    manifest = dict(tasks=ids, images=images, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    with target.open("x") as fp:
        json.dump(manifest, fp, indent=2)


def trace_stage(root, event, sid, group_id, uid, index, step, packet=None):
    """Record only scalar events and identities, even for groups cancelled at the training limit."""
    row = dict(
        event=event, id=sid, group_id=group_id, instance_id=uid, index=index, scheduled_step=step, time=time.time()
    )
    if packet:
        for key in ("reward", "no_patch", "patch_bytes", "ready_s", "agent_s", "verify_s", "tokens", "turns"):
            if key in packet:
                row[key] = packet[key]
    with (Path(root) / "stages.jsonl").open("a") as fp:
        fp.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    prepare_panel(os.environ["SWE_PANEL"], os.environ["SWE_IMAGES"], os.environ["SWE_RUN"])
    if os.environ.get("SWE_HOLDOUT"):
        validation = Path(os.environ["SWE_RUN"]) / "validation"
        images = validation / "images"
        images.mkdir(mode=0o700, parents=True)
        prepare_panel(os.environ["SWE_HOLDOUT"], images, validation)
