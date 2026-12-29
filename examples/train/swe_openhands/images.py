"""Local image queue shared between the training driver and the CPU-only OpenHands builder."""
import asyncio
import hashlib
import json
import re
import os
import time
from pathlib import Path


def key(uid):
    return hashlib.sha256(uid.lower().encode()).hexdigest()


class InfrastructureError(RuntimeError):
    """An episode has no trustworthy verifier outcome."""


def reason(error):
    text = str(error)
    for name in ("ALLHANDS_API_KEY", "HF_TOKEN", "WANDB_API_KEY"):
        if os.environ.get(name):
            text = text.replace(os.environ[name], "[redacted]")
    text = re.sub(r"https?://\S+", "[url]", text)
    return text if len(text) <= 700 else text[:350] + " ... " + text[-340:]


def build_detail(data):
    logs = data.get("logs") or []
    lines = logs.splitlines() if isinstance(logs, str) else list(map(str, logs))
    for match in ("could not resolve", "no such host", "no space left", "not found", "error", "failed"):
        for line in reversed(lines):
            if match in line.lower():
                return reason(line.strip())
    return reason(data.get("error") or data.get("status"))


def prepare(uid, root):
    for attempt, delay in enumerate((5, 15, 45, 0), 1):
        try:
            build(uid, root)
            return
        except Exception as exc:
            cause = f"{type(exc).__name__}: {reason(exc)}"
            event = dict(time=time.time(), instance_id=uid, attempt=attempt, retry_in=delay, reason=cause)
            with (root.parent / "image_failures.jsonl").open("a") as out:
                out.write(json.dumps(event) + "\n")
            print(time.strftime("%T"), "BUILD_FAILED", uid, attempt, cause, flush=True)
            if delay:
                time.sleep(delay)
            else:
                temp = root / (key(uid) + ".failed.tmp")
                temp.write_text(cause)
                temp.replace(root / (key(uid) + ".error"))


async def request_image(uid):
    root = Path(os.environ["SWE_IMAGES"])
    stem = root / key(uid)
    request = stem.with_suffix(".request")
    if not request.exists():
        temp = stem.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(uid)
        temp.replace(request)
    deadline = time.monotonic() + 14400
    while time.monotonic() < deadline:
        if stem.with_suffix(".ready").exists():
            return stem.with_suffix(".ready").read_text()
        if stem.with_suffix(".error").exists():
            raise InfrastructureError("image: " + stem.with_suffix(".error").read_text())
        await asyncio.sleep(.5)
    raise InfrastructureError("image: timed out waiting for builder")


def build_or_resume(builder, submit, tag, job, timeout_error):
    """A client polling timeout does not cancel the remote Docker build."""
    def remember(response, **kwargs):
        if response.ok and response.request.method == "POST" and response.url.endswith("/build"):
            temp = job.with_suffix(".tmp")
            temp.write_text(response.json()["build_id"])
            temp.replace(job)

    if not job.exists():
        hooks = builder.session.hooks["response"]
        hooks.append(remember)
        try:
            image = submit()
        except timeout_error:
            if not job.exists():
                raise
            # Poll the recorded ID even on a reported failure. Only a confirmed
            # terminal status permits resubmission, and may include Docker logs.
        else:
            job.unlink(missing_ok=True)
            return image
        finally:
            hooks.remove(remember)

    build_id = job.read_text().strip()
    print(time.strftime("%T"), "RESUME", tag, build_id, flush=True)
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        response = builder.session.get(builder.api_url + "/build_status",
                                       params={"build_id": build_id}, timeout=120)
        if response.status_code == 404:
            # The runtime was restarted and lost its in-memory build registry.
            job.unlink(missing_ok=True)
            if builder.image_exists(tag, False):
                return tag
            return build_or_resume(builder, submit, tag, job, timeout_error)
        response.raise_for_status()
        data = response.json()
        if data["status"] == "SUCCESS":
            if tag not in [data["image"], *data.get("tags", [])]:
                raise RuntimeError(f"Unexpected image for {tag}, job {build_id}")
            job.unlink(missing_ok=True)
            return tag
        if data["status"] != "IN_PROGRESS":
            job.unlink(missing_ok=True)
            raise RuntimeError(f"Build {build_id} for {tag} ended with {data['status']}: {build_detail(data)}")
        time.sleep(20)
    raise TimeoutError(f"Build {build_id} for {tag} still pending after two extra hours")


def build(uid, root):
    import fcntl
    from openhands.runtime.builder.remote import AgentRuntimeBuildError, RemoteRuntimeBuilder
    from openhands.runtime.utils.runtime_build import build_runtime_image
    from verl.workers.agentic.codeact import get_instance_docker_image
    stem = root / key(uid)
    jobs = root.parent.parent / ".image-jobs"
    jobs.mkdir(exist_ok=True)

    class PersistentBuilder(RemoteRuntimeBuilder):
        def build(self, path, tags, platform=None, extra_build_args=None):
            parent = super().build
            return build_or_resume(
                self, lambda: parent(path, tags, platform, extra_build_args), tags[0],
                jobs / key(tags[0]), AgentRuntimeBuildError,
            )

    # The builder checks Docker's actual image cache under the lock, including after restart.
    with (jobs / (key(uid) + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if stem.with_suffix(".ready").exists():
            return
        builder = PersistentBuilder(os.environ["SANDBOX_REMOTE_RUNTIME_API_URL"],
                                       os.environ["ALLHANDS_API_KEY"], timeout=120)
        tag = build_runtime_image(get_instance_docker_image(uid), builder)
        if not builder.image_exists(tag, False):
            raise RuntimeError(f"Missing built image {tag}")
        temp = stem.with_suffix(".tmp")
        temp.write_text(tag)
        temp.replace(stem.with_suffix(".ready"))
        print(time.strftime("%T"), "READY", uid, tag, flush=True)


def serve():
    from concurrent.futures import ThreadPoolExecutor
    import requests
    from verl.workers.agentic import codeact  # Load shared imports before starting threads.

    root = Path(os.environ["SWE_IMAGES"])
    response = requests.get(os.environ["SANDBOX_REMOTE_RUNTIME_API_URL"] + "/registry_prefix",
                            headers={"X-API-Key": os.environ["ALLHANDS_API_KEY"]}, timeout=30)
    response.raise_for_status()
    os.environ["OH_RUNTIME_RUNTIME_IMAGE_REPO"] = response.json()["registry_prefix"].rstrip("/") + "/runtime"
    ids = (root / "order").read_text().splitlines()
    pending, seen = {}, set()
    workers = int(os.environ.get("BUILD_WORKERS", "8"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        prefetch_all = os.environ.get("SWE_PREBUILD") == "1"
        while True:
            for job in list(pending):
                if job.done():
                    pending.pop(job)
                    job.result()
            requests_now = [p.read_text() for p in sorted(root.glob("*.request"), key=lambda p: p.stat().st_mtime)]
            ahead = ids if prefetch_all else ids[:len(requests_now) + 24]
            for uid in requests_now + ahead:
                if len(pending) >= workers:
                    break
                if key(uid) not in seen:
                    seen.add(key(uid))
                    print(time.strftime("%T"), "PREPARE", uid, flush=True)
                    pending[pool.submit(prepare, uid, root)] = uid
            time.sleep(.5)


if __name__ == "__main__":
    serve()
