"""Verify one local SWE-Gym image against the actual OpenHands grading path.

Run in the isolated agent environment with the checkout's swe_openhands directory on
sys.path.  The known fix is used only for this CPU control, never as model input.
"""

import asyncio
import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq

import bash_transport
import episode
import sandbox_start


def controls():
    """Select one training task and two patches without modifying the dataset."""
    uid = os.environ["SWE_CASE"]
    rows = pq.read_table(Path(os.environ["SKYRL_REPO"]) / ".swe/data/train.parquet", columns=["instance"])
    (instance,) = [x["instance"] for x in rows.to_pylist() if x["instance"]["instance_id"] == uid]
    assert instance["FAIL_TO_PASS"] and instance["patch"] and instance["test_patch"]
    # Empty patches short-circuit to zero before the verifier runs. An added
    # marker forces the original grading path while leaving project logic alone.
    noop = (
        "diff --git a/smoke_marker.txt b/smoke_marker.txt\n"
        "new file mode 100644\n--- /dev/null\n+++ b/smoke_marker.txt\n"
        "@@ -0,0 +1 @@\n+SWE verifier control\n"
    )
    return instance, {"unchanged_logic": noop, "known_fix": instance["patch"]}


async def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert os.environ["SANDBOX_REMOTE_RUNTIME_API_URL"].startswith("http://127.0.0.1:")
    from openhands.events.action import CmdRunAction
    from openhands.runtime.impl.remote.remote_runtime import RemoteRuntime
    from swegym.harness.grading import get_logs_eval
    from verl.workers.agentic import codeact

    instance, patches = controls()
    uid = instance["instance_id"]
    image = os.environ["SWE_IMAGE"]
    out = Path(os.environ["SWE_RUN"])
    out.mkdir(parents=True, exist_ok=True)
    episode.isolate_session_store(codeact, out)
    bash_transport.install(RemoteRuntime, CmdRunAction)
    sandbox_start.install_start_limit(RemoteRuntime)
    original_config = codeact.get_default_sandbox_config_for_eval
    original_report = codeact.get_eval_report

    def cached():
        config = original_config()
        config.runtime_container_image = image
        return config

    def checked_report(**kwargs):
        results = original_report(**kwargs)
        row = results[uid]
        parsed, found = get_logs_eval(kwargs["log_path"])
        proof.update(
            found=bool(found),
            applied=row["patch_successfully_applied"],
            reported=row["resolved"],
            has_status="tests_status" in row,
            target={k: parsed.get(k) for k in instance["FAIL_TO_PASS"]},
            regression={k: parsed.get(k) for k in instance["PASS_TO_PASS"]},
            log_sha256=hashlib.sha256(Path(kwargs["log_path"]).read_bytes()).hexdigest(),
        )
        return results

    def inspect_base(runtime, *args):
        command = CmdRunAction(command="cd /testbed && git rev-parse HEAD && git status --porcelain -uno")
        command.set_hard_timeout(60)
        obs = runtime.run_action(command)
        assert obs.exit_code == 0
        hashes = re.findall(r"(?m)^([a-f0-9]{40})\s*$", obs.content)
        assert hashes == [instance["base_commit"]], f"Unexpected testbed revision {hashes}"
        proof["commit"] = hashes[0]
        proof["ready_s"] = time.monotonic() - started
        return original_eval(runtime, *args)

    codeact.get_default_sandbox_config_for_eval = cached
    codeact.get_eval_report = checked_report
    for label, patch in patches.items():
        started = time.monotonic()
        group = codeact.CodeActAgentGroup(
            batch=[SimpleNamespace(non_tensor_batch={"instance": instance})],
            num_trajectories=1,
            infer_engine=None,
            device="cpu",
        )
        original_eval = group._apply_patch_and_evaluate
        group._apply_patch_and_evaluate = inspect_base
        result = {"git_patch": patch}
        proof = dict(instance=uid, control=label, image=image)
        group.results[uid] = {0: result}
        try:
            await episode.evaluate(group, result)
        finally:
            group.close()
            group.agents.clear()
        proof.update(seconds=time.monotonic() - started, reward=int(bool(result.get("resolved"))))
        print("CONTROL", json.dumps(proof), flush=True)
        (out / f"{label}.json").write_text(json.dumps(proof, indent=2))
        assert not result.get("eval_error"), "Verifier failed before scoring"
        assert proof.get("applied") and proof["found"] and proof["has_status"]
        assert proof["reported"] is result["resolved"] is (label == "known_fix")
        assert all(v == "PASSED" for v in proof["regression"].values())
        assert all(v in ("PASSED", "FAILED") for v in proof["target"].values())
        assert ("FAILED" in proof["target"].values()) == (label == "unchanged_logic")
    print("VERIFIER_CONTROLS_PASSED", uid, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
