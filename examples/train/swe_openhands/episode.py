"""One CPU subprocess per episode. Only tokens and text cross the environment boundary."""

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace


def isolate_session_store(codeact, directory):
    """Keep both OpenHands event streams under a private run directory."""
    from pathlib import Path

    store = Path(directory).resolve() / "openhands"
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    if store.is_symlink() or store.stat().st_uid != os.getuid() or store.stat().st_mode & 0o077:
        raise PermissionError(f"Expected private OpenHands session directory at {store}")
    original = codeact.create_runtime

    def create(config, *args, **kwargs):
        config.file_store_path = str(store)
        return original(config, *args, **kwargs)

    codeact.create_runtime = create


class Bridge:
    def __init__(self, history):
        self.history = history

    async def async_generate(self, input_ids, sampling_params):
        print(json.dumps({"prompt": input_ids}), file=channel)
        output = json.loads(sys.stdin.readline())
        self.history.commit(output.pop("ids"))
        return output


def verifier_failure(result, patch_failure, report_ok):
    error = result.get("error") or ""
    state = result.get("state")
    # CodeAct returns caught runtime/patch extraction exceptions in the same
    # field as normal agent stops. The latter come from state.last_error.
    if error and (
        error != getattr(state, "last_error", None)
        or error.startswith(("Fatal error detected:", "Failed to cd to ", "AgentRuntime", "ConnectionError"))
    ):
        return "runtime: " + error
    if not (result.get("git_patch") or "").strip():
        return None
    evaluation = result.get("eval_error") or ""
    if evaluation:
        if evaluation.startswith("Instance ") and patch_failure in evaluation.splitlines()[0]:
            return None  # A patch that does not apply is a real negative.
        return "verification: " + evaluation
    if not report_ok or "resolved" not in result:
        return "verification: missing or unreadable test report"
    return None


class CompletionRuntime:
    """Only v0's post-episode cleanup may interrupt a busy sandbox shell."""

    def __init__(self, runtime):
        self.runtime = runtime

    def run_action(self, action):
        if action.command == "C-c":
            action.is_input = True
            action.set_hard_timeout(15)
        return self.runtime.run_action(action)


async def evaluate(group, result):
    # A failed /start can be masked by /stop validating an absent runtime_id.
    # Retry only this startup path in a fresh verifier, with the same patch.
    for attempt in range(3):
        result.pop("eval_error", None)
        result.pop("resolved", None)
        await group._evaluate_agent(0, 0)
        error = str(result.get("eval_error") or "")
        if not ("422 Client Error" in error and "/stop" in error and "runtime_id" in error and "None" in error):
            return
        if attempt < 2:
            print(f"Retrying verifier startup ({attempt + 1}/2)", file=sys.stderr)
            await asyncio.sleep(2**attempt)


def holdout_views(row):
    """Reveal test names and the test patch only to the grading phase."""
    grader = dict(row, patch="")
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        if isinstance(grader[key], str):
            grader[key] = json.loads(grader[key])
        if not isinstance(grader[key], list):
            raise ValueError("Expected a list of test names")
    agent = dict(grader, hints_text="", test_patch="", FAIL_TO_PASS=[], PASS_TO_PASS=[])
    return agent, grader


def evidence(report, validation):
    if not isinstance(report.get("resolved"), bool):
        return False
    if validation:
        return bool(report.get("patch_successfully_applied") and report.get("tests_status"))
    return True


async def run():
    from transformers import AutoTokenizer
    from verl.workers.agentic import codeact
    from verl.workers.agentic.codeact import CodeActAgentGroup

    if os.environ.get("SWE_RUN"):
        isolate_session_store(codeact, os.environ["SWE_RUN"])
    strict = os.environ.get("SWE_STRICT_VERIFY") == "1"
    revised = os.environ.get("SWE_EPISODE_V2") == "1"
    if revised:
        from bash_transport import install
        from openhands.events.action import CmdRunAction
        from openhands.runtime.impl.remote.remote_runtime import RemoteRuntime

        install(RemoteRuntime, CmdRunAction)
        from sandbox_start import install_start_limit

        install_start_limit(RemoteRuntime)
        from verl.workers.agentic import utils

        complete = utils.complete_runtime
        utils.complete_runtime = lambda runtime, instance: complete(CompletionRuntime(runtime), instance)
    validation = os.environ.get("SWE_VALIDATING") == "1"
    report_ok = False
    if strict:
        # v0 catches even report parsing exceptions and sets resolved=False.
        original_report = codeact.get_eval_report

        def checked_report(*args, **kwargs):
            nonlocal report_ok
            report = original_report(*args, **kwargs)
            report_ok = evidence(report[uid], validation)
            return report

        codeact.get_eval_report = checked_report
    original_config = codeact.get_default_sandbox_config_for_eval

    def cached_sandbox():
        config = original_config()
        config.runtime_container_image = os.environ["SWE_IMAGE"]
        return config

    codeact.get_default_sandbox_config_for_eval = cached_sandbox

    instance = json.loads(sys.stdin.readline())
    if validation:
        instance, grader = holdout_views(instance)
    uid = instance["instance_id"]
    thinking = os.environ.get("SWE_THINKING") == "1"
    response_limit = int(os.environ.get("SWE_RESPONSE_LIMIT", "1536"))
    history = EpisodeHistory(AutoTokenizer.from_pretrained(os.environ["MODEL"]), revised=revised)
    group = CodeActAgentGroup(
        batch=[SimpleNamespace(non_tensor_batch={"instance": instance})],
        num_trajectories=1,
        infer_engine=Bridge(history),
        tokenizer=history,
        max_prompt_length=32768 - response_limit,
        max_response_length=response_limit,
        max_iterations=25,
        qwen3_enable_thinking=thinking,
        device="cpu",
    )
    try:
        started = time.monotonic()
        await group._initialize_runtime_for_agent(0, 0)
        ready = time.monotonic()
        result = await group._run_agent(0, 0, 0)
        acted = time.monotonic()
        if validation:
            from verifier_log import VerifierRuntime

            group.batch[0].non_tensor_batch["instance"] = grader
            original_eval = group._apply_patch_and_evaluate

            def grade(runtime, *args, **kwargs):
                return original_eval(VerifierRuntime(runtime), *args, **kwargs)

            group._apply_patch_and_evaluate = grade
        group.results[uid] = {0: result}
        if (result.get("git_patch") or "").strip():
            if revised:
                await evaluate(group, result)
            else:
                await group._evaluate_agent(0, 0)
        else:
            result.update(resolved=False, eval_error="")
        if strict:
            failure = verifier_failure(result, codeact.APPLY_PATCH_FAIL, report_ok)
            if failure:
                print(json.dumps({"infra_error": failure[:700]}), file=channel)
                return
        durations = dict(
            ready_s=ready - started,
            agent_s=acted - ready,
            verify_s=time.monotonic() - acted,
            patch_bytes=len((result.get("git_patch") or "").encode()),
        )
        print(
            json.dumps(
                {
                    **durations,
                    "no_patch": not (result.get("git_patch") or "").strip(),
                    "reward": int(bool(result.get("resolved", False))),
                    "error": str(result.get("error") or ""),
                    "eval_error": str(result.get("eval_error") or ""),
                }
            ),
            file=channel,
        )
    finally:
        # Close the task runtime once even though the upstream destructor also calls close().
        group.close()
        group.agents.clear()


if __name__ == "__main__":
    from history import EpisodeHistory

    # Reserve a private pipe for RPC, keeping library prints out of the protocol.
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    asyncio.run(run())
