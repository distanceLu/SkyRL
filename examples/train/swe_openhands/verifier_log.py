"""Read the completed verifier file without the terminal's scrollback limit."""

import base64
import hashlib
import re


class VerifierRuntime:
    """Proxy for CodeAct's grading runtime only. Agent shell actions are unchanged."""

    def __init__(self, runtime):
        self.runtime = runtime

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def run_action(self, action):
        from openhands.events.action import CmdRunAction
        from openhands.events.action.files import FileReadAction
        from openhands.events.observation import CmdOutputObservation
        from openhands.events.observation.files import FileReadObservation

        path = "/tmp/eval_output.log"
        if not isinstance(action, CmdRunAction) or action.command != "cat " + path:
            return self.runtime.run_action(action)
        check = CmdRunAction(command="sha256sum " + path)
        check.set_hard_timeout(60)
        proof = self.runtime.run_action(check)
        if not isinstance(proof, CmdOutputObservation) or proof.exit_code != 0:
            raise RuntimeError("Missing verifier output")
        expected = re.findall(r"(?m)^([0-9a-f]{64})  /tmp/eval_output\.log\s*$", proof.content)
        reader = FileReadAction(path=path)
        reader.set_hard_timeout(300)
        report = self.runtime.run_action(reader)
        if not isinstance(report, FileReadObservation) or not report.content:
            raise RuntimeError("Empty verifier output")
        data = report.content.encode()
        if expected != [hashlib.sha256(data).hexdigest()]:
            # FileReadAction opens text in universal-newline mode. Preserve a
            # binary copy when the sandbox log contains progress carriage returns.
            encode = CmdRunAction(
                command='out=$(mktemp /tmp/swe-proof.XXXXXXXXXX) && base64 /tmp/eval_output.log > "$out" && echo "$out"'
            )
            encode.set_hard_timeout(120)
            notice = self.runtime.run_action(encode)
            files = re.findall(r"(?m)^(/tmp/swe-proof\.[A-Za-z0-9]{10})\s*$", notice.content)
            if not isinstance(notice, CmdOutputObservation) or notice.exit_code != 0 or len(files) != 1:
                raise RuntimeError("Incomplete verifier output")
            binary = FileReadAction(path=files[0])
            binary.set_hard_timeout(300)
            packet = self.runtime.run_action(binary)
            if not isinstance(packet, FileReadObservation):
                raise RuntimeError("Missing encoded verifier output")
            data = base64.b64decode("".join(packet.content.split()), validate=True)
            if expected != [hashlib.sha256(data).hexdigest()]:
                raise RuntimeError("Incomplete verifier output")
        return CmdOutputObservation(content=data.decode(), command=action.command, exit_code=0)
