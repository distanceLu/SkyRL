"""Only the verifier fetch bypasses the remote shell's terminal history."""

import base64
import hashlib
import unittest

from openhands.events.action import CmdRunAction
from openhands.events.action.files import FileReadAction
from openhands.events.observation import CmdOutputObservation
from openhands.events.observation.files import FileReadObservation

from .verifier_log import VerifierRuntime


class Terminal:
    data = "Applied patch test.py cleanly.\n" + ("log\n" * 12000) + "PASSED test.py::example\n"
    damaged = False
    normalize = False

    def run_action(self, action):
        if isinstance(action, FileReadAction):
            if action.path == "/tmp/swe-proof.0123456789":
                data = base64.b64encode(self.data.encode()).decode()
            else:
                data = self.data.replace("\r\n", "\n") if self.normalize else self.data
            return FileReadObservation(content=data[100:] if self.damaged else data, path=action.path)
        if action.command.startswith("sha256sum "):
            content = hashlib.sha256(self.data.encode()).hexdigest() + "  /tmp/eval_output.log\n"
        elif "base64" in action.command:
            content = "/tmp/swe-proof.0123456789\n"
        elif action.command == "cat /tmp/eval_output.log":
            content = "".join(self.data.splitlines(keepends=True)[-10000:])
        else:
            content = "unmodified"
        return CmdOutputObservation(content=content, command=action.command, exit_code=0)


class TestReport(unittest.TestCase):
    def test_large_report_preserves_start(self):
        result = VerifierRuntime(Terminal()).run_action(CmdRunAction(command="cat /tmp/eval_output.log"))
        self.assertIsInstance(result, CmdOutputObservation)
        self.assertEqual(result.content, Terminal.data)
        self.assertEqual(result.exit_code, 0)

    def test_verifier_detects_loss(self):
        client = Terminal()
        client.damaged = True
        with self.assertRaises(RuntimeError):
            VerifierRuntime(client).run_action(CmdRunAction(command="cat /tmp/eval_output.log"))

    def test_preserves_raw_carriage_returns(self):
        client = Terminal()
        client.normalize = True
        client.data = "Applied patch\r\nprogress\r\nPASSED test_example\n"
        observed = VerifierRuntime(client).run_action(CmdRunAction(command="cat /tmp/eval_output.log"))
        self.assertEqual(observed.content, client.data)

    def test_other_commands_unmodified(self):
        result = VerifierRuntime(Terminal()).run_action(CmdRunAction(command="cat /tmp/task.txt"))
        self.assertEqual(result.content, "unmodified")
