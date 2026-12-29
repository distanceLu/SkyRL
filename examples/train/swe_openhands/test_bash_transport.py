import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openhands.events.action import CmdRunAction
from openhands.runtime.impl.remote.remote_runtime import RemoteRuntime
from openhands.runtime.utils.bash import escape_bash_special_chars

from .bash_transport import install, quote_find_terminators


class TestTransport(unittest.TestCase):
    def test_remote_pipeline(self):
        cmd = r"find . -type f -exec grep -l 'sum' {} \; | xargs grep -l 'uint64'"
        action = CmdRunAction(command=cmd)
        with patch.object(RemoteRuntime, "send_action_for_execution", lambda self, a: a):
            install(RemoteRuntime, CmdRunAction)
            install(RemoteRuntime, CmdRunAction)
            runtime = object.__new__(RemoteRuntime)
            sent = runtime.run(action)
            self.assertEqual(action.command, cmd)
            self.assertEqual(sent.command, cmd.replace(r"\;", "';'"))
            self.assertEqual(runtime.run(CmdRunAction(command=cmd, is_input=True)).command, cmd)
        with tempfile.TemporaryDirectory() as work:
            Path(work, "hit").write_text("sum uint64")
            Path(work, "miss").write_text("sum")
            for text in (cmd, escape_bash_special_chars(sent.command)):
                out = subprocess.check_output(["bash", "-c", text], cwd=work, text=True)
                self.assertEqual(out.strip(), "./hit")

    def test_scoping(self):
        for cmd in (r"echo \;", r"echo 'find . -exec true {} \;'", "find . -exec true {} ';'",
                    r"find . -name \;", r"find . -exec echo '{}' +", r"find . -exec echo \; '",
                    "cat <<'EOF'\nfind . -exec true {} \\;\nEOF"):
            self.assertEqual(quote_find_terminators(cmd), cmd)
        cmd = r"cd foo && find . -execdir cmd {} \; -exec ls {} \; | cat"
        self.assertEqual(quote_find_terminators(cmd), cmd.replace(r"\;", "';'"))
