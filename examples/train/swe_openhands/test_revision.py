import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from .episode import CompletionRuntime, evaluate
from .history import EpisodeHistory


class TestRevision(unittest.IsolatedAsyncioTestCase):
    def test_only_new_header_changes(self):
        tok = Mock()
        tok.encode.side_effect = lambda s, **kw: list(s.encode())
        tok.convert_tokens_to_ids.return_value = 255
        standard = list(b"<think>\n\n</think>\n\n")
        compact = list(b"<think></think>\n\n")
        for revised in (False, True):
            h = EpisodeHistory(tok, revised=revised)
            tok.apply_chat_template.return_value = [1] + standard
            messages = [{"role": "user"}]
            first = h.apply_chat_template(messages)
            self.assertEqual(first, [1] + standard)
            h.commit([5, 255])
            messages.extend([{"role": "assistant"}, {"role": "user"}])
            tok.apply_chat_template.return_value = [8, 255, 9] + standard + [11] + standard
            second = h.apply_chat_template(messages)
            self.assertEqual(second, first + [5, 255, 9] + standard + [11] + (compact if revised else standard))
            h.commit([12])
            third = h.apply_chat_template(messages)
            self.assertEqual(third[:len(second)+2], second + [12, 255])

    def test_interrupt(self):
        shell = Mock()
        wrapper = CompletionRuntime(shell)
        for command in ("cd /workspace/test", "C-c", "git add -A"):
            action = Mock(command=command, is_input=False)
            wrapper.run_action(action)
            self.assertEqual(action.is_input, command == "C-c")
            shell.run_action.assert_called_with(action)

    async def test_verifier_retry(self):
        r = {"git_patch": "same patch"}
        results = iter([dict(eval_error="422 Client Error /stop runtime_id None", resolved=False),
                        dict(resolved=True)])
        async def verify(*args):
            self.assertEqual(r, {"git_patch": "same patch"})
            r.update(next(results))
        group = SimpleNamespace(_evaluate_agent=AsyncMock(side_effect=verify))
        with patch("asyncio.sleep", new_callable=AsyncMock):
            await evaluate(group, r)
        self.assertEqual(group._evaluate_agent.await_count, 2)
        self.assertTrue(r["resolved"])
        group._evaluate_agent = AsyncMock(side_effect=lambda *_: r.update(resolved=False))
        await evaluate(group, r)
        group._evaluate_agent.assert_awaited_once()


class TestThinking(unittest.TestCase):
    def test_parse_only_action(self):
        from .bridge import action_text
        text = "<think>example tool</think>\n\nactual action"
        self.assertEqual(action_text(text, True, False), "actual action")
        self.assertEqual(action_text(text, False, False), text)
        self.assertEqual(action_text("<think>unfinished", True, False), "")
        self.assertEqual(action_text("unfinished", True, True), "")

    def test_qwen_thinking_single_sequence(self):
        from transformers import AutoTokenizer
        from .bridge import flatten

        tok = AutoTokenizer.from_pretrained(".swe/model", local_files_only=True)
        h = EpisodeHistory(tok, revised=True)
        kw = dict(enable_thinking=True, add_generation_prompt=True, tokenize=True, return_dict=False)
        messages = [{"role": "user", "content": "Inspect the project"}]
        first = h.apply_chat_template(messages, **kw)
        self.assertTrue(tok.decode(first).endswith("<|im_start|>assistant\n"))
        ids = tok.encode("<think>inspect files</think>\n\nls<|im_end|>", add_special_tokens=False)
        h.commit(ids)
        messages += [{"role": "assistant", "content": "ls"}, {"role": "user", "content": "README.md"}]
        second = h.apply_chat_template(messages, **kw)
        self.assertEqual(second[:len(first + ids)], first + ids)
        self.assertTrue(tok.decode(second).endswith("README.md<|im_end|>\n<|im_start|>assistant\n"))
        turns = [(prompt, ids, [-0.2]*len(ids), "stop") for prompt in (first, second)]
        row = flatten([(turns, 1, 1)], ["t"])
        self.assertEqual(row["prompt_token_ids"], [first])
        self.assertEqual(row["response_ids"], [second[len(first):] + ids])
        self.assertEqual(row["loss_masks"][0], [1]*len(ids) + [0]*(len(second)-len(first+ids)) + [1]*len(ids))
