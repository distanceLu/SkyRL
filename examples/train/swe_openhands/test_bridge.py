from .bridge import SaveTimer, flatten
import unittest


class TestBridge(unittest.TestCase):
    def test_terminal_reward(self):
        first = ([1], [2, 3], [-1., -2.], "stop")
        second = ([1, 2, 3, 4], [5], [-3.], "stop")
        rows = flatten([([first, second], 1, 10), ([first], 0, 1)], ["a", "b"])
        self.assertEqual(rows["rewards"], [1, 0])
        self.assertEqual(rows["trajectory_ids"], ["a", "b"])
        self.assertEqual(rows["loss_masks"], [[1, 1, 0, 1], [1, 1]])
        self.assertEqual(rows["rollout_logprobs"][0], [-1., -2., 0., -3.])
        self.assertEqual(rows["response_ids"][0], [2, 3, 4, 5])

    def test_reject_invalid(self):
        for turns in ([], [([1], [2], [], "stop")], [([1] * 32768, [2], [-1.], "stop")]):
            with self.assertRaises(ValueError):
                flatten([(turns, 1, 2)], [0])

    def test_save(self):
        timer = SaveTimer(8)
        self.assertFalse(timer.due(18007))
        self.assertTrue(timer.due(18008))
        timer.mark(18100)
        self.assertFalse(timer.due(35999))
        self.assertTrue(timer.due(36008))
        timer.mark(56200)
        self.assertFalse(timer.due(56201))


class TestLauncher(unittest.TestCase):
    def test_config_keys(self):
        import ast
        import shlex
        from pathlib import Path

        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / "skyrl/train/config/config.py").read_text())
        schema = {node.name: {item.target.id: ast.unparse(item.annotation) for item in node.body
                              if isinstance(item, ast.AnnAssign)} for node in tree.body if isinstance(node, ast.ClassDef)}
        script = Path(__file__).with_name("run.sh").read_text()
        options = shlex.split(script.split("-m examples.train.swe_openhands.main", 1)[1].replace("\\\n", ""))
        for key in options:
            if "=" not in key:
                continue
            cls = "SkyRLTrainConfig"
            for part in key.split("=")[0].split("."):
                self.assertIn(part, schema[cls], key)
                cls = schema[cls][part]


class TestSandbox(unittest.IsolatedAsyncioTestCase):
    async def test_retry_only_startup(self):
        from unittest.mock import AsyncMock, patch
        from .bridge import OpenHandsGenerator, SandboxStartError

        worker = object.__new__(OpenHandsGenerator)
        worker._episode = AsyncMock(side_effect=[SandboxStartError("port busy"), "ok"])
        with patch("asyncio.sleep", new_callable=AsyncMock):
            self.assertEqual(await worker.episode({}, {}, 1, "img"), "ok")
            self.assertEqual(worker._episode.await_count, 2)
            worker._episode = AsyncMock(side_effect=RuntimeError("after generation"))
            with self.assertRaises(RuntimeError):
                await worker.episode({}, {}, 1, "img")
            self.assertEqual(worker._episode.await_count, 1)

    async def test_shared_image(self):
        import asyncio
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from .images import request_image, key

        with TemporaryDirectory() as path, patch.dict(os.environ, SWE_IMAGES=path):
            (Path(path) / (key("a") + ".ready")).write_text("tag")
            tags = await asyncio.gather(*(request_image("a") for _ in range(8)))
            self.assertEqual(tags, ["tag"] * 8)
            self.assertEqual(len(list(Path(path).glob("*.request"))), 1)


class TestAlignment(unittest.TestCase):
    def test_non_prefix_fails(self):
        with self.assertRaisesRegex(ValueError, "Non-append-only"):
            flatten([([([1], [2], [-1.], "stop"), ([1, 3], [4], [-2.], "stop")], 0, 1)], ["x"])
