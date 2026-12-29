import json
import tempfile
import unittest
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from .swe_tb import SweEvents


class TestSweEvents(unittest.TestCase):
    def test_sixteen_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e = SweEvents(root, root / "out")
            self.addCleanup(e.close)
            from unittest.mock import Mock
            e.emit = Mock()
            ep = dict(group_size=16, reward=1, tokens=10, no_patch=False,
                      time=1797315460., seconds=10, error="", turns=2)
            for _ in range(15):
                e.episode(ep)
            self.assertEqual(e.count, 0)
            e.episode(dict(ep, reward=0))
            self.assertEqual(e.count, 16)
            e.batch(dict(event="group_decision", time=ep["time"],
                         selection=dict(mixed_groups=1, all_success_groups=1,
                                        all_failure_groups=2, episodes=64)))
            self.assertEqual(e.emit.call_args.args[-1]["selection/keep_rate"], .25)

    def test_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e = SweEvents(root, root / 'out')
            (root / "gpu.csv").write_text("".join(f"2026/12/15 14:17:10.387, {i}, 0, 1, 75.33\n" for i in range(4)))
            ep = dict(reward=1, tokens=10, no_patch=False, time=1797315460., seconds=10, error="", turns=2)
            (root / "episodes.jsonl").write_text((json.dumps(ep)+"\n") * 7)
            e.poll()
            self.assertEqual(e.count, 0)
            with (root / "episodes.jsonl").open("a") as f:
                print(json.dumps(dict(ep, reward=0)), file=f)
            row = dict(event="completed", step=3, time=ep['time'], train_tokens=32,
                       timings_s={"step": 4}, metrics={"policy/policy_lr": 1e-6})
            (root / "batches.jsonl").write_text(json.dumps(row)+"\n")
            e.poll()
            e.poll()
            e.close()
            def read(axis, tag):
                values = EventAccumulator(str(root / "out" / axis)).Reload().Scalars(tag)
                self.assertEqual(len(values), 1)
                return values[0]
            self.assertEqual(read("seconds", "gpu/all_idle").value, 1)
            self.assertEqual(read("episodes", "reward/last_128").value, .875)
            self.assertEqual(read("generated_tokens", "reward/last_128").step, 80)
            self.assertAlmostEqual(read("updates", "policy/policy_lr").value, 1e-6, places=10)
            self.assertEqual(read("updates", "throughput/step_train_tokens_per_s").value, 8)

    def test_engines(self):
        from .swe_tb import engine_metrics
        from unittest.mock import patch
        from io import BytesIO
        text = """vllm:num_requests_running{engine="0"} 15
vllm:num_requests_waiting 20
vllm:kv_cache_usage_perc 0.5
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total 2
vllm:generation_tokens_total 100
vllm:e2e_request_latency_seconds_count 40
vllm:e2e_request_latency_seconds_sum 50
"""
        first, prev = engine_metrics(text, 1, None)
        self.assertEqual(first['metrics_up'], 1)
        self.assertNotIn('generated_tokens_per_s', first)
        new = text.replace(' 100', ' 200').replace(' 40', ' 44').replace(' 50', ' 60')
        second, state = engine_metrics(new, 6, prev)
        self.assertEqual(second['generated_tokens_per_s'], 20)
        self.assertEqual(second['mean_request_latency_s'], 2.5)
        self.assertEqual(second['kv_cache_usage_pct'], 50)
        self.assertNotIn('generated_tokens_per_s', engine_metrics(text, 11, state)[0])
        self.assertEqual(engine_metrics('', 12, state)[0]['metrics_up'], 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'engines.json').write_text('["http://a", "http://b"]')
            e = SweEvents(root, root / 'out')
            e.start = 1
            with patch.object(e.opener, 'open', side_effect=[TimeoutError(), BytesIO(text.encode())]):
                e.poll_engines()
            e.close()
            tags = EventAccumulator(str(root / 'out/inference')).Reload()
            self.assertEqual(tags.Scalars('engine_0/metrics_up')[0].value, 0)
            self.assertEqual(tags.Scalars('engine_1/running_requests')[0].value, 15)
