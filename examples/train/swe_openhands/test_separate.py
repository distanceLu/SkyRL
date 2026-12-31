"""The separate baseline varies only the native engine and placement knobs."""

import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from .trial import validate_trial


class SeparateTest(unittest.TestCase):
    def check(self, seqs=64, tp=2, engines=1, ranks=2, mode="static", loan="0"):
        trainer = NS(
            fully_async=NS(
                sample_full_batch=True, enabled=True, simulate_training=False, num_parallel_generation_workers=16
            ),
            algorithm=NS(zero_variance_filter=True),
            placement=NS(colocate_all=False, resident_async=False, policy_num_gpus_per_node=ranks),
            train_batch_size=4,
            policy_mini_batch_size=4,
            epochs=1,
            max_training_steps=8,
            resume_mode="none",
        )
        engine = NS(max_num_seqs=seqs, tensor_parallel_size=tp, num_engines=engines, data_parallel_size=1)
        cfg = NS(trainer=trainer, generator=NS(inference_engine=engine, n_samples_per_prompt=8))
        with patch.dict(os.environ, {"SWE_TRIAL": mode, "SWE_BORROW": loan, "SWE_PANEL": "panel"}, clear=True):
            validate_trial(cfg)

    def test_separate_configs(self):
        for cap in (16, 32, 64):
            with self.subTest(cap=cap):
                self.check(cap)
        self.check(32, 1, 3, 1)

    def test_rejects_wrong_gpu_budget(self):
        for tp, engines, ranks in ((2, 2, 2), (1, 2, 1), (3, 1, 1)):
            with self.subTest(tp=tp, engines=engines), self.assertRaises(ValueError):
                self.check(32, tp, engines, ranks)

    def test_loan_trials_remain_fixed(self):
        for mode in ("fixed", "demand"):
            self.check(32, mode=mode, loan="1")
            with self.assertRaises(ValueError):
                self.check(64, mode=mode, loan="1")
            with self.assertRaises(ValueError):
                self.check(32, 1, 3, 1, mode, "1")
        with self.assertRaises(ValueError):
            self.check(64, loan="1")
