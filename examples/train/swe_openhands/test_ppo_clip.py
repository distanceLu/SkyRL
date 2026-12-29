import unittest
from types import SimpleNamespace

import torch
from transformers import get_scheduler

from skyrl.train.config import SkyRLTrainConfig
from skyrl.backends.skyrl_train.utils.ppo_utils import PolicyLossRegistry
from .main import TimedTrainer
from .ppo_clip import LOSS_NAME


class TestClip(unittest.TestCase):
    def test_v0_clip_and_anchor(self):
        cfg = SkyRLTrainConfig()
        algo = cfg.trainer.algorithm
        algo.policy_loss_type = LOSS_NAME
        algo.use_kl_in_reward = False
        algo.loss_reduction = "token_mean"
        fn = PolicyLossRegistry.get(LOSS_NAME)
        r = torch.tensor([[.5, 1., 1.5, .5, 1., 1.5, 4., 1.]])
        adv = torch.tensor([[1., 1., 1., -1., -1., -1., -1., 1.]])
        mask = torch.ones_like(adv)
        mask[0, -1] = 0
        behavior = torch.full_like(adv, -4., requires_grad=True)
        current = (behavior.detach() + r.log()).requires_grad_()
        batch = {"rollout_logprobs": behavior}
        self.assertTrue(TimedTrainer._skip_policy_forward(SimpleNamespace(cfg=cfg), batch))
        with self.assertRaises(ValueError):
            fn(current, current.detach(), adv, algo, mask)
        loss, _ = fn(current, None, adv, algo, mask, behavior)
        torch.testing.assert_close(loss, torch.tensor(-.5 - 1 - 1.2 + .8 + 1 + 1.5 + 3))
        loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([[-.5, -1., 0., 0., 1., 1.5, 0., 0.]]))
        self.assertIsNone(behavior.grad)
        self.assertEqual(algo.policy_loss_type, LOSS_NAME)

    def test_schedule(self):
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-6)
        sched = get_scheduler("cosine", opt, num_warmup_steps=10, num_training_steps=500)
        for i in range(501):
            if i in (0, 10, 255, 500):
                self.assertAlmostEqual(sched.get_last_lr()[0], {0: 0, 10: 1e-6, 255: 5e-7, 500: 0}[i], places=13)
            opt.step()
            sched.step()
