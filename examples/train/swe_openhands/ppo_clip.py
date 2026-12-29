"""SWE-only adapter for the v0 Dual-Clip surrogate with async behavior probabilities."""
from copy import copy

from skyrl.backends.skyrl_train.utils.ppo_utils import ppo_policy_loss

LOSS_NAME = "swe_rollout_dual_clip"


def rollout_dual_clip(log_probs, old_log_probs, advantages, config, loss_mask=None, rollout_logprobs=None):
    if rollout_logprobs is None:
        raise ValueError("SWE async PPO requires per-token rollout log probabilities")
    clip = copy(config)
    clip.policy_loss_type = "dual_clip"
    return ppo_policy_loss(
        log_probs, rollout_logprobs.detach(), advantages, clip,
        loss_mask=loss_mask, rollout_logprobs=rollout_logprobs,
    )
