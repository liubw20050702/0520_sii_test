"""Rollout filters for symbolic-regression experiments."""

from __future__ import annotations

import os
from collections import defaultdict

import torch

from slime.rollout.filter_hub.base_types import DynamicFilterOutput

_DROP_COUNTS: dict[str, int] = defaultdict(int)


def check_reward_nonzero_std_with_budget(args, samples, **kwargs):
    """DAPO-style dynamic-sampling filter with a smoke-test escape hatch.

    Strict DAPO filtering keeps only prompt groups whose sampled responses have
    non-zero reward variance. Early in this task all rewards may be zero, which
    can make a smoke test sample forever. Set DAPO_MAX_DROPS_BEFORE_KEEP=-1 for
    strict behavior, or a small non-negative integer to periodically keep a
    zero-variance group and let the GPU run finish.
    """

    rewards = [sample.get_reward_value(args) for sample in samples]
    std = torch.tensor(rewards, dtype=torch.float64).std().item()
    min_std = float(os.environ.get("DAPO_MIN_REWARD_STD", "1e-6"))
    if std > min_std:
        return DynamicFilterOutput(keep=True)

    reason = f"zero_std_{round(float(rewards[0]) if rewards else 0.0, 1)}"
    max_drops_before_keep = int(os.environ.get("DAPO_MAX_DROPS_BEFORE_KEEP", "8"))
    if max_drops_before_keep >= 0:
        _DROP_COUNTS[reason] += 1
        if _DROP_COUNTS[reason] > max_drops_before_keep:
            _DROP_COUNTS[reason] = 0
            return DynamicFilterOutput(keep=True, reason=f"{reason}_budget_keep")

    return DynamicFilterOutput(keep=False, reason=reason)
