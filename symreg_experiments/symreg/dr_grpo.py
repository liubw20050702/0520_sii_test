"""Dr.GRPO-style policy-gradient loss reducer for Slime."""

from __future__ import annotations

import os
from collections.abc import Callable

import torch


def get_pg_loss_reducer(
    total_lengths: list[int],
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    calculate_per_token_loss: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a reducer that divides each sample loss by a constant.

    Slime's default sample reducer divides each sample by its effective response
    token count. Dr.GRPO-style reduction uses a constant denominator to reduce
    length bias. This implementation assumes context parallel size 1, matching
    the symreg smoke scripts.
    """

    lengths = [int(mask.numel()) for mask in loss_masks]
    if not lengths:
        return lambda values: values.sum() * 0.0

    configured = os.environ.get("DR_GRPO_DENOM", "").strip()
    if configured:
        denom = float(configured)
    else:
        denom = float(max(max(lengths), 1))
    denom = max(denom, 1.0)

    def reduce(values: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(values, lengths)
        sample_losses = []
        for chunk, mask in zip(chunks, loss_masks, strict=False):
            local_mask = mask.to(device=chunk.device, dtype=chunk.dtype)
            sample_losses.append((chunk * local_mask).sum() / denom)
        if not sample_losses:
            return values.sum() * 0.0
        return torch.stack(sample_losses).mean()

    return reduce
