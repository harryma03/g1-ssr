"""Migrate the untrained constant-friction input of legacy parkour checkpoints."""

import torch


@torch.no_grad()
def migrate_constant_input(linear, norm, index, optimizer):
    """Preserve the old network at raw feature value zero, then learn variation.

    Legacy unexpanded geom_friction was constant across all worlds; its centered
    context was zero. An untrained weight on this constant input must not receive
    a huge normalized value when proper per-world randomization is enabled.
    Absorb its constant contribution into the bias, zero only that weight column
    and its optimizer moments, and use unit variance for the new standardized
    physical context. Other inputs, trained dynamics, and the actor are retained.
    """
    constant = -norm.mean[index] / norm.std()[index]
    linear.bias.add_(linear.weight[:, index] * constant)
    linear.weight[:, index].zero_()
    for value in optimizer.state.get(linear.weight, {}).values():
        if isinstance(value, torch.Tensor) and value.shape == linear.weight.shape:
            value[:, index].zero_()
    norm.mean[index] = 0.
    norm.var[index] = 1.
