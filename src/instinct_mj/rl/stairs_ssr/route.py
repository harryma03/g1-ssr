"""Tensor operations for per-environment route transitions."""

import torch

FORWARD, HOLD, BACKWARD, FINISH = range(4)


def command_direction(vx):
    return torch.where(vx < 0, -1.0, 1.0)


def forward_style_pair(previous_vx, vx):
    return (previous_vx > 0) & (vx > 0)


def bidirectional_style_pair(previous_vx, vx, flat, reference_valid):
    backward = (previous_vx < 0) & (vx < 0) & flat
    return (forward_style_pair(previous_vx, vx) | backward) & reference_valid


def next_phase(phase, time, progress, outward, forward_seconds, hold_seconds,
               lateral, random_turn):
    turn = progress >= outward
    turn |= random_turn & (time >= forward_seconds) & (progress >= 0.35)
    backward = (phase == HOLD) & (time >= hold_seconds)
    phase = torch.where((phase == FORWARD) & turn, HOLD, phase)
    phase = torch.where(backward, BACKWARD, phase)
    return torch.where(
        (phase == BACKWARD) & (progress <= 0.12) & (lateral.abs() <= 0.22),
        FINISH, phase,
    )
