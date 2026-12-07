"""Exact sagittal reflection, built from actual G1 joint names, not MJCF indices."""

import torch
from torch import nn

from .config import TERRAIN_SHAPE, UNIFIED_CRITIC_DIM


def swap_index(n):
    assert n % 2 == 0
    return torch.cat((torch.arange(n // 2, n), torch.arange(n // 2)))


def joint_mirror(names):
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("SSR requires the 29 named G1 joints in policy/action order")
    index, signs = [], []
    for name in names:
        peer = (
            name.replace("left_", "right_")
            if name.startswith("left_")
            else name.replace("right_", "left_")
        )
        index.append(names.index(peer))
        signs.append(-1.0 if "roll" in name or "yaw" in name else 1.0)
    idx, sign = torch.tensor(index), torch.tensor(signs)
    if not torch.equal(idx[idx], torch.arange(29)) or not torch.equal(
        sign * sign[idx], torch.ones(29)
    ):
        raise ValueError("Joint mirror must be an involution")
    return idx, sign


class Mirror(nn.Module):
    def __init__(self, joint_names):
        super().__init__()
        j, s = joint_mirror(list(joint_names))
        self.register_buffer("joint_index", j)
        self.register_buffer("joint_sign", s)
        self.register_buffer(
            "proprio_index", torch.cat((torch.arange(9), j + 9, j + 38, j + 67))
        )
        self.register_buffer(
            "proprio_sign",
            torch.cat(
                (
                    torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0]),
                    s,
                    s,
                    s,
                )
            ),
        )

    def action(self, x):
        return x[..., self.joint_index] * self.joint_sign

    def proprio(self, x):
        return x[..., self.proprio_index] * self.proprio_sign

    @staticmethod
    def polar(x):
        return x * x.new_tensor([1.0, -1.0, 1.0])

    @staticmethod
    def latent(x):
        chunks = x.split(16, dim=-1)
        return torch.cat([torch.cat((c[..., 8:], c[..., :8]), -1) for c in chunks], -1)

    def actor(self, x):
        rear = x[..., 147:]
        rear_left, rear_right = rear.tensor_split(2, dim=-1)
        return torch.cat(
            (
                self.proprio(x[..., :96]),
                self.latent(x[..., 96:144]),
                self.polar(x[..., 144:147]),
                rear_right,
                rear_left,
            ),
            -1,
        )

    def critic(self, x):
        # [prop, v, feet_v(L,R), contact(L,R), hands(L,R), feet(L,R), Hb[x,y], Hf[L,R,x,y]]
        pair = lambda y: self.polar(y.reshape(*y.shape[:-1], 2, 3).flip(-2)).flatten(-2)
        shape = TERRAIN_SHAPE if x.shape[-1] == UNIFIED_CRITIC_DIM else (18, 10)
        hb = x[..., 119:-100].unflatten(-1, shape).flip(-1).flatten(-2)
        hf = x[..., -100:].unflatten(-1, (2, 10, 5)).flip((-3, -1)).flatten(-3)
        return torch.cat(
            (
                self.proprio(x[..., :96]),
                self.polar(x[..., 96:99]),
                pair(x[..., 99:105]),
                x[..., 105:107].flip(-1),
                pair(x[..., 107:113]),
                pair(x[..., 113:119]),
                hb,
                hf,
            ),
            -1,
        )


class EquivariantLinear(nn.Module):
    """Project W,b onto intertwiners: W_eff=(W+M_out W M_in)/2.

    Hidden spaces use paired channels so ELU/tanh/sigmoid commute with reflection.
    Signed physical coordinates are only used at inputs or final linear outputs.
    """

    def __init__(
        self,
        ni,
        no,
        input_index=None,
        input_sign=None,
        output_index=None,
        output_sign=None,
    ):
        super().__init__()
        self.linear = nn.Linear(ni, no)
        self.register_buffer(
            "ii", swap_index(ni) if input_index is None else input_index.clone()
        )
        self.register_buffer(
            "si", torch.ones(ni) if input_sign is None else input_sign.clone()
        )
        self.register_buffer(
            "oi", swap_index(no) if output_index is None else output_index.clone()
        )
        self.register_buffer(
            "so", torch.ones(no) if output_sign is None else output_sign.clone()
        )

    def projected_parameters(self):
        w, b = self.linear.weight, self.linear.bias
        w = (w + w[self.oi][:, self.ii] * self.so[:, None] * self.si[None, :]) * 0.5
        b = (b + b[self.oi] * self.so) * 0.5
        return w, b

    def forward(self, x):
        return nn.functional.linear(x, *self.projected_parameters())


def equivariant_mlp(
    ni,
    hidden,
    no,
    input_index=None,
    input_sign=None,
    output_index=None,
    output_sign=None,
):
    layers = []
    for width in hidden:
        layers.extend((EquivariantLinear(ni, width, input_index, input_sign), nn.ELU()))
        ni, input_index, input_sign = width, None, None
    layers.append(
        EquivariantLinear(ni, no, input_index, input_sign, output_index, output_sign)
    )
    return nn.Sequential(*layers)


class EquivariantConv(nn.Module):
    def __init__(self, ni, no, kernel, stride, lift=False):
        super().__init__()
        self.conv = nn.Conv2d(ni, no, kernel, stride)
        self.register_buffer("ii", torch.arange(ni) if lift else swap_index(ni))
        self.register_buffer("oi", swap_index(no))

    def forward(self, x):
        w, b = self.conv.weight, self.conv.bias
        w = (w + w[self.oi][:, self.ii].flip(-1)) * 0.5
        b = (b + b[self.oi]) * 0.5
        return nn.functional.conv2d(x, w, b, stride=self.conv.stride)


def paired_concat(x, y):
    xl, xr = x.chunk(2, -1)
    yl, yr = y.chunk(2, -1)
    return torch.cat((xl, yl, xr, yr), -1)


class EquivariantGRU(nn.Module):
    def __init__(self, size=256, input_size=None):
        super().__init__()
        gates = torch.cat([swap_index(size) + k * size for k in range(3)])
        self.x_proj = EquivariantLinear(input_size or size, 3 * size, output_index=gates)
        self.h_proj = EquivariantLinear(size, 3 * size, output_index=gates)

    def forward(self, x, h):
        return self._transition(self.x_proj(x), self.h_proj(h), h)

    @staticmethod
    def _transition(inputs, recurrent, h):
        xr, xz, xn = inputs.chunk(3, -1)
        hr, hz, hn = recurrent.chunk(3, -1)
        r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * n + z * h

    def forward_sequence(self, inputs, hidden, reset_before):
        projected = self.x_proj(inputs)
        recurrent_parameters = self.h_proj.projected_parameters()
        states = []
        for features, reset in zip(projected.unbind(), reset_before.unbind()):
            hidden = hidden.masked_fill(reset[:, None], 0)
            recurrent = nn.functional.linear(hidden, *recurrent_parameters)
            hidden = self._transition(features, recurrent, hidden)
            states.append(hidden)
        return torch.stack(states)
