"""TR-Net: a local terrain-reconstruction head for the PPO stairs policy (START, arXiv 2512.13153).

Why this exists
---------------
START replaces an implicit terrain embedding with an **explicit local heightmap** reconstructed from
egocentric depth, and feeds that heightmap to the locomotion policy:

* TR-Net receives temporal depth images and proprioception, and reconstructs a local heightmap in the
  robot frame (0.5 m behind .. 1.1 m in front, 0.8 m wide, 5 cm resolution);
* the reconstruction is supervised against privileged ground truth with an MSE term;
* the reconstructed map is what the policy then sees, so the policy learns to *use* geometry instead
  of swallowing a generic embedding.

The implementation below follows that recipe with the constraints of this repository:

* the depth input is the task's existing ``depth_image`` observation (8 stacked frames of 18x32),
  used as 8 input channels -- this replaces START's ``H2 = 2`` temporal frames plus its GRU memory,
  because the 8-frame stack already carries the temporal context (no cross-step hidden state is
  needed, which also keeps ``act_inference``/ONNX export stateless);
* proprioception is *not* an extra TR-Net input (the paper's "TR-Net w/o Prop" ablation shows the
  supervision is nearly as good), so the policy's observation set is left untouched;
* the U-Net refinement of the paper is replaced by an MLP decoder over the latent, i.e. the
  "rough decoder" branch; adding the refinement stage is a further upgrade.

Where it plugs in
-----------------
:class:`StairsTrNetParallelLayer` subclasses ``instinct_rl``'s ``ParallelLayer``. That class leaves
unknown block ``class_name`` values unimplemented on purpose (``model = None  # leave for subclass``)
, so the whole extension lives inside ``staris-mj`` and the installed package is untouched. The layer
is selected by name in the agent config:
``encoder_configs = {"class_name": "instinct_mj.rl.trnet:StairsTrNetParallelLayer", ...}``.

The block returns the concatenation ``[depth_latent (128) | reconstructed_heightmap (H*W)]`` as the
policy encoder output, and keeps the raw prediction in ``last_heightmap`` so the training hook in
:mod:`instinct_mj.rl.stairs_trnet_runner` can supervise it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from instinct_rl.modules.parallel_layer import ParallelLayer


class TrNetHeadModel(nn.Module):
    """Depth -> local heightmap, with the depth latent as a by-product.

    ``image_shape`` is the depth stack shape ``(frames, H, W)``; the frames become channels.
    The trunk produces ``latent`` features; the head predicts ``heightmap_hw`` heights (row-major,
    ordered as the supervision grid: ``h`` along x, ``w`` along y).
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        heightmap_hw: tuple[int, int] = (17, 33),
        latent: int = 128,
        hidden_sizes: list[int] | None = None,
        nonlinearity: str = "ReLU",
        normalize_heightmap: bool = True,
        feed_heightmap_to_policy: bool = True,
        heightmap_gain: float = 1.5,
    ):
        super().__init__()
        frames, h, w = image_shape
        self.image_shape = (frames, h, w)
        self.heightmap_hw = (int(heightmap_hw[0]), int(heightmap_hw[1]))
        self.latent_dim = int(latent)
        self.normalize_heightmap = bool(normalize_heightmap)
        # ``feed_heightmap_to_policy=False`` keeps the reconstruction as an auxiliary task only: the
        # actor then sees exactly the same 128-d latent as the stock parkour encoder, which avoids
        # feeding 561 raw O(1) values (random at init) into the actor's MLP.
        self.feed_heightmap_to_policy = bool(feed_heightmap_to_policy)
        self.heightmap_gain = float(heightmap_gain)
        act = getattr(nn, nonlinearity)

        # CNN trunk: 8x18x32 -> 16x18x32 -> 32x9x16 -> flatten
        self.conv = nn.Sequential(
            nn.Conv2d(frames, 16, kernel_size=3, stride=1, padding=1),
            act(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            act(),
        )
        conv_out = 32 * ((h + 1) // 2) * ((w + 1) // 2)
        hidden = list(hidden_sizes or [256, 256])
        layers: list[nn.Module] = []
        last = conv_out
        for size in hidden:
            layers += [nn.Linear(last, size), act()]
            last = size
        layers += [nn.Linear(last, self.latent_dim), act()]
        self.trunk = nn.Sequential(*layers)
        # heightmap head (the "rough decoder" of START; the U-Net refinement is not implemented)
        self.head = nn.Linear(self.latent_dim, self.heightmap_hw[0] * self.heightmap_hw[1])
        self.latent = None
        self.last_heightmap = None
        # cached (detached) depth of the most recent forward, so the supervised step can re-run the
        # network *with* gradients (the rollout forward happens under ``torch.no_grad``).
        self.last_input = None

    def predict(self, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``depth`` -> ``(depth_latent, heightmap)``."""
        x = depth
        if x.dim() == 2:
            x = x.view(-1, *self.image_shape)
        z = self.trunk(self.conv(x).flatten(1))
        hm = self.head(z)
        if self.normalize_heightmap:
            # metres relative to the root; ``heightmap_gain`` bounds the output range
            hm = torch.tanh(hm) * self.heightmap_gain
        return z, hm

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """``depth``: ``(B, frames*H*W)`` or ``(B, frames, H, W)`` -> ``(B, latent + H*W)``."""
        z, hm = self.predict(depth)
        self.latent, self.last_heightmap = z, hm
        # The rollout runs under ``torch.inference_mode``; a clone made *inside* an
        # ``inference_mode(False)`` block is a normal tensor again and can be used for backward later.
        with torch.inference_mode(False):
            self.last_input = depth.detach().clone()
        return torch.cat((z, hm), dim=-1) if self.feed_heightmap_to_policy else z

    def supervised_step(self, depth: torch.Tensor, gt: torch.Tensor, optimizer: torch.optim.Optimizer) -> float | None:
        """One MSE step of TR-Net against the privileged heightmap ``gt`` (START's supervision term).

        ``depth`` is the cached (detached) rollout depth stack the reconstruction is compared against;
        passing it explicitly keeps the deferred batch update (audit B03) consistent instead of always
        re-using the single ``last_input`` of the most recent forward.
        """
        if depth is None:
            return None
        _, pred = self.predict(depth)
        loss = torch.nn.functional.mse_loss(pred, gt.detach())
        if not torch.isfinite(loss):
            return None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        return float(loss.detach())


class StairsTrNetParallelLayer(ParallelLayer):
    """``ParallelLayer`` that understands the ``TrNetHeadModel`` block.

    Everything else (segment bookkeeping, takeout of consumed components, output ordering) is the
    stock behaviour, so the rest of the policy is bit-identical to the parkour PPO network.
    """

    def __init__(self, input_segments, block_configs, **kwargs):
        """Strip the layer-level ``class_name`` before delegating to ``ParallelLayer``.

        ``instinct_rl.modules.encoder_actor_critic`` copies ``encoder_configs`` *before* popping the
        layer ``class_name``, so the copy that reaches ``block_configs`` still carries it, and
        ``ParallelLayer.build_blocks`` would iterate over a bare string. The key has already done its
        job (it selected this subclass), so dropping it is the correct behaviour.
        """
        block_configs = {k: v for k, v in dict(block_configs).items() if k != "class_name"}
        super().__init__(input_segments, block_configs, **kwargs)

    def _build_one_block(self, input_segments, config):
        """Build one encoder block; handles ``TrNetHeadModel`` and defers to the stock builder otherwise."""
        if not isinstance(config, dict):
            raise TypeError(f"encoder block config must be a dict, got {type(config)}: {config!r}")
        model_kwargs = dict(config)
        model_class_name = model_kwargs.pop("class_name")
        if model_class_name != "TrNetHeadModel":
            return super()._build_one_block(input_segments, config)
        image_shape = tuple(input_segments[name] for name in model_kwargs.pop("component_names"))[0]
        output_size = model_kwargs.pop("output_size")
        model_kwargs.pop("takeout_input_components", None)
        model_kwargs.pop("output_shape", None)  # consumed by the layer's segment bookkeeping, not the block
        heightmap_hw = tuple(model_kwargs.pop("heightmap_hw", (17, 33)))
        latent = int(model_kwargs.pop("latent", output_size))
        model = TrNetHeadModel(image_shape, heightmap_hw=heightmap_hw, latent=latent, **model_kwargs)
        # sanity: the block's declared output size must match what it actually returns
        expected = latent + (heightmap_hw[0] * heightmap_hw[1] if model.feed_heightmap_to_policy else 0)
        if output_size != expected:
            raise ValueError(
                f"TrNetHeadModel block '{model_class_name}': output_size {output_size} != "
                f"latent {latent} + heightmap "
                f"{heightmap_hw[0] * heightmap_hw[1] if model.feed_heightmap_to_policy else 0} = {expected}"
            )
        return model
