# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM stage-1 scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from flashdreams.infra.diffusion.scheduler import (
    FlowPredictor,
    Scheduler,
    SchedulerConfig,
)


@dataclass(kw_only=True)
class SanaWMFlowMatchEulerSchedulerConfig(SchedulerConfig):
    """Exact SANA-WM distilled Euler schedule.

    SANA-WM's upstream sampler uses diffusers'
    ``FlowMatchEulerDiscreteScheduler.step(..., per_token_timesteps=...)``.
    The per-token path matters for AR0 because frame 0 is a clean conditioned
    latent while the rest of the chunk is denoised. This scheduler preserves
    that update while still fitting FlashDreams' scheduler contract.
    """

    _target: type["SanaWMFlowMatchEulerScheduler"] = field(
        default_factory=lambda: SanaWMFlowMatchEulerScheduler
    )

    fixed_timesteps: tuple[float, ...] = (1000.0, 960.0, 889.0, 727.0, 0.0)
    """Explicit distilled timestep schedule, including the terminal ``0``."""

    num_train_timesteps: int = 1000
    """Training timestep scale used to convert timesteps to sigmas."""

    base_chunk_frames: int = 3
    """Unconditioned latent frames per AR chunk."""

    conditioned_prefix_frames: int = 1
    """Clean latent frames at the start of AR0."""


class SanaWMFlowMatchEulerScheduler(Scheduler):
    """Diffusers Euler scheduler with SANA-WM's per-token timestep mask."""

    config: SanaWMFlowMatchEulerSchedulerConfig

    def __init__(self, config: SanaWMFlowMatchEulerSchedulerConfig) -> None:
        super().__init__(config)
        self.config = config

    def _diffusers_scheduler(self, device: torch.device) -> tuple[Any, Tensor]:
        try:
            sampler_mod = __import__(
                "diffusion.scheduler.self_forcing_flow_euler_sampler",
                fromlist=["FlowMatchEulerDiscreteScheduler"],
            )
            scheduler_cls = sampler_mod.FlowMatchEulerDiscreteScheduler
        except ModuleNotFoundError:
            from diffusers import FlowMatchEulerDiscreteScheduler as scheduler_cls

        steps = tuple(float(v) for v in self.config.fixed_timesteps)
        if len(steps) < 2 or steps[-1] != 0.0:
            raise ValueError(
                "fixed_timesteps must contain >=2 values and end with 0, "
                f"got {steps}."
            )
        scheduler = scheduler_cls(shift=1.0)
        scheduler.set_timesteps(
            sigmas=[t / float(self.config.num_train_timesteps) for t in steps[:-1]],
            device=device,
        )
        return scheduler, scheduler.timesteps

    def _is_conditioned_first_chunk(self, latent: Tensor) -> bool:
        return (
            int(self.config.conditioned_prefix_frames) > 0
            and int(latent.shape[2])
            > int(self.config.base_chunk_frames)
        )

    def _per_token_timesteps(self, latent: Tensor, timestep: Tensor) -> Tensor:
        batch_size, _, frames, height, width = latent.shape
        spatial_tokens = int(height) * int(width)
        t_dev = timestep.to(device=latent.device, dtype=torch.float32).reshape(1)

        if not self._is_conditioned_first_chunk(latent):
            return t_dev.expand(batch_size, int(frames) * spatial_tokens)

        timestep_frames = t_dev.expand(batch_size, int(frames)).clone()
        prefix = min(int(self.config.conditioned_prefix_frames), int(frames))
        timestep_frames[:, :prefix] = 0.0
        return (
            timestep_frames[:, :, None]
            .expand(batch_size, int(frames), spatial_tokens)
            .reshape(batch_size, -1)
        )

    def sample(
        self,
        initial_noise: Tensor,
        predict_flow: FlowPredictor,
        rng: torch.Generator | None = None,
    ) -> Tensor:
        del rng
        scheduler, timesteps = self._diffusers_scheduler(initial_noise.device)
        noisy = initial_noise
        input_dtype = initial_noise.dtype

        for timestep in timesteps:
            flow = predict_flow(noisy, timestep.to(dtype=torch.float32))
            context_prefix = None
            if self._is_conditioned_first_chunk(noisy):
                prefix = int(self.config.conditioned_prefix_frames)
                context_prefix = noisy[:, :, :prefix].clone()

            batch_size, channels, frames, height, width = noisy.shape
            denoised = scheduler.step(
                flow.reshape(batch_size, channels, -1).transpose(1, 2),
                timestep,
                noisy.reshape(batch_size, channels, -1).transpose(1, 2),
                per_token_timesteps=self._per_token_timesteps(noisy, timestep),
                return_dict=False,
            )[0]
            noisy = denoised.transpose(1, 2).reshape(
                batch_size,
                channels,
                frames,
                height,
                width,
            )
            if context_prefix is not None:
                noisy[:, :, : context_prefix.shape[2]] = context_prefix
            noisy = noisy.to(input_dtype)
        return noisy

    def add_noise(
        self,
        clean_input: Tensor,
        timestep: Tensor,
        rng: torch.Generator | None = None,
    ) -> Tensor:
        sigma = (timestep.to(device=clean_input.device, dtype=torch.float32) / 1000.0).reshape(())
        noise = torch.empty_like(clean_input).normal_(generator=rng)
        return ((1.0 - sigma) * clean_input + sigma * noise).to(clean_input.dtype)
