# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Streaming camera encoder for SANA-WM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from flashdreams.infra.encoder import EncoderConfig, StreamingEncoder, StreamingEncoderCache
from sana_wm.upstream import import_sana_wm


@dataclass(kw_only=True)
class SanaWMCameraInput:
    """Raw camera poses/intrinsics for the next pixel chunk."""

    poses: Tensor
    """Camera-to-world matrices, shape ``[T, 4, 4]``."""

    intrinsics: Tensor
    """Vector intrinsics ``[fx, fy, cx, cy]``, shape ``[T, 4]``."""


@dataclass(kw_only=True)
class SanaWMCameraCondition:
    """Model-ready camera conditioning for one stage-1 latent chunk."""

    camera_conditions: Tensor
    """UCPE camera conditions, shape ``[1, T_lat, 20]``."""

    chunk_plucker: Tensor
    """Chunk Pluecker tensor, shape ``[1, 48, T_lat, H_lat, W_lat]``."""

    start_f: int
    end_f: int


@dataclass(kw_only=True)
class SanaWMCameraEncoderCache(StreamingEncoderCache):
    """Accumulated pixel-camera history for a rollout."""

    poses: Tensor | None = None
    intrinsics: Tensor | None = None


@dataclass(kw_only=True)
class SanaWMCameraEncoderConfig(EncoderConfig):
    """Config for the SANA-WM per-step camera encoder."""

    _target: type["SanaWMCameraEncoder"] = field(
        default_factory=lambda: SanaWMCameraEncoder
    )

    sana_repo: Path
    target_height: int = 704
    target_width: int = 1280
    vae_stride: tuple[int, int, int] = (8, 32, 32)
    refiner_block_size: int = 3
    sink_size: int = 1


class SanaWMCameraEncoder(StreamingEncoder[SanaWMCameraEncoderCache]):
    """Turn interactive camera chunks into SANA-WM raymap/Pluecker tensors."""

    config: SanaWMCameraEncoderConfig

    def __init__(self, config: SanaWMCameraEncoderConfig) -> None:
        super().__init__(config)
        self.config = config
        import_sana_wm(config.sana_repo)
        from diffusion.utils.cam_utils import compute_raymap, get_pose_inverse  # noqa: PLC0415

        self._compute_raymap = compute_raymap
        self._get_pose_inverse = get_pose_inverse

    def initialize_autoregressive_cache(self, **_context: Any) -> SanaWMCameraEncoderCache:
        return SanaWMCameraEncoderCache()

    @property
    def _latent_hw(self) -> tuple[int, int]:
        return (
            int(self.config.target_height) // int(self.config.vae_stride[-1]),
            int(self.config.target_width) // int(self.config.vae_stride[-1]),
        )

    def _chunk_bounds(self, autoregressive_index: int) -> tuple[int, int]:
        block = int(self.config.refiner_block_size)
        sink = int(self.config.sink_size)
        if autoregressive_index == 0:
            return 0, sink + block
        start = sink + autoregressive_index * block
        return start, start + block

    def _append_history(
        self,
        cache: SanaWMCameraEncoderCache,
        input: SanaWMCameraInput,
    ) -> tuple[Tensor, Tensor]:
        poses = input.poses.detach()
        intrinsics = input.intrinsics.detach()
        if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
            raise ValueError(f"poses must have shape [T,4,4], got {tuple(poses.shape)}")
        if intrinsics.ndim != 2 or intrinsics.shape[-1] != 4:
            raise ValueError(
                f"intrinsics must have shape [T,4], got {tuple(intrinsics.shape)}"
            )
        if poses.shape[0] != intrinsics.shape[0]:
            raise ValueError(
                f"poses/intrinsics length mismatch: {poses.shape[0]} vs {intrinsics.shape[0]}"
            )
        poses = poses.to(dtype=torch.float32)
        intrinsics = intrinsics.to(device=poses.device, dtype=torch.float32)
        if cache.poses is None:
            cache.poses = poses
            cache.intrinsics = intrinsics
        else:
            cache.poses = torch.cat([cache.poses.to(poses.device), poses], dim=0)
            assert cache.intrinsics is not None
            cache.intrinsics = torch.cat(
                [cache.intrinsics.to(intrinsics.device), intrinsics],
                dim=0,
            )
        return cache.poses, cache.intrinsics

    def _pack_camera_conditions(
        self,
        poses_c2w: Tensor,
        intrinsics_vec4: Tensor,
    ) -> tuple[Tensor, Tensor]:
        device = poses_c2w.device
        vae_t = int(self.config.vae_stride[0])
        latent_h, latent_w = self._latent_hw
        num_frames = int(poses_c2w.shape[0])
        latent_frames = (num_frames - 1) // vae_t + 1

        first_inv = self._get_pose_inverse(poses_c2w[0:1]).squeeze(0)
        poses_rel = torch.matmul(first_inv, poses_c2w[1:])
        poses = torch.cat([torch.eye(4, device=device).unsqueeze(0), poses_rel], dim=0)

        intrinsics_latent = intrinsics_vec4.clone()
        intrinsics_latent[:, [0, 2]] *= latent_w / float(self.config.target_width)
        intrinsics_latent[:, [1, 3]] *= latent_h / float(self.config.target_height)

        time_indices = torch.arange(0, num_frames, vae_t, device=device)
        if int(time_indices.numel()) > latent_frames:
            time_indices = time_indices[:latent_frames]
        raymap = torch.cat(
            [
                poses[time_indices].reshape(int(time_indices.numel()), -1),
                intrinsics_latent[time_indices],
            ],
            dim=-1,
        )

        chunks: list[Tensor] = []
        for start in time_indices - (vae_t - 1):
            s = max(0, int(start.item()))
            e = s + vae_t
            chunk_poses = poses[s:e]
            chunk_intrinsics = intrinsics_latent[s:e]
            if chunk_poses.shape[0] < vae_t:
                pad = vae_t - int(chunk_poses.shape[0])
                chunk_poses = torch.cat(
                    [chunk_poses, chunk_poses[-1:].repeat(pad, 1, 1)],
                    dim=0,
                )
                chunk_intrinsics = torch.cat(
                    [chunk_intrinsics, chunk_intrinsics[-1:].repeat(pad, 1)],
                    dim=0,
                )
            plucker = self._compute_raymap(
                chunk_intrinsics,
                chunk_poses,
                latent_h,
                latent_w,
                use_plucker=True,
            )
            chunks.append(plucker.permute(0, 3, 1, 2).reshape(-1, latent_h, latent_w))
        chunk_plucker = torch.stack(chunks).permute(1, 0, 2, 3)
        return raymap, chunk_plucker

    def forward(
        self,
        input: SanaWMCameraInput,
        autoregressive_index: int,
        cache: SanaWMCameraEncoderCache,
    ) -> SanaWMCameraCondition:
        poses, intrinsics = self._append_history(cache, input)
        start_f, end_f = self._chunk_bounds(autoregressive_index)

        required_pixel_frames = (end_f - 1) * int(self.config.vae_stride[0]) + 1
        if poses.shape[0] < required_pixel_frames:
            raise ValueError(
                f"AR {autoregressive_index} needs {required_pixel_frames} accumulated "
                f"camera frames, got {poses.shape[0]}."
            )

        raymap, chunk_plucker = self._pack_camera_conditions(
            poses[:required_pixel_frames],
            intrinsics[:required_pixel_frames],
        )
        return SanaWMCameraCondition(
            camera_conditions=raymap[start_f:end_f].unsqueeze(0),
            chunk_plucker=chunk_plucker[:, start_f:end_f].unsqueeze(0),
            start_f=start_f,
            end_f=end_f,
        )
