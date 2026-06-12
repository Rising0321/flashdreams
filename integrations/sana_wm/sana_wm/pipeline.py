# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native FlashDreams pipeline for SANA-WM streaming."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import Tensor

from flashdreams.infra.pipeline import (
    StreamInferencePipeline,
    StreamInferencePipelineCache,
    StreamInferencePipelineConfig,
)
from sana_wm.decoder import SanaWMLTXDecoder, SanaWMLTXDecoderCache
from sana_wm.encoder import SanaWMCameraEncoderCache
from sana_wm.transformer import SanaWMStage1TransformerCache


@dataclass(kw_only=True)
class SanaWMStreamingPipelineCache(
    StreamInferencePipelineCache[
        SanaWMCameraEncoderCache,
        SanaWMStage1TransformerCache,
        SanaWMLTXDecoderCache,
    ]
):
    """SANA-WM rollout cache."""


@dataclass(kw_only=True)
class SanaWMStreamingPipelineConfig(StreamInferencePipelineConfig):
    """Config for the native SANA-WM streaming pipeline."""

    _target: type["SanaWMStreamingPipeline"] = field(
        default_factory=lambda: SanaWMStreamingPipeline
    )

    fps: int = 16
    negative_prompt: str = ""
    seed: int | None = None


class SanaWMStreamingPipeline(
    StreamInferencePipeline[
        SanaWMCameraEncoderCache,
        SanaWMStage1TransformerCache,
        SanaWMLTXDecoderCache,
    ]
):
    """SANA-WM as ``encoder -> stage1 diffusion -> refiner/VAE decoder``."""

    config: SanaWMStreamingPipelineConfig

    def __init__(self, config: SanaWMStreamingPipelineConfig) -> None:
        super().__init__(config)
        self.config = config

    @property
    def sana_decoder(self) -> SanaWMLTXDecoder:
        assert isinstance(self.decoder, SanaWMLTXDecoder)
        return self.decoder

    def initialize_cache(
        self,
        *,
        text: list[str],
        image: Tensor,
        negative_text: str | None = None,
        fps: int | None = None,
        n_active_frames: int | None = None,
        release_oneshot_encoders: bool = True,
    ) -> SanaWMStreamingPipelineCache:
        """Initialize SANA-WM caches from prompt text and first frame."""
        assert len(text) == 1, "SANA-WM currently supports one prompt per rollout."
        assert self.encoder is not None, "SANA-WM requires a camera encoder."
        assert self.decoder is not None, "SANA-WM requires the LTX decoder."
        self._ensure_oneshot_encoders_loaded()
        first_latent = self.sana_decoder.encode_first_frame(image)

        parent = super().initialize_cache(
            transformer_context={
                "text": text,
                "negative_text": negative_text
                if negative_text is not None
                else self.config.negative_prompt,
                "first_latent": first_latent,
                "seed": self.config.seed
                if self.config.seed is not None
                else self.config.diffusion_model.seed,
            },
            decoder_context={
                "prompt": text[0],
                "fps": int(fps if fps is not None else self.config.fps),
                "latent_channels": int(first_latent.shape[1]),
                "latent_h": int(first_latent.shape[3]),
                "latent_w": int(first_latent.shape[4]),
                "n_active_frames": n_active_frames,
            },
        )
        cache = SanaWMStreamingPipelineCache(
            transformer_cache=cast(SanaWMStage1TransformerCache, parent.transformer_cache),
            encoder_cache=cast(SanaWMCameraEncoderCache, parent.encoder_cache),
            decoder_cache=cast(SanaWMLTXDecoderCache, parent.decoder_cache),
        )
        if release_oneshot_encoders:
            self.release_oneshot_encoders()
        return cache

    def _ensure_oneshot_encoders_loaded(self) -> None:
        transformer = self.diffusion_model.transformer
        ensure = getattr(transformer, "ensure_context_encoder_loaded", None)
        if callable(ensure):
            ensure()

    def release_oneshot_encoders(self) -> None:
        """Free one-shot prompt encoders after per-rollout embeddings are cached."""
        transformer = self.diffusion_model.transformer
        release = getattr(transformer, "release_oneshot_encoders", None)
        if callable(release):
            release()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_num_input_frames(self, autoregressive_index: int) -> int:
        """Camera frames expected for the next AR step."""
        ratio = self.sana_decoder.temporal_compression_ratio
        block = self.sana_decoder.config.block_size
        if autoregressive_index == 0:
            return int(block * ratio + 1)
        return int(block * ratio)

    def get_num_output_frames(self, autoregressive_index: int) -> int:
        """Pixel frames emitted by the next AR step."""
        ratio = self.sana_decoder.temporal_compression_ratio
        return int(self.sana_decoder.config.block_size * ratio)

    def generate(
        self,
        autoregressive_index: int,
        cache: SanaWMStreamingPipelineCache,
        input: Any = None,
    ) -> Tensor:
        return super().generate(
            autoregressive_index=autoregressive_index,
            cache=cache,
            input=input,
        )
