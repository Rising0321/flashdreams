# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM refiner + causal LTX2 VAE streaming decoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from flashdreams.infra.compile import CompileMode
from flashdreams.infra.decoder import (
    DecoderConfig,
    StreamingDecoderCache,
    StreamingVideoDecoder,
)
from sana_wm.refiner_graph import (
    SanaRefinerChunkRunner,
    SanaRefinerGraphAdapter,
    SanaRefinerPredictorProxy,
)
from sana_wm.upstream import import_sana_wm, parse_inference_config


@dataclass(kw_only=True)
class SanaWMLTXDecoderCache(StreamingDecoderCache):
    """Per-rollout refiner and causal VAE state."""

    refiner_runner: Any
    vae_decoder: Any
    sink_seed: Tensor | None = None


@dataclass(kw_only=True)
class SanaWMLTXDecoderConfig(DecoderConfig):
    """Config for SANA-WM's LTX2 refiner + causal VAE decoder."""

    _target: type["SanaWMLTXDecoder"] = field(default_factory=lambda: SanaWMLTXDecoder)

    sana_repo: Path
    config_path: Path
    causal_vae_path: Path
    refiner_root: Path
    gemma_root: Path
    dtype: torch.dtype = torch.bfloat16
    target_height: int = 704
    target_width: int = 1280
    vae_stride: tuple[int, int, int] = (8, 32, 32)
    sink_size: int = 1
    block_size: int = 3
    kv_max_frames: int = 11
    seed: int = 42
    sigmas: tuple[float, ...] = (0.909375, 0.725, 0.421875, 0.0)
    """Refiner Euler sigma schedule (canonical distilled 3-step schedule).

    Each denoise step costs one full refiner transformer forward (~0.35 s at
    720p), so shorter schedules like ``(0.909375, 0.421875, 0.0)`` (2-step) or
    ``(0.909375, 0.0)`` (1-step) trade refinement detail for serving latency.
    """
    drop_first_pixel: bool = True
    skip_refiner: bool = False
    compile_refiner: bool = True
    """``torch.compile`` the LTX2 refiner transformer.

    The causal VAE streaming decoder is intentionally left eager because
    upstream reports that compiling it corrupts cross-chunk state.
    """

    compile_refiner_mode: CompileMode = "max-autotune-no-cudagraphs"
    compile_refiner_dynamic: bool = True
    use_refiner_cuda_graph: bool = True
    """Enable steady-state CUDA Graph replay for refiner predict steps."""

    refiner_cuda_graph_warmup_iters: int = 2
    """Eager refiner predict calls before CUDA-graph capture."""


class SanaWMLTXDecoder(StreamingVideoDecoder[SanaWMLTXDecoderCache]):
    """Refine stage-1 latent chunks and decode them to RGB chunks."""

    config: SanaWMLTXDecoderConfig

    def __init__(self, config: SanaWMLTXDecoderConfig) -> None:
        super().__init__(config)
        self.config = config
        upstream = import_sana_wm(config.sana_repo)
        self._upstream = upstream
        self._sana_config = parse_inference_config(
            sana_repo=config.sana_repo,
            config_path=config.config_path,
        )
        self._sana_config.vae.vae_type = "LTX2VAE_diffusers_causal"
        self._sana_config.vae.vae_pretrained = str(Path(config.causal_vae_path).expanduser())
        self._vae_dtype = upstream.get_weight_dtype(self._sana_config.vae.weight_dtype)
        self.vae = upstream.get_vae(
            self._sana_config.vae.vae_type,
            self._sana_config.vae.vae_pretrained,
            device="cpu",
            dtype=self._vae_dtype,
            config=self._sana_config.vae,
        )
        if hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
        if hasattr(self.vae, "use_framewise_encoding"):
            self.vae.use_framewise_encoding = True
            self.vae.use_framewise_decoding = True
            self.vae.tile_sample_stride_num_frames = getattr(
                self._sana_config.vae,
                "tile_sample_stride_num_frames",
                64,
            )
            self.vae.tile_sample_min_num_frames = getattr(
                self._sana_config.vae,
                "tile_sample_min_num_frames",
                96,
            )

        self.refiner = None
        self._refiner_transformer_compiled = False
        if not config.skip_refiner:
            self.refiner = upstream.DiffusersLTX2Refiner(
                refiner_root=str(Path(config.refiner_root).expanduser()),
                gemma_root=str(Path(config.gemma_root).expanduser()),
                dtype=config.dtype,
                device="cpu",
            )
            self.refiner.offload_video_unused_audio_modules("cpu")

    @property
    def spatial_compression_ratio(self) -> int:
        return int(self.config.vae_stride[-1])

    @property
    def temporal_compression_ratio(self) -> int:
        return int(self.config.vae_stride[0])

    @property
    def device(self) -> torch.device:
        try:
            return next(self.vae.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        device = self.device
        if self.refiner is not None:
            self.refiner.device = device
            self.refiner.offload_video_unused_audio_modules("cpu")
        return self

    def _compile_refiner_transformer_once(self) -> None:
        if (
            self.refiner is None
            or not self.config.compile_refiner
            or self._refiner_transformer_compiled
        ):
            return
        self.refiner.transformer = torch.compile(
            self.refiner.transformer,
            mode=self.config.compile_refiner_mode,
            dynamic=self.config.compile_refiner_dynamic,
        )
        self._refiner_transformer_compiled = True

    def to(self, *args: Any, **kwargs: Any) -> "SanaWMLTXDecoder":
        super().to(*args, **kwargs)
        device_arg = kwargs.get("device")
        if device_arg is None and args:
            first = args[0]
            if isinstance(first, (str, torch.device, int)):
                device_arg = first
        if device_arg is not None:
            device = torch.device(device_arg)
            self.vae.to(device)
            if self.refiner is not None:
                self.refiner.device = device
                self.refiner.to(device)
                self.refiner.offload_video_unused_audio_modules("cpu")
                self._compile_refiner_transformer_once()
        return self

    @torch.no_grad()
    def encode_first_frame(self, image: Tensor) -> Tensor:
        """Encode one ``[-1, 1]`` first-frame tensor into a SANA-WM latent."""
        if image.ndim == 4:
            # [T, C, H, W] -> [B, C, T, H, W]
            image = image.unsqueeze(0).permute(0, 2, 1, 3, 4)
        elif image.ndim != 5:
            raise ValueError(
                "first frame image must be [T,C,H,W] or [B,C,T,H,W], "
                f"got {tuple(image.shape)}"
            )
        if image.shape[2] != 1:
            raise ValueError(f"first frame image must have T=1, got {tuple(image.shape)}")
        return self._upstream.vae_encode(
            self._sana_config.vae.vae_type,
            self.vae,
            image.to(self.device, dtype=self._vae_dtype),
            device=self.device,
        ).to(self.config.dtype)

    def initialize_autoregressive_cache(
        self,
        *,
        prompt: str,
        fps: int,
        latent_channels: int,
        latent_h: int,
        latent_w: int,
        n_active_frames: int | None = None,
        **_unused: Any,
    ) -> SanaWMLTXDecoderCache:
        runner = None
        if not self.config.skip_refiner:
            if self.refiner is None:
                raise RuntimeError("SANA-WM refiner is not initialized.")
            self._compile_refiner_transformer_once()
            prompt_embeds, prompt_attention_mask = self.refiner._encode_prompt(prompt)
            refiner_mod = __import__(
                "diffusion.refiner.diffusers_ltx2_refiner",
                fromlist=["RefinerChunkRunner"],
            )
            sigmas = torch.tensor(
                self.config.sigmas,
                dtype=torch.float32,
                device=self.device,
            )
            refiner_proxy = SanaRefinerPredictorProxy(self.refiner)
            upstream_runner = refiner_mod.RefinerChunkRunner(
                refiner_proxy,
                prompt_embeds=prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                fps=float(fps),
                sigmas=sigmas,
                source_sink_frames=int(self.config.sink_size),
                block_size=int(self.config.block_size),
                kv_max_frames=int(self.config.kv_max_frames),
                seed=int(self.config.seed),
                spatial_shape=(int(latent_h), int(latent_w)),
                n_active_frames=n_active_frames,
                latent_channels=int(latent_channels),
                batch_size=1,
            )
            graph_adapter = None
            if self.config.use_refiner_cuda_graph:
                max_history_frames = int(self.config.kv_max_frames) - int(
                    self.config.sink_size
                )
                graph_adapter = SanaRefinerGraphAdapter(
                    refiner=self.refiner,
                    block_size=int(self.config.block_size),
                    max_history_frames=max_history_frames,
                    tokens_per_frame=int(upstream_runner._tokens_per_frame),
                    history_layer_mask=tuple(
                        bool(v) for v in upstream_runner._history_layer_mask
                    ),
                    warmup_iters=int(self.config.refiner_cuda_graph_warmup_iters),
                )
                refiner_proxy.graph_adapter = graph_adapter
            runner = SanaRefinerChunkRunner(
                upstream_runner,
                graph_adapter=graph_adapter,
            )
        ltx_mod = __import__(
            "diffusion.model.ltx2",
            fromlist=["CausalVaeStreamingDecoder"],
        )
        vae_decoder = ltx_mod.CausalVaeStreamingDecoder(self.vae)
        vae_decoder.reset()
        return SanaWMLTXDecoderCache(
            refiner_runner=runner,
            vae_decoder=vae_decoder,
        )

    def get_output_temporal_size(
        self,
        autoregressive_index: int,
        input_temporal_size: int,
    ) -> int:
        out = int(input_temporal_size) * self.temporal_compression_ratio
        if autoregressive_index == 0 and self.config.drop_first_pixel:
            out -= 1
        return out

    def get_input_temporal_size(
        self,
        autoregressive_index: int,
        output_temporal_size: int,
    ) -> int:
        adjusted = int(output_temporal_size)
        if autoregressive_index == 0 and self.config.drop_first_pixel:
            adjusted += 1
        assert adjusted % self.temporal_compression_ratio == 0
        return adjusted // self.temporal_compression_ratio

    def forward(
        self,
        input: Tensor,
        autoregressive_index: int,
        cache: SanaWMLTXDecoderCache,
    ) -> Tensor:
        """Refine and decode one stage-1 latent chunk."""
        if input.ndim != 5:
            raise ValueError(f"decoder input must be [B,C,T,H,W], got {tuple(input.shape)}")
        sink = int(self.config.sink_size)
        block = int(self.config.block_size)
        if autoregressive_index == 0:
            cache.sink_seed = input[:, :, :sink].contiguous()
            clean_block = input[:, :, sink:].contiguous()
            block_start = sink
        else:
            if cache.sink_seed is None:
                raise RuntimeError("decoder cache is missing the sink seed.")
            clean_block = input.contiguous()
            block_start = sink + autoregressive_index * block
        block_end = block_start + int(clean_block.shape[2])

        if self.config.skip_refiner:
            refined = clean_block
        else:
            if cache.refiner_runner is None:
                raise RuntimeError("decoder cache is missing the refiner runner.")
            refined = cache.refiner_runner.refine_block(
                block_idx=int(autoregressive_index),
                clean_block=clean_block,
                block_start=block_start,
                block_end=block_end,
                sink_seed_frames=cache.sink_seed if autoregressive_index == 0 else None,
            )
        if autoregressive_index == 0:
            assert cache.sink_seed is not None
            decode_latent = torch.cat([cache.sink_seed, refined], dim=2)
        else:
            decode_latent = refined
        pixels = cache.vae_decoder.decode_chunk(decode_latent)
        if autoregressive_index == 0 and self.config.drop_first_pixel:
            pixels = pixels[:, :, 1:]
        return pixels[0].permute(1, 0, 2, 3).contiguous()
