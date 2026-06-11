# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM stage-1 transformer wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from flashdreams.infra.diffusion.transformer import (
    Transformer,
    TransformerAutoregressiveCache,
    TransformerConfig,
)
from flashdreams.infra.encoder.text.gemma import (
    GemmaPromptEmbeddings,
    GemmaTextEncoder,
    GemmaTextEncoderConfig,
)
from sana_wm.encoder import SanaWMCameraCondition
from sana_wm.upstream import import_sana_wm, parse_inference_config


@dataclass(kw_only=True)
class SanaWMStage1TransformerCache(TransformerAutoregressiveCache):
    """Per-rollout cache for SANA-WM stage-1 self-forcing sampling."""

    first_latent: Tensor
    text: GemmaPromptEmbeddings
    latent_h: int
    latent_w: int
    latent_channels: int
    kv_cache: list[list[list[Tensor | None]]]
    chunk_indices: list[int]
    solver: Any
    flow_shift: float
    cfg_scale: float
    num_frame_per_block: int
    num_cached_blocks: int
    sink_token: bool
    model_kwargs_base: dict[str, Any]

    current_ar_index: int = -1
    active_start_f: int | None = None
    active_end_f: int | None = None
    active_kv_cache: Any | None = None
    active_frame_index: Tensor | None = None
    active_local_chunk_index: list[int] = field(default_factory=list)

    def start(self, autoregressive_index: int) -> None:
        self.current_ar_index = int(autoregressive_index)
        self.active_start_f = None
        self.active_end_f = None
        self.active_kv_cache = None
        self.active_frame_index = None
        self.active_local_chunk_index = []

    def finalize(self, autoregressive_index: int) -> None:
        self.current_ar_index = int(autoregressive_index)
        self.active_start_f = None
        self.active_end_f = None
        self.active_kv_cache = None
        self.active_frame_index = None
        self.active_local_chunk_index = []


@dataclass(kw_only=True)
class SanaWMStage1TransformerConfig(TransformerConfig):
    """Config for the SANA-WM stage-1 DiT."""

    _target: type["SanaWMStage1Transformer"] = field(
        default_factory=lambda: SanaWMStage1Transformer
    )

    sana_repo: Path
    config_path: Path
    checkpoint_path: Path
    text_encoder: GemmaTextEncoderConfig
    dtype: torch.dtype = torch.bfloat16
    target_height: int = 704
    target_width: int = 1280
    flow_shift: float = 8.0
    cfg_scale: float = 1.0
    num_frame_per_block: int = 3
    sink_size: int = 1
    num_cached_blocks: int = 2
    sink_token: bool = True


class SanaWMStage1Transformer(Transformer[SanaWMStage1TransformerCache]):
    """Wrap the upstream SANA-WM DiT in FlashDreams' transformer cache contract."""

    config: SanaWMStage1TransformerConfig

    def __init__(self, config: SanaWMStage1TransformerConfig) -> None:
        super().__init__(config)
        self.config = config
        self._upstream = import_sana_wm(config.sana_repo)
        self._sana_config = parse_inference_config(
            sana_repo=config.sana_repo,
            config_path=config.config_path,
        )
        self._weight_dtype = self._upstream.get_weight_dtype(
            self._sana_config.model.mixed_precision
        )
        if self._weight_dtype != config.dtype:
            self._weight_dtype = config.dtype
        self.text_encoder = config.text_encoder.setup()
        self.model = self._build_model(config.checkpoint_path).eval()
        self.model.to(dtype=self._weight_dtype)
        self._latent_shape: tuple[int, ...] | None = None
        self._latent_channels: int | None = None
        self._latent_h: int | None = None
        self._latent_w: int | None = None

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return self._weight_dtype

    @property
    def latent_shape(self) -> tuple[int, ...]:
        assert self._latent_shape is not None, (
            "latent_shape requires initialize_autoregressive_cache first."
        )
        return self._latent_shape

    def to(self, *args: Any, **kwargs: Any) -> "SanaWMStage1Transformer":
        super().to(*args, **kwargs)
        self.text_encoder.to(*args, **kwargs)
        return self

    def _build_model(self, checkpoint_path: Path) -> torch.nn.Module:
        upstream = self._upstream
        latent_size = self._sana_config.model.image_size // self._sana_config.vae.vae_stride[-1]
        kwargs = upstream.model_video_camctrl_init_config(
            self._sana_config,
            latent_size=latent_size,
        )
        model = upstream.build_model(
            self._sana_config.model.model,
            use_fp32_attention=self._sana_config.model.get("fp32_attention", False),
            **kwargs,
        )
        state = upstream.find_model(str(Path(checkpoint_path).expanduser()))
        if "generator" in state:
            state = state["generator"]
        if "state_dict" not in state:
            state = {
                "state_dict": {
                    (k[len("model.") :] if k.startswith("model.") else k): v
                    for k, v in state.items()
                }
            }
        state["state_dict"].pop("pos_embed", None)
        model.load_state_dict(state["state_dict"], strict=False)
        return model

    def _chunk_bounds(self, autoregressive_index: int) -> tuple[int, int]:
        block = int(self.config.num_frame_per_block)
        sink = int(self.config.sink_size)
        if autoregressive_index == 0:
            return 0, sink + block
        start = sink + autoregressive_index * block
        return start, start + block

    def _local_chunk_index(self, chunk_len: int) -> list[int]:
        if chunk_len > int(self.config.num_frame_per_block):
            return [0, chunk_len]
        return [0]

    def _new_empty_kv_slot(
        self, cache: SanaWMStage1TransformerCache
    ) -> list[list[Tensor | None]]:
        return [[None] * 10 for _ in range(cache.solver.num_model_blocks)]

    def initialize_autoregressive_cache(
        self,
        *,
        text: list[str],
        first_latent: Tensor,
        negative_text: str = "",
        seed: int | None = None,
        **_unused: Any,
    ) -> SanaWMStage1TransformerCache:
        assert len(text) == 1, "SANA-WM integration currently supports batch size 1."
        first_latent = first_latent.to(device=self.device, dtype=self.dtype)
        if first_latent.ndim != 5 or first_latent.shape[2] != 1:
            raise ValueError(
                "first_latent must have shape [B,C,1,H,W], "
                f"got {tuple(first_latent.shape)}"
            )
        self._latent_channels = int(first_latent.shape[1])
        self._latent_h = int(first_latent.shape[3])
        self._latent_w = int(first_latent.shape[4])
        self._latent_shape = (
            int(first_latent.shape[0]),
            self._latent_channels,
            int(self.config.sink_size) + int(self.config.num_frame_per_block),
            self._latent_h,
            self._latent_w,
        )

        prompt_embeddings = self.text_encoder(text[0], negative_text).to(self.device)
        del seed

        sampler_mod = __import__(
            "diffusion.scheduler.self_forcing_flow_euler_sampler",
            fromlist=["SelfForcingFlowEulerCamCtrl"],
        )
        solver = sampler_mod.SelfForcingFlowEulerCamCtrl(
            self.model,
            condition=prompt_embeddings.cond,
            uncondition=prompt_embeddings.uncond,
            cfg_scale=float(self.config.cfg_scale),
            flow_shift=float(self.config.flow_shift),
            model_kwargs={},
            base_chunk_frames=int(self.config.num_frame_per_block),
            num_cached_blocks=int(self.config.num_cached_blocks),
            sink_token=bool(self.config.sink_token),
            use_softmax_attention=True,
        )
        return SanaWMStage1TransformerCache(
            first_latent=first_latent,
            text=prompt_embeddings,
            latent_h=int(first_latent.shape[3]),
            latent_w=int(first_latent.shape[4]),
            latent_channels=int(first_latent.shape[1]),
            kv_cache=[],
            chunk_indices=[0],
            solver=solver,
            flow_shift=float(self.config.flow_shift),
            cfg_scale=float(self.config.cfg_scale),
            num_frame_per_block=int(self.config.num_frame_per_block),
            num_cached_blocks=int(self.config.num_cached_blocks),
            sink_token=bool(self.config.sink_token),
            model_kwargs_base={
                "data_info": {
                    "img_hw": torch.tensor(
                        [[self.config.target_height, self.config.target_width]],
                        dtype=torch.float,
                        device=self.device,
                    ),
                    "condition_frame_info": {0: 0.0},
                },
            },
        )

    def predict_flow(
        self,
        noisy_latent: Tensor,
        timestep: Tensor,
        cache: SanaWMStage1TransformerCache,
        input: Any = None,
    ) -> Tensor:
        """Run one SANA-WM DiT flow prediction under FlashDreams' scheduler."""
        condition = self._require_camera_condition(input, cache.current_ar_index)
        self._prepare_step_cache(cache, condition)

        self._pin_conditioned_first_frame_(noisy_latent, cache=cache)
        latent_model_input = noisy_latent
        do_cfg = cache.cfg_scale > 1.0
        if do_cfg:
            latent_model_input = torch.cat([latent_model_input, latent_model_input])

        (
            prompt_embeds,
            mask,
            camera_conditions,
            chunk_plucker,
        ) = self._prepare_conditioning_tensors(condition, cache=cache, do_cfg=do_cfg)
        timestep_tensor_model = self._model_timesteps(
            timestep=timestep,
            cache=cache,
            condition=condition,
            batch_size=latent_model_input.shape[0],
        )

        noise_pred, _ = self.model(
            latent_model_input,
            timestep_tensor_model,
            prompt_embeds,
            start_f=condition.start_f,
            end_f=condition.end_f,
            frame_index=cache.active_frame_index,
            save_kv_cache=False,
            kv_cache=cache.active_kv_cache,
            mask=mask,
            data_info=dict(cache.model_kwargs_base["data_info"]),
            camera_conditions=camera_conditions,
            chunk_plucker=chunk_plucker,
            chunk_index=cache.active_local_chunk_index,
        )
        if hasattr(noise_pred, "sample"):
            noise_pred = noise_pred.sample
        if do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + cache.cfg_scale * (
                noise_pred_text - noise_pred_uncond
            )

        return -noise_pred.reshape(noisy_latent.shape).to(noisy_latent.dtype)

    def patchify_and_maybe_split_cp(self, x: Any) -> Any:
        if isinstance(x, SanaWMCameraCondition):
            self._set_latent_shape_from_condition(x)
        return x

    def unpatchify_and_maybe_gather_cp(self, x: Tensor) -> Tensor:
        return x

    def postprocess_clean_latent(
        self,
        clean_latent: Tensor,
        cache: SanaWMStage1TransformerCache,
        input: Any = None,
    ) -> Tensor:
        del input
        return self._with_conditioned_first_frame(clean_latent, cache=cache)

    @torch.no_grad()
    def finalize_kv_cache(
        self,
        noisy_latent: Tensor,
        timestep: Tensor,
        cache: SanaWMStage1TransformerCache,
        input: Any = None,
    ) -> None:
        """Advance the stage-1 KV cache after the scheduler emits a clean chunk."""
        del timestep
        condition = self._require_camera_condition(input, cache.current_ar_index)
        self._prepare_step_cache(cache, condition)
        latent_model_input = self._with_conditioned_first_frame(
            noisy_latent,
            cache=cache,
        )
        do_cfg = cache.cfg_scale > 1.0
        if do_cfg:
            latent_model_input = torch.cat([latent_model_input, latent_model_input])

        (
            prompt_embeds,
            mask,
            camera_conditions,
            chunk_plucker,
        ) = self._prepare_conditioning_tensors(condition, cache=cache, do_cfg=do_cfg)
        zero_timestep = torch.zeros(
            latent_model_input.shape[0],
            device=self.device,
            dtype=torch.float32,
        )
        _, updated_kv_cache = self.model(
            latent_model_input,
            zero_timestep,
            prompt_embeds,
            start_f=condition.start_f,
            end_f=condition.end_f,
            frame_index=cache.active_frame_index,
            save_kv_cache=True,
            kv_cache=cache.active_kv_cache,
            mask=mask,
            data_info=dict(cache.model_kwargs_base["data_info"]),
            camera_conditions=camera_conditions,
            chunk_plucker=chunk_plucker,
            chunk_index=cache.active_local_chunk_index,
        )
        cache.kv_cache[cache.current_ar_index] = updated_kv_cache

    def _set_latent_shape_from_condition(self, condition: SanaWMCameraCondition) -> None:
        if (
            self._latent_channels is None
            or self._latent_h is None
            or self._latent_w is None
        ):
            raise RuntimeError(
                "SANA-WM latent layout is unavailable; call "
                "initialize_autoregressive_cache first."
            )
        chunk_len = int(condition.end_f) - int(condition.start_f)
        if chunk_len <= 0:
            raise ValueError(
                f"SANA-WM camera condition has invalid frame bounds "
                f"[{condition.start_f},{condition.end_f})."
            )
        self._latent_shape = (
            1,
            self._latent_channels,
            chunk_len,
            self._latent_h,
            self._latent_w,
        )

    def _require_camera_condition(
        self,
        input: Any,
        autoregressive_index: int,
    ) -> SanaWMCameraCondition:
        if not isinstance(input, SanaWMCameraCondition):
            raise TypeError(
                "SANA-WM stage-1 transformer requires SanaWMCameraCondition "
                f"from the pipeline encoder, got {type(input).__name__}."
            )
        expected_start, expected_end = self._chunk_bounds(autoregressive_index)
        if input.start_f != expected_start or input.end_f != expected_end:
            raise ValueError(
                f"camera condition covers [{input.start_f},{input.end_f}) but "
                f"AR {autoregressive_index} expects "
                f"[{expected_start},{expected_end})."
            )
        self._set_latent_shape_from_condition(input)
        return input

    def _prepare_step_cache(
        self,
        cache: SanaWMStage1TransformerCache,
        condition: SanaWMCameraCondition,
    ) -> None:
        if (
            cache.active_start_f == condition.start_f
            and cache.active_end_f == condition.end_f
            and cache.active_kv_cache is not None
        ):
            return

        ar_idx = int(cache.current_ar_index)
        while len(cache.kv_cache) <= ar_idx:
            cache.kv_cache.append(self._new_empty_kv_slot(cache))
        if len(cache.chunk_indices) == ar_idx + 1:
            cache.chunk_indices.append(int(condition.end_f))
        cache.solver._chunk_indices = cache.chunk_indices

        chunk_kv_cache, _, sink_num, _ = cache.solver.accumulate_kv_cache(
            cache.kv_cache,
            ar_idx,
        )
        frame_index = None
        if sink_num > 0:
            frame_index = torch.arange(
                int(condition.start_f),
                int(condition.end_f),
                device=self.device,
                dtype=torch.long,
            )

        cache.active_start_f = int(condition.start_f)
        cache.active_end_f = int(condition.end_f)
        cache.active_kv_cache = chunk_kv_cache
        cache.active_frame_index = frame_index
        cache.active_local_chunk_index = self._local_chunk_index(
            int(condition.end_f) - int(condition.start_f)
        )

    def _with_conditioned_first_frame(
        self,
        latent: Tensor,
        *,
        cache: SanaWMStage1TransformerCache,
    ) -> Tensor:
        if cache.current_ar_index != 0:
            return latent
        conditioned = latent.clone()
        conditioned[:, :, :1] = cache.first_latent.to(
            device=latent.device,
            dtype=latent.dtype,
        )
        return conditioned

    def _pin_conditioned_first_frame_(
        self,
        latent: Tensor,
        *,
        cache: SanaWMStage1TransformerCache,
    ) -> None:
        if cache.current_ar_index != 0:
            return
        latent[:, :, :1] = cache.first_latent.to(
            device=latent.device,
            dtype=latent.dtype,
        )

    def _prepare_conditioning_tensors(
        self,
        condition: SanaWMCameraCondition,
        *,
        cache: SanaWMStage1TransformerCache,
        do_cfg: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        prompt_embeds = cache.text.cond
        mask = cache.text.cond_mask
        camera_conditions = condition.camera_conditions.to(
            device=self.device,
            dtype=self.dtype,
        )
        chunk_plucker = condition.chunk_plucker.to(
            device=self.device,
            dtype=self.dtype,
        )
        if do_cfg:
            prompt_embeds = torch.cat([cache.text.uncond, cache.text.cond], dim=0)
            mask = torch.cat([cache.text.uncond_mask, cache.text.cond_mask], dim=0)
            camera_conditions = torch.cat([camera_conditions, camera_conditions], dim=0)
            chunk_plucker = torch.cat([chunk_plucker, chunk_plucker], dim=0)
        return prompt_embeds, mask, camera_conditions, chunk_plucker

    def _model_timesteps(
        self,
        *,
        timestep: Tensor,
        cache: SanaWMStage1TransformerCache,
        condition: SanaWMCameraCondition,
        batch_size: int,
    ) -> Tensor:
        chunk_len = int(condition.end_f) - int(condition.start_f)
        t_dev = timestep.to(device=self.device, dtype=torch.float32).reshape(1)
        timestep_frames = t_dev.expand(1, chunk_len)
        if cache.current_ar_index == 0:
            condition_frame_mask = torch.zeros(
                1,
                chunk_len,
                device=self.device,
                dtype=torch.float32,
            )
            condition_frame_mask[:, 0] = 1.0
            timestep_frames = (1.0 - condition_frame_mask) * t_dev
        timestep_tensor_model = timestep_frames[:, None, :]
        if batch_size > 1:
            timestep_tensor_model = timestep_tensor_model.repeat(batch_size, 1, 1)
        return timestep_tensor_model
