# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM stage-1 transformer wrapper."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from flashdreams.infra.compile import CompileMode, compile_module
from flashdreams.infra.diffusion.transformer import (
    Transformer,
    TransformerAutoregressiveCache,
    TransformerConfig,
)
from flashdreams.infra.encoder import Encoder, EncoderConfig
from flashdreams.infra.encoder.text.gemma import (
    GemmaPromptEmbeddings,
)
from flashdreams.infra.cuda_graph import CUDAGraphWrapper
from sana_wm.encoder import SanaWMCameraCondition
from sana_wm.kv_cache import SanaKVCache, SanaKVCacheManager, SanaKVChunk
from sana_wm.stage1_graph import (
    install_stage1_graph_hooks,
)
from sana_wm.stage1_network import SanaWMStage1DiTNetwork
from sana_wm.upstream import import_sana_wm, parse_inference_config


@dataclass(kw_only=True)
class SanaWMStage1TransformerCache(TransformerAutoregressiveCache):
    """Per-rollout cache for SANA-WM stage-1 self-forcing sampling."""

    first_latent: Tensor
    text: GemmaPromptEmbeddings
    latent_h: int
    latent_w: int
    latent_channels: int
    kv_cache: SanaKVCache
    kv_cache_manager: SanaKVCacheManager
    chunk_indices: list[int]
    flow_shift: float
    cfg_scale: float
    num_frame_per_block: int
    num_cached_blocks: int
    sink_token: bool
    model_kwargs_base: dict[str, Any]

    current_ar_index: int = -1
    active_start_f: int | None = None
    active_end_f: int | None = None
    active_kv_cache: SanaKVChunk | None = None
    active_finalize_kv_cache: SanaKVChunk | None = None
    active_frame_index: Tensor | None = None
    active_local_chunk_index: list[int] = field(default_factory=list)
    pending_condition: SanaWMCameraCondition | None = None
    prepare_step_cache: Callable[
        ["SanaWMStage1TransformerCache", SanaWMCameraCondition], None
    ] | None = None

    def start(self, autoregressive_index: int) -> None:
        self.current_ar_index = int(autoregressive_index)
        self.active_start_f = None
        self.active_end_f = None
        self.active_kv_cache = None
        self.active_finalize_kv_cache = None
        self.active_frame_index = None
        self.active_local_chunk_index = []
        if self.pending_condition is None:
            raise RuntimeError(
                "SANA-WM cache.start() requires a staged camera condition. "
                "DiffusionModel.generate() stages it through "
                "patchify_and_maybe_split_cp()."
            )
        if self.prepare_step_cache is None:
            raise RuntimeError("SANA-WM cache is missing its prepare_step_cache hook.")
        self.prepare_step_cache(self, self.pending_condition)

    def finalize(self, autoregressive_index: int) -> None:
        self.current_ar_index = int(autoregressive_index)
        self.active_start_f = None
        self.active_end_f = None
        self.active_kv_cache = None
        self.active_finalize_kv_cache = None
        self.active_frame_index = None
        self.active_local_chunk_index = []
        self.pending_condition = None

    def bind_condition(self, condition: SanaWMCameraCondition) -> None:
        """Stage the per-AR condition consumed by ``start()``."""
        self.pending_condition = condition


@dataclass(kw_only=True)
class SanaWMStage1TransformerConfig(TransformerConfig):
    """Config for the SANA-WM stage-1 DiT."""

    _target: type["SanaWMStage1Transformer"] = field(
        default_factory=lambda: SanaWMStage1Transformer
    )

    sana_repo: Path
    config_path: Path
    checkpoint_path: Path
    context_encoder: EncoderConfig
    dtype: torch.dtype = torch.bfloat16
    target_height: int = 704
    target_width: int = 1280
    flow_shift: float = 8.0
    cfg_scale: float = 1.0
    num_frame_per_block: int = 3
    sink_size: int = 1
    num_cached_blocks: int = 2
    sink_token: bool = True
    compile_network: bool = True
    """Compile the FlashDreams Stage-1 network boundary on init."""

    compile_network_mode: CompileMode = "default"
    """Compile mode for the Stage-1 DiT network."""

    use_cuda_graph: bool = True
    """Wrap the steady-state denoise-only Stage-1 forward in CUDA Graph."""

    cuda_graph_warmup_iters: int = 2
    """Eager calls before CUDA-graph capture; see ``CUDAGraphWrapper``."""

    @property
    def requires_negative_context_embeddings(self) -> bool:
        """``True`` when classifier-free guidance is enabled."""
        return self.cfg_scale > 1.0


class SanaWMStage1Transformer(Transformer[SanaWMStage1TransformerCache]):
    """Wrap the upstream SANA-WM DiT in FlashDreams' transformer cache contract."""

    config: SanaWMStage1TransformerConfig
    context_encoder: Encoder | None
    network: SanaWMStage1DiTNetwork

    def __init__(self, config: SanaWMStage1TransformerConfig) -> None:
        super().__init__(config)
        self.config = config
        self._upstream = import_sana_wm(config.sana_repo)
        from diffusion.model.nets.sana_camctrl_blocks import (  # noqa: PLC0415
            _process_camera_conditions_ucpe,
        )

        self._process_camera_conditions_ucpe = _process_camera_conditions_ucpe
        install_stage1_graph_hooks()
        self._sana_config = parse_inference_config(
            sana_repo=config.sana_repo,
            config_path=config.config_path,
        )
        self._weight_dtype = self._upstream.get_weight_dtype(
            self._sana_config.model.mixed_precision
        )
        if self._weight_dtype != config.dtype:
            self._weight_dtype = config.dtype
        self.context_encoder = None
        raw_model = self._build_model(config.checkpoint_path).eval()
        raw_model.to(dtype=self._weight_dtype)
        self._num_model_blocks = self._count_model_blocks(raw_model)
        self.network = SanaWMStage1DiTNetwork(raw_model).eval()
        if config.compile_network:
            self.network = compile_module(
                self.network,
                mode=config.compile_network_mode,
            )
        self.context_encoder = self._setup_context_encoder()
        self._use_cuda_graph = bool(config.use_cuda_graph)
        self._cuda_graph_capture_ar_idx = self._compute_cuda_graph_capture_ar_idx()
        self._model_call: CUDAGraphWrapper | None = None
        self._active_cache: SanaWMStage1TransformerCache | None = None
        self._latent_shape: tuple[int, ...] | None = None
        self._latent_channels: int | None = None
        self._latent_h: int | None = None
        self._latent_w: int | None = None

    @property
    def model(self) -> torch.nn.Module:
        raw = getattr(self.network, "model", None)
        if raw is not None:
            return raw
        original = getattr(self.network, "_orig_mod", None)
        raw = getattr(original, "model", None)
        if raw is not None:
            return raw
        raise RuntimeError("SANA-WM Stage-1 network does not expose the raw model.")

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
        if self.context_encoder is not None:
            self.context_encoder.to(*args, **kwargs)
        return self

    def _setup_context_encoder(self) -> Encoder:
        encoder = self.config.context_encoder.setup()
        if isinstance(encoder, torch.nn.Module):
            encoder = encoder.to(device=self.device)
        return encoder

    def ensure_context_encoder_loaded(self) -> None:
        """Reload the one-shot Gemma encoder after it was released."""
        if self.context_encoder is not None:
            return
        self.context_encoder = self._setup_context_encoder()

    def release_oneshot_encoders(self) -> None:
        """Free the stage-1 Gemma encoder after embeddings are cached."""
        self.context_encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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

    @staticmethod
    def _count_model_blocks(model: torch.nn.Module) -> int:
        if hasattr(model, "blocks"):
            blocks = model.blocks
        elif hasattr(model, "transformer_blocks"):
            blocks = model.transformer_blocks
        elif hasattr(model, "layers"):
            blocks = model.layers
        else:
            raise ValueError("SANA-WM model does not expose transformer blocks.")
        return len(blocks)

    def _compute_cuda_graph_capture_ar_idx(self) -> int:
        if int(self.config.num_cached_blocks) <= 0:
            return 1
        if bool(self.config.sink_token):
            return int(self.config.num_cached_blocks)
        return int(self.config.num_cached_blocks) + 1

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

        self.ensure_context_encoder_loaded()
        assert self.context_encoder is not None
        prompt_embeddings = self.context_encoder(text[0], negative_text)
        if not isinstance(prompt_embeddings, GemmaPromptEmbeddings):
            raise TypeError(
                "SANA-WM context_encoder must return GemmaPromptEmbeddings, "
                f"got {type(prompt_embeddings).__name__}."
            )
        prompt_embeddings = prompt_embeddings.to(self.device)
        del seed
        self._reset_model_call_for_rollout()
        kv_cache_manager = SanaKVCacheManager(
            num_model_blocks=self._num_model_blocks,
            num_cached_blocks=int(self.config.num_cached_blocks),
            sink_token=bool(self.config.sink_token),
        )
        cache = SanaWMStage1TransformerCache(
            first_latent=first_latent,
            text=prompt_embeddings,
            latent_h=int(first_latent.shape[3]),
            latent_w=int(first_latent.shape[4]),
            latent_channels=int(first_latent.shape[1]),
            kv_cache=kv_cache_manager.initialize(),
            kv_cache_manager=kv_cache_manager,
            chunk_indices=[0],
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
        cache.prepare_step_cache = self._prepare_step_cache
        self._active_cache = cache
        return cache

    def _reset_model_call_for_rollout(self) -> None:
        """Build a graph wrapper scoped to the current rollout cache."""
        if not self._use_cuda_graph:
            self._model_call = None
            return
        self._model_call = CUDAGraphWrapper(
            self._predict_model,
            warmup_iters=int(self.config.cuda_graph_warmup_iters),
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
        self._require_step_cache(cache, condition)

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
            cam_absmap,
            cam_raymats,
        ) = self._prepare_conditioning_tensors(
            condition,
            cache=cache,
            do_cfg=do_cfg,
            latent_model_input=latent_model_input,
        )
        timestep_tensor_model = self._model_timesteps(
            timestep=timestep,
            cache=cache,
            condition=condition,
            batch_size=latent_model_input.shape[0],
        )

        model_call = self._select_model_call(cache)
        model_start_f, model_end_f = self._denoise_frame_bounds(cache, condition)
        noise_pred = model_call(
            latent_model_input,
            timestep_tensor_model,
            prompt_embeds,
            start_f=model_start_f,
            end_f=model_end_f,
            frame_index=cache.active_frame_index,
            kv_cache=cache.active_kv_cache,
            mask=mask,
            data_info=dict(cache.model_kwargs_base["data_info"]),
            camera_conditions=camera_conditions,
            cam_absmap=cam_absmap,
            cam_raymats=cam_raymats,
            chunk_plucker=chunk_plucker,
            chunk_index=cache.active_local_chunk_index,
        )
        if do_cfg:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + cache.cfg_scale * (
                noise_pred_text - noise_pred_uncond
            )

        return -noise_pred.reshape(noisy_latent.shape).to(noisy_latent.dtype)

    def patchify_and_maybe_split_cp(self, x: Any) -> Any:
        if isinstance(x, SanaWMCameraCondition):
            self._set_latent_shape_from_condition(x)
            if self._active_cache is not None:
                self._active_cache.bind_condition(x)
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
        self._require_step_cache(cache, condition)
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
            cam_absmap,
            cam_raymats,
        ) = self._prepare_conditioning_tensors(
            condition,
            cache=cache,
            do_cfg=do_cfg,
            latent_model_input=latent_model_input,
        )
        zero_timestep = torch.zeros(
            latent_model_input.shape[0],
            device=self.device,
            dtype=torch.float32,
        )
        _, updated_kv_cache = self.network(
            latent_model_input,
            zero_timestep,
            prompt_embeds,
            start_f=condition.start_f,
            end_f=condition.end_f,
            frame_index=cache.active_frame_index,
            save_kv_cache=True,
            kv_cache=cache.active_finalize_kv_cache,
            mask=mask,
            data_info=dict(cache.model_kwargs_base["data_info"]),
            camera_conditions=camera_conditions,
            cam_absmap=cam_absmap,
            cam_raymats=cam_raymats,
            chunk_plucker=chunk_plucker,
            chunk_index=cache.active_local_chunk_index,
        )
        cache.kv_cache.copy_chunk_from(cache.current_ar_index, updated_kv_cache)

    def _select_model_call(self, cache: SanaWMStage1TransformerCache) -> Any:
        if self._model_call is None:
            return self._predict_model
        if cache.current_ar_index < self._cuda_graph_capture_ar_idx:
            return self._model_call.drain
        return self._model_call

    def _denoise_frame_bounds(
        self,
        cache: SanaWMStage1TransformerCache,
        condition: SanaWMCameraCondition,
    ) -> tuple[int, int | None]:
        """Frame bounds passed to denoise-only Stage-1 forwards.

        Once the CUDA-graph steady-state path has an explicit tensor
        ``frame_index``, RoPE positions are tensor-staged. Keeping the
        absolute Python ``end_f`` in that captured callable would freeze the
        growing cross-attention pad length at capture time.
        """
        if (
            getattr(self, "_use_cuda_graph", False)
            and cache.current_ar_index >= getattr(self, "_cuda_graph_capture_ar_idx", 0)
            and cache.active_frame_index is not None
        ):
            return int(condition.start_f), None
        return int(condition.start_f), int(condition.end_f)

    def _predict_model(
        self,
        latent_model_input: Tensor,
        timestep_tensor_model: Tensor,
        prompt_embeds: Tensor,
        *,
        start_f: int,
        end_f: int | None,
        frame_index: Tensor | None,
        kv_cache: SanaKVChunk,
        mask: Tensor,
        data_info: dict[str, Any],
        camera_conditions: Tensor,
        cam_absmap: Tensor,
        cam_raymats: Tensor,
        chunk_plucker: Tensor,
        chunk_index: list[int],
    ) -> Tensor:
        return self.network(
            latent_model_input,
            timestep_tensor_model,
            prompt_embeds,
            start_f=start_f,
            end_f=end_f,
            frame_index=frame_index,
            save_kv_cache=False,
            kv_cache=kv_cache,
            mask=mask,
            data_info=data_info,
            camera_conditions=camera_conditions,
            cam_absmap=cam_absmap,
            cam_raymats=cam_raymats,
            chunk_plucker=chunk_plucker,
            chunk_index=chunk_index,
        )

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
        cache.kv_cache.ensure_chunk(ar_idx)
        if len(cache.chunk_indices) == ar_idx + 1:
            cache.chunk_indices.append(int(condition.end_f))

        kv_window = cache.kv_cache_manager.accumulate(
            cache.kv_cache,
            chunk_idx=ar_idx,
            chunk_indices=cache.chunk_indices,
        )
        frame_index = None
        denoise_kv_cache = kv_window.chunk_cache
        finalize_kv_cache = kv_window.chunk_cache
        if kv_window.sink_num > 0 or (
            getattr(self, "_use_cuda_graph", False)
            and ar_idx >= getattr(self, "_cuda_graph_capture_ar_idx", 0)
        ):
            frame_index = torch.arange(
                int(condition.start_f),
                int(condition.end_f),
                device=self.device,
                dtype=torch.long,
            )
        if (
            getattr(self, "_use_cuda_graph", False)
            and ar_idx >= getattr(self, "_cuda_graph_capture_ar_idx", 0)
        ):
            denoise_kv_cache = cache.kv_cache.copy_graph_chunk_from(
                kv_window.chunk_cache
            )

        cache.active_start_f = int(condition.start_f)
        cache.active_end_f = int(condition.end_f)
        cache.active_kv_cache = denoise_kv_cache
        cache.active_finalize_kv_cache = finalize_kv_cache
        cache.active_frame_index = frame_index
        cache.active_local_chunk_index = self._local_chunk_index(
            int(condition.end_f) - int(condition.start_f)
        )

    def _require_step_cache(
        self,
        cache: SanaWMStage1TransformerCache,
        condition: SanaWMCameraCondition,
    ) -> None:
        if (
            cache.active_start_f == int(condition.start_f)
            and cache.active_end_f == int(condition.end_f)
            and cache.active_kv_cache is not None
            and cache.active_finalize_kv_cache is not None
        ):
            return
        raise RuntimeError(
            "SANA-WM KV/window state was not prepared before predict_flow. "
            "DiffusionModel.generate() should stage the camera condition via "
            "patchify_and_maybe_split_cp() and then call cache.start()."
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
        latent_model_input: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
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
        cam_absmap, cam_raymats = self._prepare_camera_pos_embeds(
            camera_conditions,
            latent_model_input=latent_model_input,
        )
        return prompt_embeds, mask, camera_conditions, chunk_plucker, cam_absmap, cam_raymats

    def _prepare_camera_pos_embeds(
        self,
        camera_conditions: Tensor,
        *,
        latent_model_input: Tensor,
    ) -> tuple[Tensor, Tensor]:
        patch_size = tuple(int(v) for v in self.model.patch_size)
        f = int(latent_model_input.shape[-3]) // patch_size[0]
        h = int(latent_model_input.shape[-2]) // patch_size[1]
        w = int(latent_model_input.shape[-1]) // patch_size[2]
        cam_for_ucpe = camera_conditions

        if getattr(self.model, "pack_latents", False):
            h = h // 2
            w = w // 2

        x_embedder = getattr(self.model, "x_embedder", None)
        if (
            x_embedder is not None
            and getattr(x_embedder, "patch_size", None)
            != getattr(x_embedder, "kernel_size", None)
            and getattr(x_embedder, "kernel_size", None) == (1, 2, 2)
        ):
            cam_for_ucpe = F.pad(cam_for_ucpe, (0, 1, 0, 1, 0, 0))

        raymats, absmap = self._process_camera_conditions_ucpe(
            cam_for_ucpe,
            int(latent_model_input.shape[0]),
            (f, h, w),
            patch_size,
        )
        return absmap.permute(0, 4, 1, 2, 3).to(self.dtype), raymats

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
