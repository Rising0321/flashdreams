# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph adapter for the SANA-WM LTX2 refiner predict path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from flashdreams.infra.cuda_graph import CUDAGraphWrapper

RefinerPrefix = dict[str, object]


def _copy_or_clone(current: Tensor | None, value: Tensor) -> Tensor:
    if (
        current is not None
        and current.shape == value.shape
        and current.dtype == value.dtype
        and current.device == value.device
    ):
        current.copy_(value)
        return current
    return value.detach().clone()


def _tensor_compatible(current: object, value: object) -> bool:
    return (
        isinstance(current, torch.Tensor)
        and isinstance(value, torch.Tensor)
        and current.shape == value.shape
        and current.dtype == value.dtype
        and current.device == value.device
    )


@dataclass(kw_only=True)
class StableRefinerPrefixCache:
    """Stable-storage prefix dictionaries for refiner graph replay."""

    history_layer_mask: tuple[bool, ...]
    """Per-layer mask for recent-history KV injection."""

    max_history_tokens: int
    """Expected full recent-history token count for enabled layers."""

    prefixes: list[RefinerPrefix] | None = None
    """Reused prefix objects passed into the graph-captured refiner forward."""

    def update(self, source_prefixes: list[RefinerPrefix] | None) -> list[RefinerPrefix] | None:
        """Copy dynamic upstream prefixes into stable dictionaries.

        Returns:
            Reused prefix dictionaries when all graph-required shapes are
            stable; ``None`` when the current block must stay on the eager path.
        """
        if source_prefixes is None or len(source_prefixes) != len(self.history_layer_mask):
            return None
        if not self._source_prefixes_are_steady(source_prefixes):
            return None

        if self.prefixes is None:
            self.prefixes = [self._new_prefix(prefix) for prefix in source_prefixes]
            return self.prefixes
        if len(self.prefixes) != len(source_prefixes):
            return None

        for target, source in zip(self.prefixes, source_prefixes, strict=True):
            if not self._copy_prefix(target, source):
                return None
        return self.prefixes

    def _source_prefixes_are_steady(self, source_prefixes: list[RefinerPrefix]) -> bool:
        for layer_idx, prefix in enumerate(source_prefixes):
            if prefix.get("mode") != "rf_shifted_sink":
                return False
            if prefix.get("sink_k_pre") is None or prefix.get("sink_v") is None:
                return False
            sink_pe = prefix.get("sink_pe")
            if (
                not isinstance(sink_pe, tuple)
                or len(sink_pe) != 2
                or not all(isinstance(v, torch.Tensor) for v in sink_pe)
            ):
                return False

            if prefix.get("prefix_k") is not None or prefix.get("prefix_v") is not None:
                if prefix.get("prefix_k") is None or prefix.get("prefix_v") is None:
                    return False
                continue

            history_k = prefix.get("history_k")
            history_v = prefix.get("history_v")
            if self.history_layer_mask[layer_idx]:
                if not isinstance(history_k, torch.Tensor) or not isinstance(history_v, torch.Tensor):
                    return False
                if int(history_k.shape[1]) != self.max_history_tokens:
                    return False
                if history_k.shape[:2] != history_v.shape[:2]:
                    return False
            elif history_k is not None or history_v is not None:
                return False
        return True

    def _new_prefix(self, source: RefinerPrefix) -> RefinerPrefix:
        target: RefinerPrefix = {"mode": "rf_shifted_sink"}
        ok = self._copy_prefix(target, source)
        if not ok:
            raise ValueError("Source prefix was not compatible after steady-state check.")
        return target

    def _copy_prefix(self, target: RefinerPrefix, source: RefinerPrefix) -> bool:
        for key in ("sink_k_pre", "sink_v", "history_k", "history_v", "prefix_k", "prefix_v"):
            value = source.get(key)
            if value is None:
                target[key] = None
                continue
            if not isinstance(value, torch.Tensor):
                return False
            current = target.get(key)
            if current is not None and not _tensor_compatible(current, value):
                return False
            target[key] = _copy_or_clone(current if isinstance(current, torch.Tensor) else None, value)

        sink_pe = source.get("sink_pe")
        if not isinstance(sink_pe, tuple) or len(sink_pe) != 2:
            return False
        old_sink_pe = target.get("sink_pe")
        old_0 = old_1 = None
        if isinstance(old_sink_pe, tuple) and len(old_sink_pe) == 2:
            old_0 = old_sink_pe[0] if isinstance(old_sink_pe[0], torch.Tensor) else None
            old_1 = old_sink_pe[1] if isinstance(old_sink_pe[1], torch.Tensor) else None
        if not isinstance(sink_pe[0], torch.Tensor) or not isinstance(sink_pe[1], torch.Tensor):
            return False
        if old_0 is not None and not _tensor_compatible(old_0, sink_pe[0]):
            return False
        if old_1 is not None and not _tensor_compatible(old_1, sink_pe[1]):
            return False
        target["sink_pe"] = (
            _copy_or_clone(old_0, sink_pe[0]),
            _copy_or_clone(old_1, sink_pe[1]),
        )
        return True


class SanaRefinerGraphAdapter:
    """Steady-state graph replay for a ``DiffusersLTX2Refiner`` predict path."""

    def __init__(
        self,
        *,
        refiner: Any,
        block_size: int,
        max_history_frames: int,
        tokens_per_frame: int,
        history_layer_mask: tuple[bool, ...],
        warmup_iters: int,
    ) -> None:
        self.refiner = refiner
        self.block_size = int(block_size)
        self.max_history_tokens = max(0, int(max_history_frames)) * int(tokens_per_frame)
        self.prefix_cache = StableRefinerPrefixCache(
            history_layer_mask=history_layer_mask,
            max_history_tokens=self.max_history_tokens,
        )
        self.warmup_iters = int(warmup_iters)
        original_predict = getattr(
            refiner,
            "_flashdreams_original_predict_x0_active_block",
            None,
        )
        if original_predict is None:
            original_predict = refiner._predict_x0_active_block
            refiner._flashdreams_original_predict_x0_active_block = original_predict
        self._original_predict: Callable[..., Any] = original_predict
        self._wrappers: dict[float, CUDAGraphWrapper] = {}
        self._active_positions = list(range(self.block_size))
        self.enabled = True

    def install(self) -> None:
        """Install the patched predict method on the refiner instance.

        Kept for older tests/tools. New decoder code uses
        :class:`SanaRefinerPredictorProxy` so the upstream refiner object is not
        mutated.
        """

        def _patched_predict_x0_active_block(**kwargs: Any) -> Any:
            return self.predict(**kwargs)

        self.refiner._predict_x0_active_block = _patched_predict_x0_active_block

    def predict(
        self,
        *,
        active: Tensor,
        active_positions: list[int],
        sigma_cur: float,
        prompt_embeds: Tensor,
        prompt_attention_mask: Tensor,
        fps: float,
        kv_prefix_per_layer: list[RefinerPrefix] | None,
        active_video_rotary_emb: tuple[Tensor, Tensor] | None = None,
        capture_post_kv: bool = False,
        capture_layer_mask: list[bool] | None = None,
    ) -> Any:
        """Run the refiner predict path through graph replay when stable."""
        if not self._can_use_graph(
            active=active,
            active_video_rotary_emb=active_video_rotary_emb,
            capture_post_kv=capture_post_kv,
        ):
            return self._call_original(
                active=active,
                active_positions=active_positions,
                sigma_cur=sigma_cur,
                prompt_embeds=prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                fps=fps,
                kv_prefix_per_layer=kv_prefix_per_layer,
                active_video_rotary_emb=active_video_rotary_emb,
                capture_post_kv=capture_post_kv,
                capture_layer_mask=capture_layer_mask,
            )

        stable_prefixes = self.prefix_cache.update(kv_prefix_per_layer)
        if stable_prefixes is None:
            return self._call_original(
                active=active,
                active_positions=active_positions,
                sigma_cur=sigma_cur,
                prompt_embeds=prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                fps=fps,
                kv_prefix_per_layer=kv_prefix_per_layer,
                active_video_rotary_emb=active_video_rotary_emb,
                capture_post_kv=capture_post_kv,
                capture_layer_mask=capture_layer_mask,
            )

        assert active_video_rotary_emb is not None
        graph_attention_mask = self._prepare_attention_mask_for_graph(
            prompt_attention_mask,
            dtype=active.dtype,
        )
        wrapper = self._wrapper_for(float(sigma_cur), fps=float(fps))
        return wrapper(
            active,
            prompt_embeds,
            graph_attention_mask,
            active_video_rotary_emb[0],
            active_video_rotary_emb[1],
            kv_prefix_per_layer=stable_prefixes,
        )

    def _can_use_graph(
        self,
        *,
        active: Tensor,
        active_video_rotary_emb: tuple[Tensor, Tensor] | None,
        capture_post_kv: bool,
    ) -> bool:
        if not self.enabled or active.device.type != "cuda" or capture_post_kv:
            return False
        if int(active.shape[2]) != self.block_size:
            return False
        return (
            active_video_rotary_emb is not None
            and len(active_video_rotary_emb) == 2
            and isinstance(active_video_rotary_emb[0], torch.Tensor)
            and isinstance(active_video_rotary_emb[1], torch.Tensor)
        )

    @staticmethod
    def _prepare_attention_mask_for_graph(
        mask: Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> Tensor | None:
        """Hoist upstream mask preparation out of CUDA graph capture."""
        if mask is None:
            return None
        if mask.ndim != 2:
            return mask
        if bool(torch.all(mask)):
            return None
        return ((1 - mask.to(dtype)) * -10000.0).unsqueeze(1)

    def _wrapper_for(self, sigma_cur: float, *, fps: float) -> CUDAGraphWrapper:
        wrapper = self._wrappers.get(float(sigma_cur))
        if wrapper is not None:
            return wrapper

        def _predict(
            active: Tensor,
            prompt_embeds: Tensor,
            prompt_attention_mask: Tensor | None,
            active_rope_0: Tensor,
            active_rope_1: Tensor,
            *,
            kv_prefix_per_layer: list[RefinerPrefix],
        ) -> Tensor:
            return self._original_predict(
                active=active,
                active_positions=self._active_positions,
                sigma_cur=sigma_cur,
                prompt_embeds=prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                fps=fps,
                kv_prefix_per_layer=kv_prefix_per_layer,
                active_video_rotary_emb=(active_rope_0, active_rope_1),
                capture_post_kv=False,
                capture_layer_mask=None,
            )

        wrapper = CUDAGraphWrapper(_predict, warmup_iters=self.warmup_iters)
        self._wrappers[float(sigma_cur)] = wrapper
        return wrapper

    def _call_original(self, **kwargs: Any) -> Any:
        return self._original_predict(**kwargs)


class SanaRefinerPredictorProxy:
    """Delegate refiner attributes while routing active-block prediction.

    Upstream ``RefinerChunkRunner`` calls ``_predict_x0_active_block`` on its
    ``refiner`` object. Passing this proxy lets FlashDreams own that predict
    dispatch without monkey-patching the upstream refiner instance.
    """

    def __init__(
        self,
        refiner: Any,
        graph_adapter: SanaRefinerGraphAdapter | None = None,
    ) -> None:
        self._refiner = refiner
        self.graph_adapter = graph_adapter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._refiner, name)

    def _predict_x0_active_block(self, **kwargs: Any) -> Any:
        if self.graph_adapter is None:
            return self._refiner._predict_x0_active_block(**kwargs)
        return self.graph_adapter.predict(**kwargs)


class SanaRefinerChunkRunner:
    """FlashDreams-owned wrapper for the upstream refiner chunk runner."""

    def __init__(
        self,
        upstream_runner: Any,
        *,
        graph_adapter: SanaRefinerGraphAdapter | None = None,
    ) -> None:
        self.upstream_runner = upstream_runner
        self.graph_adapter = graph_adapter

    def __getattr__(self, name: str) -> Any:
        return getattr(self.upstream_runner, name)

    def refine_block(self, **kwargs: Any) -> Tensor:
        return self.upstream_runner.refine_block(**kwargs)
