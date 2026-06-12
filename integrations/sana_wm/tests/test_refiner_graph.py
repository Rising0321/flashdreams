# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for SANA-WM refiner CUDA-graph staging helpers."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from sana_wm.refiner_graph import (
    SanaRefinerChunkRunner,
    SanaRefinerGraphAdapter,
    SanaRefinerPredictorProxy,
    StableRefinerPrefixCache,
)

pytestmark = pytest.mark.ci_cpu


def _prefix(*, history_tokens: int | None, value: float = 1.0) -> dict[str, object]:
    prefix: dict[str, object] = {
        "mode": "rf_shifted_sink",
        "sink_k_pre": torch.full((1, 2, 4), value),
        "sink_v": torch.full((1, 2, 4), value + 1.0),
        "sink_pe": (
            torch.full((1, 2, 4), value + 2.0),
            torch.full((1, 2, 4), value + 3.0),
        ),
        "history_k": None,
        "history_v": None,
    }
    if history_tokens is not None:
        prefix["history_k"] = torch.full((1, history_tokens, 4), value + 4.0)
        prefix["history_v"] = torch.full((1, history_tokens, 4), value + 5.0)
    return prefix


def test_stable_refiner_prefix_cache_waits_for_full_history_window() -> None:
    cache = StableRefinerPrefixCache(
        history_layer_mask=(True, False),
        max_history_tokens=6,
    )

    assert cache.update([_prefix(history_tokens=3), _prefix(history_tokens=None)]) is None

    stable = cache.update([_prefix(history_tokens=6), _prefix(history_tokens=None)])

    assert stable is not None
    assert stable[0]["history_k"].shape == (1, 6, 4)
    assert stable[1]["history_k"] is None


def test_stable_refiner_prefix_cache_preserves_tensor_storage() -> None:
    cache = StableRefinerPrefixCache(
        history_layer_mask=(True,),
        max_history_tokens=6,
    )
    stable = cache.update([_prefix(history_tokens=6, value=1.0)])
    assert stable is not None
    history_ptr = stable[0]["history_k"].data_ptr()
    sink_pe_ptr = stable[0]["sink_pe"][0].data_ptr()

    updated = cache.update([_prefix(history_tokens=6, value=10.0)])

    assert updated is stable
    assert stable[0]["history_k"].data_ptr() == history_ptr
    assert stable[0]["sink_pe"][0].data_ptr() == sink_pe_ptr
    assert torch.equal(stable[0]["history_k"], torch.full((1, 6, 4), 14.0))


def test_refiner_graph_adapter_falls_back_to_original_on_cpu() -> None:
    calls: list[dict[str, Any]] = []

    class FakeRefiner:
        def _predict_x0_active_block(self, **kwargs: Any) -> torch.Tensor:
            calls.append(kwargs)
            return torch.ones_like(kwargs["active"])

    refiner = FakeRefiner()
    adapter = SanaRefinerGraphAdapter(
        refiner=refiner,
        block_size=3,
        max_history_frames=2,
        tokens_per_frame=3,
        history_layer_mask=(True,),
        warmup_iters=0,
    )
    adapter.install()
    active = torch.zeros(1, 1, 3, 2, 2)

    out = refiner._predict_x0_active_block(
        active=active,
        active_positions=[1, 2, 3],
        sigma_cur=0.9,
        prompt_embeds=torch.zeros(1),
        prompt_attention_mask=torch.zeros(1),
        fps=16.0,
        kv_prefix_per_layer=[_prefix(history_tokens=6)],
        active_video_rotary_emb=(torch.zeros(1), torch.zeros(1)),
        capture_post_kv=False,
        capture_layer_mask=None,
    )

    assert torch.equal(out, torch.ones_like(active))
    assert calls and calls[0]["active_positions"] == [1, 2, 3]


def test_refiner_graph_adapter_install_is_idempotent() -> None:
    calls: list[dict[str, Any]] = []

    class FakeRefiner:
        def _predict_x0_active_block(self, **kwargs: Any) -> torch.Tensor:
            calls.append(kwargs)
            return torch.ones_like(kwargs["active"])

    refiner = FakeRefiner()
    first = SanaRefinerGraphAdapter(
        refiner=refiner,
        block_size=3,
        max_history_frames=2,
        tokens_per_frame=3,
        history_layer_mask=(True,),
        warmup_iters=0,
    )
    first.install()
    second = SanaRefinerGraphAdapter(
        refiner=refiner,
        block_size=3,
        max_history_frames=2,
        tokens_per_frame=3,
        history_layer_mask=(True,),
        warmup_iters=0,
    )
    second.install()
    active = torch.zeros(1, 1, 3, 2, 2)

    out = refiner._predict_x0_active_block(
        active=active,
        active_positions=[1, 2, 3],
        sigma_cur=0.9,
        prompt_embeds=torch.zeros(1),
        prompt_attention_mask=torch.zeros(1),
        fps=16.0,
        kv_prefix_per_layer=[_prefix(history_tokens=6)],
        active_video_rotary_emb=(torch.zeros(1), torch.zeros(1)),
        capture_post_kv=False,
        capture_layer_mask=None,
    )

    assert torch.equal(out, torch.ones_like(active))
    assert len(calls) == 1
    assert second._original_predict is refiner._flashdreams_original_predict_x0_active_block


def test_refiner_graph_adapter_prepares_2d_attention_mask_before_capture() -> None:
    all_valid = torch.ones(1, 4)
    assert (
        SanaRefinerGraphAdapter._prepare_attention_mask_for_graph(
            all_valid,
            dtype=torch.bfloat16,
        )
        is None
    )

    partial = torch.tensor([[1, 0, 1, 0]])
    prepared = SanaRefinerGraphAdapter._prepare_attention_mask_for_graph(
        partial,
        dtype=torch.float32,
    )

    assert prepared is not None
    assert prepared.shape == (1, 1, 4)
    assert torch.equal(prepared, torch.tensor([[[0.0, -10000.0, 0.0, -10000.0]]]))

    already_prepared = torch.zeros(1, 1, 4)
    assert (
        SanaRefinerGraphAdapter._prepare_attention_mask_for_graph(
            already_prepared,
            dtype=torch.float32,
        )
        is already_prepared
    )


def test_refiner_predictor_proxy_does_not_patch_upstream_refiner() -> None:
    calls: list[str] = []

    class FakeRefiner:
        def __init__(self) -> None:
            self.value = 7

        def _predict_x0_active_block(self, **kwargs: Any) -> torch.Tensor:
            del kwargs
            calls.append("original")
            return torch.ones(1)

    class FakeAdapter:
        def predict(self, **kwargs: Any) -> torch.Tensor:
            del kwargs
            calls.append("graph")
            return torch.full((1,), 2.0)

    refiner = FakeRefiner()
    original_predict = refiner._predict_x0_active_block.__func__
    proxy = SanaRefinerPredictorProxy(refiner, graph_adapter=FakeAdapter())

    out = proxy._predict_x0_active_block(active=torch.zeros(1))

    assert torch.equal(out, torch.full((1,), 2.0))
    assert calls == ["graph"]
    assert refiner._predict_x0_active_block.__func__ is original_predict
    assert proxy.value == 7


def test_refiner_chunk_runner_wrapper_delegates_refine_block() -> None:
    class FakeRunner:
        tokens = 3

        def refine_block(self, **kwargs: Any) -> torch.Tensor:
            return kwargs["clean_block"] + 1

    runner = SanaRefinerChunkRunner(FakeRunner(), graph_adapter=object())
    clean = torch.zeros(1)

    assert torch.equal(runner.refine_block(clean_block=clean), torch.ones(1))
    assert runner.tokens == 3
    assert runner.graph_adapter is not None
