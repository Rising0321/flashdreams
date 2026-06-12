# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for SANA-WM's native 10-slot KV cache manager."""

from __future__ import annotations

import pytest
import torch

from sana_wm.kv_cache import (
    NUM_CACHE_SLOTS,
    SLOT_SHORTCONV,
    SLOT_TYPE_FLAG,
    SanaKVCache,
    SanaKVCacheManager,
)

pytestmark = pytest.mark.ci_cpu


def _softmax_block(value: float) -> list[torch.Tensor | None]:
    block: list[torch.Tensor | None] = [None] * NUM_CACHE_SLOTS
    for slot in (0, 1, 2, 3):
        block[slot] = torch.full((1, 1, 1, 1), value + slot)
    block[SLOT_SHORTCONV] = torch.tensor([100.0 + value])
    block[SLOT_TYPE_FLAG] = torch.tensor(0.0)
    block[-1] = torch.tensor([200.0 + value])
    return block


def _state_block(value: float) -> list[torch.Tensor | None]:
    block: list[torch.Tensor | None] = [None] * NUM_CACHE_SLOTS
    for slot in (0, 1, 2):
        block[slot] = torch.tensor([value + slot])
    block[SLOT_SHORTCONV] = torch.tensor([100.0 + value])
    block[SLOT_TYPE_FLAG] = torch.tensor(1.0)
    block[-1] = torch.tensor([200.0 + value])
    return block


def test_softmax_cache_concat_preserves_sink_and_recent_window() -> None:
    manager = SanaKVCacheManager(
        num_model_blocks=1,
        num_cached_blocks=2,
        sink_token=True,
    )
    cache = SanaKVCache.empty(num_model_blocks=1)
    cache[0][0] = _softmax_block(10.0)
    cache[1][0] = _softmax_block(20.0)
    cache[2][0] = _softmax_block(30.0)

    window = manager.accumulate(
        cache,
        chunk_idx=3,
        chunk_indices=[0, 4, 7, 10],
    )
    block = window.chunk_cache[0]

    assert window.sink_num == 4
    assert window.num_cached_frames == 7
    assert torch.equal(
        block[0],
        torch.tensor([[[[10.0], [30.0]]]]),
    )
    assert torch.equal(block[SLOT_SHORTCONV], torch.tensor([130.0]))
    assert torch.equal(block[-1], torch.tensor([230.0]))
    assert cache.chunks[1][0] == [None] * NUM_CACHE_SLOTS


def test_state_cache_reuses_last_state_without_concat() -> None:
    manager = SanaKVCacheManager(
        num_model_blocks=1,
        num_cached_blocks=2,
        sink_token=False,
    )
    cache = SanaKVCache.empty(num_model_blocks=1)
    cache[0][0] = _state_block(10.0)
    cache[1][0] = _state_block(20.0)

    window = manager.accumulate(
        cache,
        chunk_idx=2,
        chunk_indices=[0, 4, 7],
    )
    block = window.chunk_cache[0]

    assert window.sink_num == 0
    assert torch.equal(block[0], torch.tensor([20.0]))
    assert torch.equal(block[1], torch.tensor([21.0]))
    assert torch.equal(block[2], torch.tensor([22.0]))
    assert block[3] is None
    assert torch.equal(block[SLOT_SHORTCONV], torch.tensor([120.0]))
    assert torch.equal(block[-1], torch.tensor([220.0]))


def test_active_window_reuses_storage_when_window_shape_is_stable() -> None:
    manager = SanaKVCacheManager(
        num_model_blocks=1,
        num_cached_blocks=2,
        sink_token=True,
    )
    cache = SanaKVCache.empty(num_model_blocks=1)
    cache.copy_chunk_from(0, [_softmax_block(10.0)])
    cache.copy_chunk_from(1, [_softmax_block(20.0)])
    cache.copy_chunk_from(2, [_softmax_block(30.0)])

    window2 = manager.accumulate(
        cache,
        chunk_idx=2,
        chunk_indices=[0, 4, 7],
    )
    active_chunk_id = id(window2.chunk_cache)
    ptr_before = window2.chunk_cache[0][0].data_ptr()

    window3 = manager.accumulate(
        cache,
        chunk_idx=3,
        chunk_indices=[0, 4, 7, 10],
    )

    assert id(window3.chunk_cache) == active_chunk_id
    assert window3.chunk_cache[0][0].data_ptr() == ptr_before
    assert torch.equal(
        window3.chunk_cache[0][0],
        torch.tensor([[[[10.0], [30.0]]]]),
    )


def test_graph_window_is_isolated_from_finalize_scratch_storage() -> None:
    manager = SanaKVCacheManager(
        num_model_blocks=1,
        num_cached_blocks=2,
        sink_token=True,
    )
    cache = SanaKVCache.empty(num_model_blocks=1)
    cache.copy_chunk_from(0, [_softmax_block(10.0)])
    cache.copy_chunk_from(1, [_softmax_block(20.0)])
    cache.copy_chunk_from(2, [_softmax_block(30.0)])

    window2 = manager.accumulate(
        cache,
        chunk_idx=2,
        chunk_indices=[0, 4, 7],
    )
    graph_chunk = cache.copy_graph_chunk_from(window2.chunk_cache)
    graph_ptr = graph_chunk[0][0].data_ptr()
    graph_value = graph_chunk[0][0].clone()

    cache.copy_chunk(dst=cache.active_chunk, src=[_softmax_block(99.0)])

    assert graph_chunk[0][0].data_ptr() == graph_ptr
    assert torch.equal(graph_chunk[0][0], graph_value)

    window3 = manager.accumulate(
        cache,
        chunk_idx=3,
        chunk_indices=[0, 4, 7, 10],
    )
    graph_chunk = cache.copy_graph_chunk_from(window3.chunk_cache)

    assert graph_chunk[0][0].data_ptr() == graph_ptr
    assert torch.equal(
        graph_chunk[0][0],
        torch.tensor([[[[10.0], [30.0]]]]),
    )


def test_chunk_storage_copy_preserves_pointer_for_same_shape() -> None:
    cache = SanaKVCache.empty(num_model_blocks=1)
    cache.copy_chunk_from(0, [_softmax_block(10.0)])
    ptr_before = cache[0][0][0].data_ptr()

    cache.copy_chunk_from(0, [_softmax_block(20.0)])

    assert cache[0][0][0].data_ptr() == ptr_before
    assert torch.equal(cache[0][0][0], torch.full((1, 1, 1, 1), 20.0))


def test_chunk_storage_accepts_upstream_scalar_slots() -> None:
    cache = SanaKVCache.empty(num_model_blocks=1)
    block = _state_block(10.0)
    block[SLOT_TYPE_FLAG] = 1.0

    cache.copy_chunk_from(0, [block])

    assert cache[0][0][SLOT_TYPE_FLAG] == 1.0
