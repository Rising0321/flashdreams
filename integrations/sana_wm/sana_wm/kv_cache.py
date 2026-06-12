# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM stage-1 KV cache manager.

SANA-WM's GDN/softmax attention does not fit FlashDreams'
``BlockKVCache`` rolling-window layout. The upstream cam-control path uses a
10-slot per-block state table instead. This module makes that cache shape
explicit inside the integration so the transformer no longer stores an
upstream sampler object just to reuse its cache aggregation helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

NUM_CACHE_SLOTS = 10

SLOT_K = 0
SLOT_V = 1
SLOT_BETA = 2
SLOT_DECAY = 3
SLOT_SHORTCONV = 4
SLOT_TCONV = 5
SLOT_TYPE_FLAG = 6

CONCAT_SLOTS = (SLOT_K, SLOT_V, SLOT_BETA, SLOT_DECAY)
SOFTMAX_CONCAT_SLOTS = (0, 1, 2, 3)

SanaKVBlock = list[Any]
SanaKVChunk = list[SanaKVBlock]


@dataclass(kw_only=True)
class SanaKVWindow:
    """KV view consumed by the current SANA-WM model forward."""

    chunk_cache: SanaKVChunk
    num_chunks_accumulated: int
    sink_num: int
    num_cached_frames: int


@dataclass(kw_only=True)
class SanaKVCache:
    """Mutable 10-slot KV cache for one SANA-WM rollout."""

    num_model_blocks: int
    chunks: list[SanaKVChunk]
    active_chunk: SanaKVChunk
    graph_chunk: SanaKVChunk

    @classmethod
    def empty(cls, *, num_model_blocks: int) -> "SanaKVCache":
        cache = cls(
            num_model_blocks=int(num_model_blocks),
            chunks=[],
            active_chunk=[],
            graph_chunk=[],
        )
        cache.active_chunk = cache.empty_chunk()
        cache.graph_chunk = cache.empty_chunk()
        return cache

    def empty_chunk(self) -> SanaKVChunk:
        return [[None] * NUM_CACHE_SLOTS for _ in range(self.num_model_blocks)]

    def ensure_chunk(self, chunk_idx: int) -> None:
        while len(self.chunks) <= int(chunk_idx):
            self.chunks.append(self.empty_chunk())

    def __getitem__(self, chunk_idx: int) -> SanaKVChunk:
        self.ensure_chunk(chunk_idx)
        return self.chunks[chunk_idx]

    def __setitem__(self, chunk_idx: int, chunk: SanaKVChunk) -> None:
        self.ensure_chunk(chunk_idx)
        self.copy_chunk_from(chunk_idx, chunk)

    def clear_chunk(self, chunk: SanaKVChunk) -> None:
        for block_id in range(self.num_model_blocks):
            self.copy_block(dst=chunk[block_id], src=[None] * NUM_CACHE_SLOTS)

    def copy_chunk_from(self, chunk_idx: int, source: SanaKVChunk) -> None:
        self.ensure_chunk(chunk_idx)
        self.copy_chunk(dst=self.chunks[chunk_idx], src=source)

    def copy_graph_chunk_from(self, source: SanaKVChunk) -> SanaKVChunk:
        self.copy_chunk(dst=self.graph_chunk, src=source)
        return self.graph_chunk

    def copy_chunk(self, *, dst: SanaKVChunk, src: SanaKVChunk) -> None:
        for block_id in range(self.num_model_blocks):
            self.copy_block(dst=dst[block_id], src=src[block_id])

    @staticmethod
    def copy_block(*, dst: SanaKVBlock, src: SanaKVBlock) -> SanaKVBlock:
        """Copy one 10-slot block while preserving tensor storage when possible."""
        for slot, value in enumerate(src):
            current = dst[slot]
            if value is None:
                dst[slot] = None
                continue
            if not isinstance(value, torch.Tensor):
                dst[slot] = value
                continue
            if (
                isinstance(current, torch.Tensor)
                and current.shape == value.shape
                and current.dtype == value.dtype
                and current.device == value.device
            ):
                current.copy_(value)
            else:
                dst[slot] = value.detach().clone()
        return dst


@dataclass(kw_only=True)
class SanaKVCacheManager:
    """Aggregate SANA-WM's 10-slot cache for the active AR chunk."""

    num_model_blocks: int
    num_cached_blocks: int
    sink_token: bool

    def initialize(self) -> SanaKVCache:
        return SanaKVCache.empty(num_model_blocks=self.num_model_blocks)

    def accumulate(
        self,
        kv_cache: SanaKVCache,
        *,
        chunk_idx: int,
        chunk_indices: list[int],
    ) -> SanaKVWindow:
        """Build the current chunk cache from stored historical chunks."""
        chunk_idx = int(chunk_idx)
        kv_cache.ensure_chunk(chunk_idx)
        cur_kv_cache = kv_cache.active_chunk
        if chunk_idx == 0:
            kv_cache.clear_chunk(cur_kv_cache)
            return SanaKVWindow(
                chunk_cache=cur_kv_cache,
                num_chunks_accumulated=0,
                sink_num=0,
                num_cached_frames=0,
            )

        start_chunk_idx = (
            max(chunk_idx - self.num_cached_blocks, 0)
            if self.num_cached_blocks > 0
            else 0
        )

        sink_num = 0
        valid_cached_chunks = list(range(start_chunk_idx, chunk_idx))
        if self.sink_token and self.num_cached_blocks > 0:
            sink_start = max(chunk_idx - self.num_cached_blocks + 1, 0)
            if sink_start > 0:
                valid_cached_chunks = [0] + list(range(sink_start, chunk_idx))
                sink_num = int(chunk_indices[1]) - int(chunk_indices[0])

        valid_cached_chunks = [
            i
            for i in valid_cached_chunks
            if kv_cache.chunks[i][0][SLOT_K] is not None
            or kv_cache.chunks[i][0][SLOT_TYPE_FLAG] is not None
        ]
        num_cached_frames = sum(
            int(chunk_indices[i + 1]) - int(chunk_indices[i])
            for i in valid_cached_chunks
        )
        prev_cache_idx = valid_cached_chunks[-1] if valid_cached_chunks else chunk_idx

        for block_id in range(self.num_model_blocks):
            prev_last = kv_cache.chunks[prev_cache_idx][block_id]
            type_flag = prev_last[SLOT_TYPE_FLAG]
            type_flag_value = self._type_flag_value(type_flag)

            if type_flag_value is not None and type_flag_value > 0.5:
                next_block: SanaKVBlock = [
                    prev_last[0],
                    prev_last[1],
                    prev_last[2],
                    prev_last[3],
                    prev_last[SLOT_SHORTCONV],
                    None,
                    prev_last[SLOT_TYPE_FLAG],
                    None,
                    None,
                    prev_last[-1],
                ]
            elif type_flag_value is not None:
                next_block = self._accumulate_softmax_block(
                    kv_cache=kv_cache,
                    valid_cached_chunks=valid_cached_chunks,
                    block_id=block_id,
                    prev_last=prev_last,
                )
            else:
                next_block = self._accumulate_legacy_block(
                    kv_cache=kv_cache,
                    valid_cached_chunks=valid_cached_chunks,
                    block_id=block_id,
                    prev_last=prev_last,
                )
            SanaKVCache.copy_block(dst=cur_kv_cache[block_id], src=next_block)

            if self.num_cached_blocks > 0:
                kept = set(valid_cached_chunks)
                for i in range(chunk_idx):
                    if i not in kept:
                        SanaKVCache.copy_block(
                            dst=kv_cache.chunks[i][block_id],
                            src=[None] * NUM_CACHE_SLOTS,
                        )

        return SanaKVWindow(
            chunk_cache=cur_kv_cache,
            num_chunks_accumulated=chunk_idx - start_chunk_idx,
            sink_num=sink_num,
            num_cached_frames=num_cached_frames,
        )

    @staticmethod
    def _type_flag_value(type_flag: Tensor | None) -> float | None:
        if type_flag is None:
            return None
        if isinstance(type_flag, torch.Tensor):
            return float(type_flag.item())
        return float(type_flag)

    @staticmethod
    def _accumulate_softmax_block(
        *,
        kv_cache: SanaKVCache,
        valid_cached_chunks: list[int],
        block_id: int,
        prev_last: SanaKVBlock,
    ) -> SanaKVBlock:
        acc: SanaKVBlock = [None] * NUM_CACHE_SLOTS
        for i in valid_cached_chunks:
            prev = kv_cache.chunks[i][block_id]
            if prev[0] is None:
                continue
            for slot in SOFTMAX_CONCAT_SLOTS:
                if prev[slot] is None:
                    continue
                acc[slot] = (
                    prev[slot]
                    if acc[slot] is None
                    else torch.cat([acc[slot], prev[slot]], dim=2)
                )

        return [
            acc[0],
            acc[1],
            acc[2],
            acc[3],
            prev_last[SLOT_SHORTCONV],
            None,
            prev_last[SLOT_TYPE_FLAG],
            None,
            None,
            prev_last[-1],
        ]

    @staticmethod
    def _accumulate_legacy_block(
        *,
        kv_cache: SanaKVCache,
        valid_cached_chunks: list[int],
        block_id: int,
        prev_last: SanaKVBlock,
    ) -> SanaKVBlock:
        acc: SanaKVBlock = [None] * NUM_CACHE_SLOTS
        for i in valid_cached_chunks:
            prev = kv_cache.chunks[i][block_id]
            if prev[SLOT_K] is None:
                continue

            is_gdn = prev[SLOT_BETA] is not None
            kv_cat_dim = -1 if is_gdn else 2
            for slot in CONCAT_SLOTS:
                if prev[slot] is None:
                    continue
                if slot in (SLOT_K, SLOT_V):
                    cat_dim = kv_cat_dim
                elif slot == SLOT_BETA:
                    cat_dim = 2
                else:
                    cat_dim = -1
                acc[slot] = (
                    prev[slot]
                    if acc[slot] is None
                    else torch.cat([acc[slot], prev[slot]], dim=cat_dim)
                )

        return [
            acc[SLOT_K],
            acc[SLOT_V],
            acc[SLOT_BETA],
            acc[SLOT_DECAY],
            prev_last[SLOT_SHORTCONV],
            None,
            None,
            None,
            None,
            prev_last[-1],
        ]
